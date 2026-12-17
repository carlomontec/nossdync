use std::f64::consts::PI;

use nalgebra::{Cholesky, DMatrix, DVector, Matrix3, SymmetricEigen, Vector3};

use crate::error::NossdyncError;
use crate::model::{ContactElement, MasslessBoundaryModel};
use crate::sparse::{
    CooMatrix, CscMatrix, GeneralizedEigensolver, MatrixSymmetry, SparseFactorization,
    SparseSolverBackend,
};

/// Strategy for handling mass associated with contact boundary DOFs when constructing a
/// massless-boundary reduced-order model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BoundaryMassStrategy {
    /// Condense boundary inertia onto internal DOFs via static Guyan condensation
    /// `T_bi = -K_bb^{-1} K_bi`:
    /// `M_ii_eff = M_ii + M_ib T_bi + T_bi^T M_bi + T_bi^T M_bb T_bi`.
    /// Preserves total rigid-body mass.
    #[default]
    CondenseToInternal,
    /// Drop boundary mass entries (`M_ib`, `M_bi`, `M_bb`) and use `M_ii` directly.
    Drop,
}

/// Damping specification for the reduced internal coordinates.
#[derive(Debug, Clone)]
pub enum DampingModel {
    None,
    Modal { zeta: f64 },
    Rayleigh { alpha: f64, beta: f64 },
    Explicit(CscMatrix),
}

impl Default for DampingModel {
    fn default() -> Self {
        Self::None
    }
}

/// Specification of a 3D contact node and its local `[normal, tangent1, tangent2]` frame.
#[derive(Debug, Clone, Copy)]
pub struct ContactNodeSpec {
    pub node_id: u64,
    /// Outward contact normal vector (will be normalized).
    pub normal: [f64; 3],
    /// Optional first tangent vector; if `None`, an orthonormal tangent pair is constructed.
    pub tangent1: Option<[f64; 3]>,
    pub contact: ContactElement,
}

impl ContactNodeSpec {
    pub fn new(node_id: u64, normal: [f64; 3], contact: ContactElement) -> Self {
        Self {
            node_id,
            normal,
            tangent1: None,
            contact,
        }
    }

    pub fn with_tangent1(mut self, tangent1: [f64; 3]) -> Self {
        self.tangent1 = Some(tangent1);
        self
    }

    /// Returns the 3x3 orthogonal rotation matrix `R = [n, t1, t2]` mapping local contact
    /// coordinates `[q_n, q_t1, q_t2]` to global Cartesian coordinates `[q_x, q_y, q_z]`.
    pub fn local_frame(&self) -> Result<Matrix3<f64>, NossdyncError> {
        let n_raw = Vector3::from(self.normal);
        let n_norm = n_raw.norm();
        if !n_norm.is_finite() || n_norm < 1e-12 {
            return Err(NossdyncError::InvalidParameter(
                "contact normal vector must be non-zero",
            ));
        }
        let n = n_raw / n_norm;

        let t1_raw = match self.tangent1 {
            Some(t) => Vector3::from(t),
            None => {
                // Pick the coordinate axis least aligned with `n`.
                let ax = if n.x.abs() < 0.8 {
                    Vector3::x()
                } else {
                    Vector3::y()
                };
                ax
            }
        };
        let t1_proj = t1_raw - n * n.dot(&t1_raw);
        let t1_norm = t1_proj.norm();
        if !t1_norm.is_finite() || t1_norm < 1e-12 {
            return Err(NossdyncError::InvalidParameter(
                "contact tangent1 must not be collinear with normal",
            ));
        }
        let t1 = t1_proj / t1_norm;
        let t2 = n.cross(&t1);

        Ok(Matrix3::from_columns(&[n, t1, t2]))
    }
}

/// Configuration for Massless-Boundary Component Mode Synthesis (`CMS_ROM`).
#[derive(Debug, Clone)]
pub struct CmsConfig {
    /// Number of fixed-interface normal modes to retain (`n_m`).
    pub n_modes: usize,
    /// Frequency shift `sigma` (rad/s)^2 for shift-invert eigensolver (default `0.0`).
    pub shift: f64,
    /// How to treat mass at boundary DOFs (default `CondenseToInternal`).
    pub boundary_mass: BoundaryMassStrategy,
    /// Damping model for reduced internal coordinates (default `None`).
    pub damping: DampingModel,
    /// Orthonormalization drop tolerance for linearly dependent basis vectors (default `1e-10`).
    pub orth_tol: f64,
}

impl Default for CmsConfig {
    fn default() -> Self {
        Self {
            n_modes: 10,
            shift: 0.0,
            boundary_mass: BoundaryMassStrategy::CondenseToInternal,
            damping: DampingModel::None,
            orth_tol: 1e-10,
        }
    }
}

/// Massless-Boundary Component Mode Synthesis Reduced-Order Model (Monjaraz-Tec, Gross, & Krack 2022).
#[derive(Debug, Clone)]
pub struct CmsRom {
    pub model: MasslessBoundaryModel,
    /// Internal reduction basis `V_i` of shape `n_i_full x n_i_red` (`M_ii_eff`-orthonormal).
    pub v_i: DMatrix<f64>,
    /// Effective internal mass matrix `M_ii_eff` (`n_i_full x n_i_full`).
    pub m_ii_eff: CscMatrix,
    /// Indices of internal DOFs in the full FE ordering.
    pub internal_dofs: Vec<usize>,
    /// Indices of boundary DOFs in the full FE ordering (`3 * n_contacts`).
    pub boundary_dofs: Vec<usize>,
    /// Local-to-global 3x3 rotation matrices `[n, t1, t2]` for each contact node.
    pub boundary_rotations: Vec<Matrix3<f64>>,
    /// Total number of DOFs in the full FE system.
    pub n_full_dofs: usize,
    /// Fixed-interface natural frequencies in Hz.
    pub fixed_interface_freqs_hz: Vec<f64>,
    /// Reduced internal modal frequencies in Hz (after appending static constraint modes).
    pub reduced_internal_freqs_hz: Vec<f64>,
}

impl CmsRom {
    /// Expands reduced coordinates `(q_i, q_b)` back into the full FE DOF vector.
    pub fn expand_state(
        &self,
        q_i: &DVector<f64>,
        q_b: &DVector<f64>,
    ) -> Result<DVector<f64>, NossdyncError> {
        if q_i.len() != self.v_i.ncols() {
            return Err(NossdyncError::DimensionMismatch(format!(
                "q_i has length {}, expected {}",
                q_i.len(),
                self.v_i.ncols()
            )));
        }
        if q_b.len() != self.boundary_dofs.len() {
            return Err(NossdyncError::DimensionMismatch(format!(
                "q_b has length {}, expected {}",
                q_b.len(),
                self.boundary_dofs.len()
            )));
        }

        let mut full = DVector::zeros(self.n_full_dofs);
        let q_i_full = &self.v_i * q_i;
        for (idx, &dof) in self.internal_dofs.iter().enumerate() {
            full[dof] = q_i_full[idx];
        }
        for (k, rot) in self.boundary_rotations.iter().enumerate() {
            let q_loc = Vector3::new(q_b[3 * k], q_b[3 * k + 1], q_b[3 * k + 2]);
            let q_glob = rot * q_loc;
            full[self.boundary_dofs[3 * k]] = q_glob[0];
            full[self.boundary_dofs[3 * k + 1]] = q_glob[1];
            full[self.boundary_dofs[3 * k + 2]] = q_glob[2];
        }
        Ok(full)
    }

    /// Expands local contact reactions `lambda` (`[n, t1, t2]`) into full global FE nodal forces.
    pub fn expand_contact_forces(&self, lambda: &DVector<f64>) -> Result<DVector<f64>, NossdyncError> {
        if lambda.len() != self.boundary_dofs.len() {
            return Err(NossdyncError::DimensionMismatch(format!(
                "lambda has length {}, expected {}",
                lambda.len(),
                self.boundary_dofs.len()
            )));
        }
        let mut full = DVector::zeros(self.n_full_dofs);
        for (k, rot) in self.boundary_rotations.iter().enumerate() {
            let l_loc = Vector3::new(lambda[3 * k], lambda[3 * k + 1], lambda[3 * k + 2]);
            let l_glob = rot * l_loc;
            full[self.boundary_dofs[3 * k]] = l_glob[0];
            full[self.boundary_dofs[3 * k + 1]] = l_glob[1];
            full[self.boundary_dofs[3 * k + 2]] = l_glob[2];
        }
        Ok(full)
    }

    /// Projects a full-order external force vector `f_full` onto `(f_ex_i, f_ex_b)`.
    pub fn project_forcing(
        &self,
        f_full: &DVector<f64>,
    ) -> Result<(DVector<f64>, DVector<f64>), NossdyncError> {
        if f_full.len() != self.n_full_dofs {
            return Err(NossdyncError::DimensionMismatch(format!(
                "f_full has length {}, expected {}",
                f_full.len(),
                self.n_full_dofs
            )));
        }
        let mut f_i_full = DVector::zeros(self.internal_dofs.len());
        for (idx, &dof) in self.internal_dofs.iter().enumerate() {
            f_i_full[idx] = f_full[dof];
        }
        let f_i_red = self.v_i.transpose() * f_i_full;

        let mut f_b_loc = DVector::zeros(self.boundary_dofs.len());
        for (k, rot) in self.boundary_rotations.iter().enumerate() {
            let f_glob = Vector3::new(
                f_full[self.boundary_dofs[3 * k]],
                f_full[self.boundary_dofs[3 * k + 1]],
                f_full[self.boundary_dofs[3 * k + 2]],
            );
            let f_loc = rot.transpose() * f_glob;
            f_b_loc[3 * k] = f_loc[0];
            f_b_loc[3 * k + 1] = f_loc[1];
            f_b_loc[3 * k + 2] = f_loc[2];
        }
        Ok((f_i_red, f_b_loc))
    }

    /// Projects full-order internal initial state `(q_full, u_full)` onto reduced `(q_i0, u_i0)`
    /// via `V_i^T M_ii_eff q_i_full` (since `V_i^T M_ii_eff V_i = I`).
    pub fn project_initial_state(
        &self,
        q_full: &DVector<f64>,
        u_full: &DVector<f64>,
        _m_full: &CscMatrix,
    ) -> Result<(DVector<f64>, DVector<f64>), NossdyncError> {
        if q_full.len() != self.n_full_dofs || u_full.len() != self.n_full_dofs {
            return Err(NossdyncError::DimensionMismatch(format!(
                "initial state length must equal {}",
                self.n_full_dofs
            )));
        }
        let mut q_i_full = DVector::zeros(self.internal_dofs.len());
        let mut u_i_full = DVector::zeros(self.internal_dofs.len());
        for (idx, &dof) in self.internal_dofs.iter().enumerate() {
            q_i_full[idx] = q_full[dof];
            u_i_full[idx] = u_full[dof];
        }
        let q_i0 = self.v_i.transpose() * self.m_ii_eff.mul_vec(&q_i_full);
        let u_i0 = self.v_i.transpose() * self.m_ii_eff.mul_vec(&u_i_full);
        Ok((q_i0, u_i0))
    }
}

/// Constructs a `CmsRom` from full-order sparse FE stiffness `K` and mass `M`.
pub fn build_massless_boundary_cms<B, E>(
    k_full: &CscMatrix,
    m_full: &CscMatrix,
    boundary_dofs: &[usize],
    contacts: &[ContactNodeSpec],
    config: &CmsConfig,
    solver_backend: &B,
    eigensolver: &E,
) -> Result<CmsRom, NossdyncError>
where
    B: SparseSolverBackend,
    E: GeneralizedEigensolver,
{
    let n_full = k_full.nrows;
    if k_full.ncols != n_full || m_full.nrows != n_full || m_full.ncols != n_full {
        return Err(NossdyncError::DimensionMismatch(
            "k_full and m_full must be square with matching dimensions".to_string(),
        ));
    }
    let nb = boundary_dofs.len();
    if nb != 3 * contacts.len() {
        return Err(NossdyncError::InvalidContactCount {
            boundary_dofs: nb,
            contacts: contacts.len(),
        });
    }
    if nb == 0 {
        return Err(NossdyncError::InvalidParameter(
            "at least one contact node is required for CMS_ROM",
        ));
    }

    let mut is_boundary = vec![false; n_full];
    for &dof in boundary_dofs {
        if dof >= n_full {
            return Err(NossdyncError::DimensionMismatch(format!(
                "boundary DOF {dof} out of range 0..{n_full}"
            )));
        }
        if is_boundary[dof] {
            return Err(NossdyncError::InvalidParameter(
                "duplicate DOF index in boundary_dofs",
            ));
        }
        is_boundary[dof] = true;
    }

    let internal_dofs: Vec<usize> = (0..n_full).filter(|&d| !is_boundary[d]).collect();
    let ni = internal_dofs.len();
    if ni == 0 {
        return Err(NossdyncError::InvalidParameter(
            "system has no internal DOFs after partitioning boundary DOFs",
        ));
    }

    let mut rotations = Vec::with_capacity(contacts.len());
    let mut contact_elems = Vec::with_capacity(contacts.len());
    for spec in contacts {
        rotations.push(spec.local_frame()?);
        contact_elems.push(spec.contact);
    }

    // Partition K and M into internal (I) and boundary (B) blocks.
    let k_ii = k_full.submatrix(&internal_dofs, &internal_dofs);
    let k_ib_glob = k_full.submatrix(&internal_dofs, boundary_dofs);
    let k_bb_glob = k_full.submatrix(boundary_dofs, boundary_dofs).to_dense();

    let m_ii = m_full.submatrix(&internal_dofs, &internal_dofs);
    let m_ib_glob = m_full.submatrix(&internal_dofs, boundary_dofs);
    let m_bb_glob = m_full.submatrix(boundary_dofs, boundary_dofs).to_dense();

    // Rotate boundary blocks into local contact frames [n, t1, t2]:
    // K_ib_loc = K_ib_glob * R_b, K_bb_loc = R_b^T * K_bb_glob * R_b.
    let mut r_b = DMatrix::zeros(nb, nb);
    for (k, rot) in rotations.iter().enumerate() {
        r_b.view_mut((3 * k, 3 * k), (3, 3)).copy_from(rot);
    }
    let k_ib_local = k_ib_glob.to_dense() * &r_b;
    let k_bb_local_raw = r_b.transpose() * k_bb_glob * &r_b;
    let k_bb_local = (&k_bb_local_raw + &k_bb_local_raw.transpose()) * 0.5;

    let m_ib_local = m_ib_glob.to_dense() * &r_b;
    let m_bb_local_raw = r_b.transpose() * m_bb_glob * &r_b;
    let m_bb_local = (&m_bb_local_raw + &m_bb_local_raw.transpose()) * 0.5;

    // Effective internal mass M_ii_eff.
    let m_ii_eff = match config.boundary_mass {
        BoundaryMassStrategy::Drop => m_ii,
        BoundaryMassStrategy::CondenseToInternal => {
            let chol_kbb = Cholesky::new(k_bb_local.clone())
                .ok_or(NossdyncError::NotPositiveDefinite("k_bb"))?;

            // Identify internal rows coupled to boundary via K_ib_local or M_ib_local.
            let mut active_rows = Vec::new();
            for i in 0..ni {
                let k_row_norm: f64 = (0..nb).map(|j| k_ib_local[(i, j)].abs()).sum();
                let m_row_norm: f64 = (0..nb).map(|j| m_ib_local[(i, j)].abs()).sum();
                if k_row_norm > 0.0 || m_row_norm > 0.0 {
                    active_rows.push(i);
                }
            }

            if active_rows.is_empty() {
                m_ii
            } else {
                let n_act = active_rows.len();
                let mut k_bi_act = DMatrix::zeros(nb, n_act);
                let mut m_bi_act = DMatrix::zeros(nb, n_act);
                for (a_idx, &i) in active_rows.iter().enumerate() {
                    for b in 0..nb {
                        k_bi_act[(b, a_idx)] = k_ib_local[(i, b)];
                        m_bi_act[(b, a_idx)] = m_ib_local[(i, b)];
                    }
                }
                let t_bi_act = -chol_kbb.solve(&k_bi_act);
                let dm_act = &m_bi_act.transpose() * &t_bi_act
                    + &t_bi_act.transpose() * &m_bi_act
                    + &t_bi_act.transpose() * &m_bb_local * &t_bi_act;

                let mut dm_coo = CooMatrix::new(ni, ni);
                for (a1, &i1) in active_rows.iter().enumerate() {
                    for (a2, &i2) in active_rows.iter().enumerate() {
                        let val = dm_act[(a1, a2)];
                        if val.abs() > 0.0 {
                            dm_coo.push(i1, i2, val);
                        }
                    }
                }
                let dm_csc = dm_coo.to_csc()?;
                m_ii.add_scaled(1.0, &dm_csc, 1.0)?
            }
        }
    };

    // 1. Static constraint modes: K_ii * Psi_ib = -K_ib_local.
    let factor_kii = solver_backend.factorize(&k_ii, MatrixSymmetry::SymmetricPositiveDefinite)?;
    let psi_ib = factor_kii.solve_mat(&(-&k_ib_local))?;

    // 2. Fixed-interface normal modes: K_ii * Phi_ik = M_ii_eff * Phi_ik * Omega^2.
    let n_modes = config.n_modes.min(ni);
    let mut fixed_interface_freqs_hz = Vec::new();
    let mut raw_cols: Vec<DVector<f64>> = Vec::with_capacity(n_modes + nb);

    if n_modes > 0 {
        let eig = eigensolver.solve_smallest(&k_ii, &m_ii_eff, n_modes, config.shift)?;
        for j in 0..n_modes {
            fixed_interface_freqs_hz.push(eig.eigenvalues[j].max(0.0).sqrt() / (2.0 * PI));
            raw_cols.push(eig.eigenvectors.column(j).into_owned());
        }
    }
    for j in 0..nb {
        raw_cols.push(psi_ib.column(j).into_owned());
    }

    // 3. Two-pass M_ii_eff-orthonormal modified Gram-Schmidt.
    let mut q_basis: Vec<DVector<f64>> = Vec::with_capacity(raw_cols.len());
    let mut mq_basis: Vec<DVector<f64>> = Vec::with_capacity(raw_cols.len());
    let tol_sq = config.orth_tol * config.orth_tol;

    for mut w in raw_cols {
        let mut mw = m_ii_eff.mul_vec(&w);
        for _ in 0..2 {
            for (q_j, mq_j) in q_basis.iter().zip(mq_basis.iter()) {
                let h = mq_j.dot(&w);
                w.axpy(-h, q_j, 1.0);
                mw.axpy(-h, mq_j, 1.0);
            }
        }
        let nrm_sq = w.dot(&mw);
        if nrm_sq > tol_sq {
            let inv_nrm = 1.0 / nrm_sq.sqrt();
            q_basis.push(w * inv_nrm);
            mq_basis.push(mw * inv_nrm);
        }
    }

    let n_red = q_basis.len();
    if n_red == 0 {
        return Err(NossdyncError::SingularMatrix(
            "CMS internal basis collapsed after orthonormalization",
        ));
    }

    let mut q_mat = DMatrix::zeros(ni, n_red);
    for (j, col) in q_basis.iter().enumerate() {
        q_mat.set_column(j, col);
    }

    // 4. Diagonalize reduced internal stiffness K_q = Q^T K_ii Q (since Q^T M_ii_eff Q = I).
    let k_q_prod = k_ii.mul_mat(&q_mat);
    let k_q_raw = q_mat.transpose() * k_q_prod;
    let k_q = (&k_q_raw + &k_q_raw.transpose()) * 0.5;
    let eig_red = SymmetricEigen::new(k_q);

    let mut order: Vec<usize> = (0..n_red).collect();
    order.sort_by(|&a, &b| eig_red.eigenvalues[a].total_cmp(&eig_red.eigenvalues[b]));

    let mut s_red = DMatrix::zeros(n_red, n_red);
    let mut k_ii_red = DMatrix::zeros(n_red, n_red);
    let mut reduced_internal_freqs_hz = Vec::with_capacity(n_red);
    for (idx, &orig) in order.iter().enumerate() {
        let lam = eig_red.eigenvalues[orig].max(0.0);
        k_ii_red[(idx, idx)] = lam;
        reduced_internal_freqs_hz.push(lam.sqrt() / (2.0 * PI));
        s_red.set_column(idx, &eig_red.eigenvectors.column(orig));
    }

    let v_i = &q_mat * &s_red;
    let m_ii_red = DMatrix::identity(n_red, n_red);
    let k_ib_red = v_i.transpose() * &k_ib_local;
    let k_bi_red = k_ib_red.transpose();

    // 5. Reduced internal damping matrix.
    let d_ii_red = match &config.damping {
        DampingModel::None => DMatrix::zeros(n_red, n_red),
        DampingModel::Modal { zeta } => {
            let mut d = DMatrix::zeros(n_red, n_red);
            for j in 0..n_red {
                let omega = k_ii_red[(j, j)].max(0.0).sqrt();
                d[(j, j)] = 2.0 * zeta * omega;
            }
            d
        }
        DampingModel::Rayleigh { alpha, beta } => &m_ii_red * *alpha + &k_ii_red * *beta,
        DampingModel::Explicit(d_full) => {
            let d_ii_sub = d_full.submatrix(&internal_dofs, &internal_dofs);
            let dv = d_ii_sub.mul_mat(&v_i);
            v_i.transpose() * dv
        }
    };

    let model = MasslessBoundaryModel {
        m_ii: m_ii_red,
        d_ii: d_ii_red,
        k_ii: k_ii_red,
        k_ib: k_ib_red,
        k_bi: k_bi_red,
        k_bb: k_bb_local,
        contacts: contact_elems,
    };
    model.validate()?;

    Ok(CmsRom {
        model,
        v_i,
        m_ii_eff,
        internal_dofs,
        boundary_dofs: boundary_dofs.to_vec(),
        boundary_rotations: rotations,
        n_full_dofs: n_full,
        fixed_interface_freqs_hz,
        reduced_internal_freqs_hz,
    })
}
