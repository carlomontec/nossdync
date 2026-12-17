use std::f64::consts::PI;

use nalgebra::{Cholesky, DMatrix, DVector, Matrix3, SymmetricEigen, Vector3};

use crate::error::NossdyncError;
use crate::model::{ContactElement, MasslessBoundaryModel};
use crate::sparse::{
    CscMatrix, GeneralizedEigensolver, MatrixSymmetry, SparseFactorization, SparseSolverBackend,
};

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
                if n.x.abs() < 0.8 {
                    Vector3::x()
                } else {
                    Vector3::y()
                }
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

/// Configuration for MacNeal's Massless-Boundary Component Mode Synthesis (`CMS_ROM`,
/// Monjaraz-Tec, Gross, & Krack 2022 / `NLstep`).
#[derive(Debug, Clone)]
pub struct CmsConfig {
    /// Number of retained free-interface normal modes (`n_m`).
    pub n_modes: usize,
    /// Frequency shift `sigma` (rad/s)^2 for shift-invert eigensolver (default `0.0`).
    /// If `K` is singular (free-free body) and `shift == 0.0`, a negative shift is applied automatically.
    pub shift: f64,
    /// Eigenvalue threshold below which a free-interface mode is treated as a rigid-body mode (default `1e-6`).
    pub rbm_tol: f64,
    /// Damping model for reduced internal coordinates (default `None`).
    pub damping: DampingModel,
}

impl Default for CmsConfig {
    fn default() -> Self {
        Self {
            n_modes: 10,
            shift: 0.0,
            rbm_tol: 1e-6,
            damping: DampingModel::None,
        }
    }
}

/// MacNeal Massless-Boundary Component Mode Synthesis Reduced-Order Model
/// (Monjaraz-Tec, Gross, & Krack 2022 / `NLstep`).
#[derive(Debug, Clone)]
pub struct CmsRom {
    pub model: MasslessBoundaryModel,
    /// Full-order free-interface normal modes `Phi` (`n_full x n_modes`, `M`-orthonormal).
    pub phi: DMatrix<f64>,
    /// Residual attachment modes `Psi_res` (`n_full x n_b`) in local contact coordinates.
    pub psi_res: DMatrix<f64>,
    /// Local boundary modal displacements `Phi_b = E_b^T * Phi` (`n_b x n_modes`).
    pub phi_b: DMatrix<f64>,
    /// Indices of boundary DOFs in the full FE ordering (`3 * n_contacts`).
    pub boundary_dofs: Vec<usize>,
    /// Local-to-global 3x3 rotation matrices `[n, t1, t2]` for each contact node.
    pub boundary_rotations: Vec<Matrix3<f64>>,
    /// Total number of DOFs in the full FE system.
    pub n_full_dofs: usize,
    /// Free-interface natural frequencies in Hz (`omega_k / (2*pi)`).
    pub free_interface_freqs_hz: Vec<f64>,
    /// Constrained internal modal frequencies in Hz (eigenfrequencies of `K_ii = Omega^2 + Phi_b^T K_bb Phi_b`),
    /// which govern the explicit leapfrog CFL stability limit.
    pub constrained_internal_freqs_hz: Vec<f64>,
}

impl CmsRom {
    /// Expands reduced MacNeal coordinates `(q_i, q_b)` back into the full FE DOF vector:
    /// `q = Phi * q_i + Psi_res * K_bb * (q_b - Phi_b * q_i)`.
    pub fn expand_state(
        &self,
        q_i: &DVector<f64>,
        q_b: &DVector<f64>,
    ) -> Result<DVector<f64>, NossdyncError> {
        if q_i.len() != self.phi.ncols() {
            return Err(NossdyncError::DimensionMismatch(format!(
                "q_i has length {}, expected {}",
                q_i.len(),
                self.phi.ncols()
            )));
        }
        if q_b.len() != self.boundary_dofs.len() {
            return Err(NossdyncError::DimensionMismatch(format!(
                "q_b has length {}, expected {}",
                q_b.len(),
                self.boundary_dofs.len()
            )));
        }

        let lam = &self.model.k_bb * (q_b - &self.phi_b * q_i);
        Ok(&self.phi * q_i + &self.psi_res * lam)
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

    /// Projects a full-order external force vector `f_full` onto MacNeal coordinates `(f_ex_i, f_ex_b)`
    /// using the variational Galerkin transpose `R^T * f_full`:
    /// `f_ex_b = K_bb * Psi_res^T * f_full`, `f_ex_i = Phi^T * f_full - Phi_b^T * f_ex_b`.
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

        let f_b_loc = &self.model.k_bb * (self.psi_res.transpose() * f_full);
        let f_i_red = self.phi.transpose() * f_full - self.phi_b.transpose() * &f_b_loc;
        Ok((f_i_red, f_b_loc))
    }

    /// Projects full-order initial state `(q_full, u_full)` onto MacNeal modal coordinates `(q_i0, u_i0)`
    /// via `Phi^T M q_full` and `Phi^T M u_full` (since `Phi^T M Phi = I`).
    pub fn project_initial_state(
        &self,
        q_full: &DVector<f64>,
        u_full: &DVector<f64>,
        m_full: &CscMatrix,
    ) -> Result<(DVector<f64>, DVector<f64>), NossdyncError> {
        if q_full.len() != self.n_full_dofs || u_full.len() != self.n_full_dofs {
            return Err(NossdyncError::DimensionMismatch(format!(
                "initial state length must equal {}",
                self.n_full_dofs
            )));
        }
        let q_i0 = self.phi.transpose() * m_full.mul_vec(q_full);
        let u_i0 = self.phi.transpose() * m_full.mul_vec(u_full);
        Ok((q_i0, u_i0))
    }
}

/// Selects `n_r` well-conditioned isostatic pivot DOFs from the rows of `phi_r` (`n x n_r`)
/// using greedy row-pivoted Gram-Schmidt.
fn select_isostatic_pivots(phi_r: &DMatrix<f64>) -> Result<Vec<usize>, NossdyncError> {
    let n = phi_r.nrows();
    let nr = phi_r.ncols();
    let mut selected = Vec::with_capacity(nr);
    let mut used = vec![false; n];
    let mut basis: Vec<DVector<f64>> = Vec::with_capacity(nr);

    for _ in 0..nr {
        let mut best_row = None;
        let mut best_norm_sq = 0.0;
        for r in 0..n {
            if used[r] {
                continue;
            }
            let mut v = DVector::from_fn(nr, |j, _| phi_r[(r, j)]);
            for q in &basis {
                let h = q.dot(&v);
                v.axpy(-h, q, 1.0);
            }
            let nsq = v.norm_squared();
            if nsq > best_norm_sq {
                best_norm_sq = nsq;
                best_row = Some((r, v));
            }
        }
        let (r, mut v) = best_row.ok_or(NossdyncError::SingularMatrix(
            "cannot find isostatic pivots for rigid-body modes",
        ))?;
        if best_norm_sq < 1e-18 {
            return Err(NossdyncError::SingularMatrix(
                "rigid-body mode matrix is rank-deficient",
            ));
        }
        v /= best_norm_sq.sqrt();
        used[r] = true;
        selected.push(r);
        basis.push(v);
    }

    selected.sort_unstable();
    Ok(selected)
}

/// Constructs a MacNeal `CmsRom` from full-order sparse FE stiffness `K` and mass `M`.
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

    if config.n_modes == 0 || config.n_modes > n_full.saturating_sub(nb) {
        return Err(NossdyncError::InvalidParameter(
            "n_modes must be in 1..=(n_full - n_boundary) for non-singular residual flexibility",
        ));
    }

    let mut rotations = Vec::with_capacity(contacts.len());
    let mut contact_elems = Vec::with_capacity(contacts.len());
    for spec in contacts {
        rotations.push(spec.local_frame()?);
        contact_elems.push(spec.contact);
    }

    // 1. Free-interface normal modes on the FULL (K, M): K Phi = M Phi Omega^2.
    let eig = match eigensolver.solve_smallest(k_full, m_full, config.n_modes, config.shift) {
        Ok(sol) => sol,
        Err(NossdyncError::NotPositiveDefinite(_)) | Err(NossdyncError::SingularMatrix(_))
            if config.shift == 0.0 =>
        {
            // Free-free system with rigid-body modes: compute a scale-invariant negative shift
            // from the diagonal traces of K and M so (K - sigma*M) is well-conditioned and SPD.
            let mut k_diag_sum = 0.0;
            let mut m_diag_sum = 0.0;
            for c in 0..n_full {
                k_diag_sum += k_full.get(c, c).abs();
                m_diag_sum += m_full.get(c, c).abs();
            }
            let scale = (k_diag_sum / m_diag_sum.max(1e-30)).max(1.0);
            let neg_shift = -1e-2 * scale;
            eigensolver.solve_smallest(k_full, m_full, config.n_modes, neg_shift)?
        }
        Err(e) => return Err(e),
    };

    let n_modes = config.n_modes;
    let phi = eig.eigenvectors;
    let mut omega_sq = eig.eigenvalues;
    let max_eig = omega_sq.iter().copied().fold(0.0_f64, f64::max);
    let rbm_thresh = config.rbm_tol * max_eig.max(1.0);
    for lam in omega_sq.iter_mut() {
        if *lam <= rbm_thresh {
            *lam = 0.0;
        }
    }
    let free_interface_freqs_hz: Vec<f64> = omega_sq
        .iter()
        .map(|&lam| lam.max(0.0).sqrt() / (2.0 * PI))
        .collect();

    // Compute Phi_b = E_b^T * Phi (nb x n_modes) directly without allocating an n_full x nb matrix.
    let mut phi_b = DMatrix::zeros(nb, n_modes);
    for (k, rot) in rotations.iter().enumerate() {
        let rt = rot.transpose();
        let d0 = boundary_dofs[3 * k];
        let d1 = boundary_dofs[3 * k + 1];
        let d2 = boundary_dofs[3 * k + 2];
        for m_idx in 0..n_modes {
            let v_glob = Vector3::new(phi[(d0, m_idx)], phi[(d1, m_idx)], phi[(d2, m_idx)]);
            let v_loc = rt * v_glob;
            phi_b[(3 * k, m_idx)] = v_loc[0];
            phi_b[(3 * k + 1, m_idx)] = v_loc[1];
            phi_b[(3 * k + 2, m_idx)] = v_loc[2];
        }
    }

    // Partition into rigid-body modes (omega_sq == 0) and elastic modes (omega_sq > 0).
    let rbm_cols: Vec<usize> = (0..n_modes).filter(|&j| omega_sq[j] == 0.0).collect();
    let elastic_cols: Vec<usize> = (0..n_modes).filter(|&j| omega_sq[j] > 0.0).collect();

    // 2. Static attachment modes Psi_att (solved in batches to cap RHS memory on 1M-DOF models).
    const RHS_BATCH: usize = 32;
    let mut psi_att = DMatrix::zeros(n_full, nb);
    if rbm_cols.is_empty() {
        let factor_k = solver_backend.factorize(k_full, MatrixSymmetry::SymmetricPositiveDefinite)?;
        for c_start in (0..nb).step_by(RHS_BATCH) {
            let c_end = (c_start + RHS_BATCH).min(nb);
            let width = c_end - c_start;
            let mut rhs_batch = DMatrix::zeros(n_full, width);
            for c in c_start..c_end {
                let contact_idx = c / 3;
                let local_dir = c % 3;
                let rot = &rotations[contact_idx];
                for r_local in 0..3 {
                    rhs_batch[(boundary_dofs[3 * contact_idx + r_local], c - c_start)] =
                        rot[(r_local, local_dir)];
                }
            }
            let sol_batch = factor_k.solve_mat(&rhs_batch)?;
            psi_att.columns_mut(c_start, width).copy_from(&sol_batch);
        }
    } else {
        let nr = rbm_cols.len();
        let mut phi_r = DMatrix::zeros(n_full, nr);
        for (idx, &c) in rbm_cols.iter().enumerate() {
            phi_r.set_column(idx, &phi.column(c));
        }
        let m_phi_r = m_full.mul_mat(&phi_r);

        let pivots = select_isostatic_pivots(&phi_r)?;
        let mut is_pivot = vec![false; n_full];
        for &p in &pivots {
            is_pivot[p] = true;
        }
        let free_dofs: Vec<usize> = (0..n_full).filter(|&d| !is_pivot[d]).collect();
        let mut free_map = vec![None; n_full];
        for (new_r, &old_r) in free_dofs.iter().enumerate() {
            free_map[old_r] = Some(new_r);
        }

        let k_ff = k_full.submatrix(&free_dofs, &free_dofs);
        let factor_kff =
            solver_backend.factorize(&k_ff, MatrixSymmetry::SymmetricPositiveDefinite)?;

        for c_start in (0..nb).step_by(RHS_BATCH) {
            let c_end = (c_start + RHS_BATCH).min(nb);
            let width = c_end - c_start;
            let mut f_b_free = DMatrix::zeros(free_dofs.len(), width);
            for c in c_start..c_end {
                let contact_idx = c / 3;
                let local_dir = c % 3;
                let rot = &rotations[contact_idx];
                // Column c of E_b^T * Phi_R
                let mut eb_t_phir = DVector::zeros(nr);
                for r_local in 0..3 {
                    let dof = boundary_dofs[3 * contact_idx + r_local];
                    let w = rot[(r_local, local_dir)];
                    for j in 0..nr {
                        eb_t_phir[j] += w * phi_r[(dof, j)];
                    }
                    if let Some(f_row) = free_map[dof] {
                        f_b_free[(f_row, c - c_start)] += w;
                    }
                }
                let inertia_col = &m_phi_r * eb_t_phir;
                for (f_row, &old_r) in free_dofs.iter().enumerate() {
                    f_b_free[(f_row, c - c_start)] -= inertia_col[old_r];
                }
            }
            let x_free = factor_kff.solve_mat(&f_b_free)?;
            let mut x_batch = DMatrix::zeros(n_full, width);
            for (f_row, &old_r) in free_dofs.iter().enumerate() {
                for col in 0..width {
                    x_batch[(old_r, col)] = x_free[(f_row, col)];
                }
            }
            let sol_batch = &x_batch - &phi_r * (m_phi_r.transpose() * &x_batch);
            psi_att.columns_mut(c_start, width).copy_from(&sol_batch);
        }
    }

    // 3. Subtract elastic modal flexibility: Psi_res = Psi_att - Phi_E * Omega_E^{-2} * Phi_{b,E}^T.
    let mut psi_res = psi_att;
    if !elastic_cols.is_empty() {
        let ne = elastic_cols.len();
        let mut phi_e_scaled = DMatrix::zeros(n_full, ne);
        let mut phi_be = DMatrix::zeros(nb, ne);
        for (idx, &c) in elastic_cols.iter().enumerate() {
            let inv_w2 = 1.0 / omega_sq[c];
            phi_e_scaled.set_column(idx, &(phi.column(c) * inv_w2));
            phi_be.set_column(idx, &phi_b.column(c));
        }
        psi_res -= phi_e_scaled * phi_be.transpose();
    }

    // Residual flexibility matrix G_res_bb = E_b^T * Psi_res (symmetrized), extracted directly at boundary_dofs.
    let mut g_res_raw = DMatrix::zeros(nb, nb);
    for (k, rot) in rotations.iter().enumerate() {
        let rt = rot.transpose();
        let d0 = boundary_dofs[3 * k];
        let d1 = boundary_dofs[3 * k + 1];
        let d2 = boundary_dofs[3 * k + 2];
        for col in 0..nb {
            let v_glob = Vector3::new(psi_res[(d0, col)], psi_res[(d1, col)], psi_res[(d2, col)]);
            let v_loc = rt * v_glob;
            g_res_raw[(3 * k, col)] = v_loc[0];
            g_res_raw[(3 * k + 1, col)] = v_loc[1];
            g_res_raw[(3 * k + 2, col)] = v_loc[2];
        }
    }
    let g_res_bb = (&g_res_raw + &g_res_raw.transpose()) * 0.5;

    // 4. Assemble MacNeal MasslessBoundaryModel:
    // K_bb = G_res_bb^{-1}, K_bi = -K_bb * Phi_b, K_ii = Omega^2 + Phi_b^T * K_bb * Phi_b, M_ii = I.
    let chol_g = Cholesky::new(g_res_bb)
        .ok_or(NossdyncError::NotPositiveDefinite("G_res_bb"))?;
    let k_bb_raw = chol_g.solve(&DMatrix::identity(nb, nb));
    let k_bb = (&k_bb_raw + &k_bb_raw.transpose()) * 0.5;

    let k_bi = -&k_bb * &phi_b;
    let k_ib = k_bi.transpose();

    let mut k_ii = DMatrix::from_diagonal(&omega_sq) + phi_b.transpose() * &k_bb * &phi_b;
    k_ii = (&k_ii + &k_ii.transpose()) * 0.5;

    let m_ii = DMatrix::identity(n_modes, n_modes);

    let d_ii = match &config.damping {
        DampingModel::None => DMatrix::zeros(n_modes, n_modes),
        DampingModel::Modal { zeta } => {
            let mut d = DMatrix::zeros(n_modes, n_modes);
            for j in 0..n_modes {
                let omega = omega_sq[j].max(0.0).sqrt();
                d[(j, j)] = 2.0 * zeta * omega;
            }
            d
        }
        DampingModel::Rayleigh { alpha, beta } => {
            &m_ii * *alpha + DMatrix::from_diagonal(&omega_sq) * *beta
        }
        DampingModel::Explicit(d_full) => {
            let d_phi = d_full.mul_mat(&phi);
            phi.transpose() * d_phi
        }
    };

    // Constrained internal frequencies (eigenfrequencies of K_ii) govern explicit leapfrog stability.
    let eig_kii = SymmetricEigen::new(k_ii.clone());
    let mut constrained_internal_freqs_hz: Vec<f64> = eig_kii
        .eigenvalues
        .iter()
        .map(|&lam| lam.max(0.0).sqrt() / (2.0 * PI))
        .collect();
    constrained_internal_freqs_hz.sort_by(|a, b| a.total_cmp(b));

    let model = MasslessBoundaryModel {
        m_ii,
        d_ii,
        k_ii,
        k_ib,
        k_bi,
        k_bb,
        contacts: contact_elems,
    };
    model.validate()?;

    Ok(CmsRom {
        model,
        phi,
        psi_res,
        phi_b,
        boundary_dofs: boundary_dofs.to_vec(),
        boundary_rotations: rotations,
        n_full_dofs: n_full,
        free_interface_freqs_hz,
        constrained_internal_freqs_hz,
    })
}
