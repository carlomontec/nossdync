use nalgebra::{DMatrix, DVector};

use crate::error::NossdyncError;

/// Parameters for a single 3D unilateral frictional contact node/triplet.
///
/// Boundary DOFs for contact `k` are ordered `[n, t1, t2]`, where:
/// - positive normal displacement `q_n` corresponds to gap opening,
/// - positive normal reaction `lambda_n` corresponds to compression exerted on the structure.
#[derive(Debug, Clone, Copy)]
pub struct ContactElement {
    /// Coulomb friction coefficient (`>= 0`).
    pub friction_coeff: f64,
    /// Static normal compressive preload (`>= 0`). Dynamic `lambda_n` is measured relative to this preload.
    pub preload_normal: f64,
    /// Nodal contact area (`> 0`, defaults to `1.0`).
    pub area: f64,
}

impl ContactElement {
    /// Creates a frictionless or frictional contact element with unit area and zero preload.
    pub fn new(friction_coeff: f64) -> Self {
        Self {
            friction_coeff,
            preload_normal: 0.0,
            area: 1.0,
        }
    }

    /// Sets the static normal compressive preload.
    pub fn with_preload(mut self, preload_normal: f64) -> Self {
        self.preload_normal = preload_normal;
        self
    }

    /// Sets the consistent nodal contact area.
    pub fn with_area(mut self, area: f64) -> Self {
        self.area = area;
        self
    }
}

/// Reduced-order mechanical model with a massless contact boundary.
///
/// Governing differential-algebraic system:
/// - Boundary static balance: `K_bb * q_b + K_bi * q_i - lambda = f_ex_b(t)`
/// - Internal dynamic balance: `M_ii * ddot(q_i) + D_ii * dot(q_i) + K_ii * q_i + K_ib * q_b = f_ex_i(t)`
#[derive(Debug, Clone)]
pub struct MasslessBoundaryModel {
    pub m_ii: DMatrix<f64>,
    pub d_ii: DMatrix<f64>,
    pub k_ii: DMatrix<f64>,
    pub k_ib: DMatrix<f64>,
    pub k_bi: DMatrix<f64>,
    pub k_bb: DMatrix<f64>,
    pub contacts: Vec<ContactElement>,
}

impl MasslessBoundaryModel {
    /// Number of internal generalized coordinates `n_i`.
    pub fn n_internal(&self) -> usize {
        self.m_ii.nrows()
    }

    /// Number of boundary coordinates `n_b = 3 * n_c`.
    pub fn n_boundary(&self) -> usize {
        self.k_bb.nrows()
    }

    /// Number of 3D contact elements `n_c`.
    pub fn n_contacts(&self) -> usize {
        self.contacts.len()
    }

    /// Validates matrix dimensions and contact parameters.
    pub fn validate(&self) -> Result<(), NossdyncError> {
        let ni = self.m_ii.nrows();
        let nb = self.k_bb.nrows();
        let nc = self.contacts.len();

        let check_square = |m: &DMatrix<f64>, n: usize, name: &str| -> Result<(), NossdyncError> {
            if m.nrows() != n || m.ncols() != n {
                return Err(NossdyncError::DimensionMismatch(format!(
                    "{name} has shape {}x{}, expected {n}x{n}",
                    m.nrows(),
                    m.ncols()
                )));
            }
            Ok(())
        };

        check_square(&self.m_ii, ni, "m_ii")?;
        check_square(&self.d_ii, ni, "d_ii")?;
        check_square(&self.k_ii, ni, "k_ii")?;
        check_square(&self.k_bb, nb, "k_bb")?;

        if self.k_ib.nrows() != ni || self.k_ib.ncols() != nb {
            return Err(NossdyncError::DimensionMismatch(format!(
                "k_ib has shape {}x{}, expected {ni}x{nb}",
                self.k_ib.nrows(),
                self.k_ib.ncols()
            )));
        }
        if self.k_bi.nrows() != nb || self.k_bi.ncols() != ni {
            return Err(NossdyncError::DimensionMismatch(format!(
                "k_bi has shape {}x{}, expected {nb}x{ni}",
                self.k_bi.nrows(),
                self.k_bi.ncols()
            )));
        }
        if nb != 3 * nc {
            return Err(NossdyncError::InvalidContactCount {
                boundary_dofs: nb,
                contacts: nc,
            });
        }

        for (idx, c) in self.contacts.iter().enumerate() {
            if !c.friction_coeff.is_finite() || c.friction_coeff < 0.0 {
                return Err(NossdyncError::InvalidContactParameter {
                    index: idx,
                    reason: "friction_coeff must be finite and >= 0",
                });
            }
            if !c.preload_normal.is_finite() || c.preload_normal < 0.0 {
                return Err(NossdyncError::InvalidContactParameter {
                    index: idx,
                    reason: "preload_normal must be finite and >= 0",
                });
            }
            if !c.area.is_finite() || c.area <= 0.0 {
                return Err(NossdyncError::InvalidContactParameter {
                    index: idx,
                    reason: "area must be finite and > 0",
                });
            }
        }

        Ok(())
    }
}

/// External forcing evaluated at time `t`.
pub trait ExternalForcing {
    fn eval(&self, t: f64, f_i: &mut DVector<f64>, f_b: &mut DVector<f64>);
}

/// Imposed contact gap and gap velocity evaluated at time `t`.
///
/// The total gap is `g = q_b + g_imp(t)` and total gap velocity is `gamma = u_b + gamma_imp(t)`.
pub trait ImposedKinematics {
    fn eval(&self, t: f64, g_imp: &mut DVector<f64>, gamma_imp: &mut DVector<f64>);
}

/// Zero external forcing.
#[derive(Debug, Clone, Copy, Default)]
pub struct ZeroForcing;

impl ExternalForcing for ZeroForcing {
    #[inline]
    fn eval(&self, _t: f64, f_i: &mut DVector<f64>, f_b: &mut DVector<f64>) {
        f_i.fill(0.0);
        f_b.fill(0.0);
    }
}

/// Zero imposed gap and velocity.
#[derive(Debug, Clone, Copy, Default)]
pub struct ZeroKinematics;

impl ImposedKinematics for ZeroKinematics {
    #[inline]
    fn eval(&self, _t: f64, g_imp: &mut DVector<f64>, gamma_imp: &mut DVector<f64>) {
        g_imp.fill(0.0);
        gamma_imp.fill(0.0);
    }
}

/// Constant normal initial gap per contact (tangential imposed gap/velocity are zero).
#[derive(Debug, Clone)]
pub struct StaticNormalGap {
    gaps: Vec<f64>,
}

impl StaticNormalGap {
    pub fn new(gaps: Vec<f64>) -> Self {
        Self { gaps }
    }
}

impl ImposedKinematics for StaticNormalGap {
    #[inline]
    fn eval(&self, _t: f64, g_imp: &mut DVector<f64>, gamma_imp: &mut DVector<f64>) {
        g_imp.fill(0.0);
        gamma_imp.fill(0.0);
        for (k, &g0) in self.gaps.iter().enumerate() {
            g_imp[3 * k] = g0;
        }
    }
}
