use nalgebra::{DMatrix, DVector};

/// Per-element internal state carried across time steps (e.g. frictional slip memory).
#[derive(Debug, Clone, Copy)]
pub enum ElementState {
    None,
    Slip2D([f64; 2]),
}

/// Local nonlinear force element `f_nl(q, v)` with analytical Jacobians `df_nl/dq`, `df_nl/dv`.
pub trait LocalNonlinearElement: Send + Sync {
    /// Initial internal state at `t = 0`.
    fn initial_state(&self) -> ElementState {
        ElementState::None
    }

    /// Accumulates the element's force into `f_out` and its analytical Jacobians into
    /// `j_q_out` and `j_v_out`, writing the updated internal state to `state_out`.
    #[allow(clippy::too_many_arguments)]
    fn eval_and_jacobian(
        &self,
        q: &DVector<f64>,
        v: &DVector<f64>,
        state_prev: &ElementState,
        state_out: &mut ElementState,
        f_out: &mut DVector<f64>,
        j_q_out: &mut DMatrix<f64>,
        j_v_out: &mut DMatrix<f64>,
    );
}

/// Cubic stiffness spring along direction `w`: `f_nl = k3 * (w^T q)^3 * w`.
#[derive(Debug, Clone)]
pub struct CubicSpring {
    pub direction: DVector<f64>,
    pub stiffness: f64,
}

impl CubicSpring {
    pub fn new(direction: DVector<f64>, stiffness: f64) -> Self {
        Self {
            direction,
            stiffness,
        }
    }
}

impl LocalNonlinearElement for CubicSpring {
    fn eval_and_jacobian(
        &self,
        q: &DVector<f64>,
        _v: &DVector<f64>,
        _state_prev: &ElementState,
        state_out: &mut ElementState,
        f_out: &mut DVector<f64>,
        j_q_out: &mut DMatrix<f64>,
        _j_v_out: &mut DMatrix<f64>,
    ) {
        *state_out = ElementState::None;
        let u = self.direction.dot(q);
        let f_scalar = self.stiffness * u * u * u;
        let df_scalar = 3.0 * self.stiffness * u * u;

        let n = self.direction.len();
        for i in 0..n {
            let wi = self.direction[i];
            if wi == 0.0 {
                continue;
            }
            f_out[i] += f_scalar * wi;
            for j in 0..n {
                let wj = self.direction[j];
                if wj != 0.0 {
                    j_q_out[(i, j)] += df_scalar * wi * wj;
                }
            }
        }
    }
}

/// Unilateral penalty contact along direction `w`: active when `g = w^T q + initial_gap < 0`.
#[derive(Debug, Clone)]
pub struct UnilateralPenalty {
    pub direction: DVector<f64>,
    pub stiffness: f64,
    pub initial_gap: f64,
}

impl UnilateralPenalty {
    pub fn new(direction: DVector<f64>, stiffness: f64, initial_gap: f64) -> Self {
        Self {
            direction,
            stiffness,
            initial_gap,
        }
    }
}

impl LocalNonlinearElement for UnilateralPenalty {
    fn eval_and_jacobian(
        &self,
        q: &DVector<f64>,
        _v: &DVector<f64>,
        _state_prev: &ElementState,
        state_out: &mut ElementState,
        f_out: &mut DVector<f64>,
        j_q_out: &mut DMatrix<f64>,
        _j_v_out: &mut DMatrix<f64>,
    ) {
        *state_out = ElementState::None;
        let gap = self.direction.dot(q) + self.initial_gap;
        if gap < 0.0 {
            let f_scalar = self.stiffness * gap;
            let n = self.direction.len();
            for i in 0..n {
                let wi = self.direction[i];
                if wi == 0.0 {
                    continue;
                }
                f_out[i] += f_scalar * wi;
                for j in 0..n {
                    let wj = self.direction[j];
                    if wj != 0.0 {
                        j_q_out[(i, j)] += self.stiffness * wi * wj;
                    }
                }
            }
        }
    }
}

/// 3D regularized Coulomb–Signorini penalty contact on generalized coordinates `[dof_n, dof_t1, dof_t2]`.
///
/// Uses an incremental elastic-Coulomb predictor–corrector from the previous time step's slip state.
#[derive(Debug, Clone)]
pub struct PenaltyContact3D {
    pub dof_n: usize,
    pub dof_t1: usize,
    pub dof_t2: usize,
    pub k_n: f64,
    pub k_t: f64,
    pub friction_coeff: f64,
    pub preload_normal: f64,
    pub initial_gap: f64,
}

impl PenaltyContact3D {
    pub fn new(
        dof_n: usize,
        dof_t1: usize,
        dof_t2: usize,
        k_n: f64,
        k_t: f64,
        friction_coeff: f64,
    ) -> Self {
        Self {
            dof_n,
            dof_t1,
            dof_t2,
            k_n,
            k_t,
            friction_coeff,
            preload_normal: 0.0,
            initial_gap: 0.0,
        }
    }

    pub fn with_preload(mut self, preload_normal: f64) -> Self {
        self.preload_normal = preload_normal;
        self
    }

    pub fn with_initial_gap(mut self, initial_gap: f64) -> Self {
        self.initial_gap = initial_gap;
        self
    }
}

impl LocalNonlinearElement for PenaltyContact3D {
    fn initial_state(&self) -> ElementState {
        ElementState::Slip2D([0.0, 0.0])
    }

    fn eval_and_jacobian(
        &self,
        q: &DVector<f64>,
        _v: &DVector<f64>,
        state_prev: &ElementState,
        state_out: &mut ElementState,
        f_out: &mut DVector<f64>,
        j_q_out: &mut DMatrix<f64>,
        _j_v_out: &mut DMatrix<f64>,
    ) {
        let z_prev = match *state_prev {
            ElementState::Slip2D(z) => z,
            ElementState::None => [0.0, 0.0],
        };

        let g_n = q[self.dof_n] + self.initial_gap;
        let normal_force = (self.preload_normal - self.k_n * g_n).max(0.0);
        f_out[self.dof_n] += self.preload_normal - normal_force;
        if normal_force > 0.0 {
            j_q_out[(self.dof_n, self.dof_n)] += self.k_n;
        }

        let u1 = q[self.dof_t1];
        let u2 = q[self.dof_t2];
        let t_tr1 = self.k_t * (u1 - z_prev[0]);
        let t_tr2 = self.k_t * (u2 - z_prev[1]);
        let radius = self.friction_coeff * normal_force;

        if radius <= 0.0 {
            *state_out = ElementState::Slip2D([u1, u2]);
            return;
        }

        let norm_tr = t_tr1.hypot(t_tr2);
        if norm_tr <= radius {
            // Stick
            f_out[self.dof_t1] += t_tr1;
            f_out[self.dof_t2] += t_tr2;
            j_q_out[(self.dof_t1, self.dof_t1)] += self.k_t;
            j_q_out[(self.dof_t2, self.dof_t2)] += self.k_t;
            *state_out = ElementState::Slip2D(z_prev);
        } else {
            // Slip
            let inv_norm = 1.0 / norm_tr;
            let n1 = t_tr1 * inv_norm;
            let n2 = t_tr2 * inv_norm;
            let t1 = radius * n1;
            let t2 = radius * n2;

            f_out[self.dof_t1] += t1;
            f_out[self.dof_t2] += t2;

            let c_tan = radius * inv_norm * self.k_t;
            j_q_out[(self.dof_t1, self.dof_t1)] += c_tan * (1.0 - n1 * n1);
            j_q_out[(self.dof_t1, self.dof_t2)] += c_tan * (-n1 * n2);
            j_q_out[(self.dof_t2, self.dof_t1)] += c_tan * (-n2 * n1);
            j_q_out[(self.dof_t2, self.dof_t2)] += c_tan * (1.0 - n2 * n2);

            if normal_force > 0.0 {
                let c_n = -self.friction_coeff * self.k_n;
                j_q_out[(self.dof_t1, self.dof_n)] += c_n * n1;
                j_q_out[(self.dof_t2, self.dof_n)] += c_n * n2;
            }

            *state_out = ElementState::Slip2D([u1 - t1 / self.k_t, u2 - t2 / self.k_t]);
        }
    }
}
