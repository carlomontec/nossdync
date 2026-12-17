use nalgebra::{DMatrix, DVector, LU};

use crate::error::NossdyncError;
use crate::nonlinear::{ElementState, LocalNonlinearElement};

/// General linear/nonlinear mechanical system:
/// `M * ddot(q) + D * dot(q) + K * q + f_nl(q, dot(q)) = f_ex(t)`.
///
/// Symmetry and positive definiteness of `M`, `D`, `K` are not required, allowing
/// singular mass matrices (e.g. massless boundaries) and gyroscopic/circulatory terms.
pub struct MechanicalSystem {
    pub m: DMatrix<f64>,
    pub d: DMatrix<f64>,
    pub k: DMatrix<f64>,
    pub nonlinear_elements: Vec<Box<dyn LocalNonlinearElement>>,
}

impl MechanicalSystem {
    pub fn new(m: DMatrix<f64>, d: DMatrix<f64>, k: DMatrix<f64>) -> Self {
        Self {
            m,
            d,
            k,
            nonlinear_elements: Vec::new(),
        }
    }

    pub fn with_element(mut self, elem: Box<dyn LocalNonlinearElement>) -> Self {
        self.nonlinear_elements.push(elem);
        self
    }

    pub fn n_dofs(&self) -> usize {
        self.m.nrows()
    }

    pub fn validate(&self) -> Result<(), NossdyncError> {
        let n = self.m.nrows();
        let check = |mat: &DMatrix<f64>, name: &str| -> Result<(), NossdyncError> {
            if mat.nrows() != n || mat.ncols() != n {
                return Err(NossdyncError::DimensionMismatch(format!(
                    "{name} has shape {}x{}, expected {n}x{n}",
                    mat.nrows(),
                    mat.ncols()
                )));
            }
            Ok(())
        };
        check(&self.m, "m")?;
        check(&self.d, "d")?;
        check(&self.k, "k")?;
        Ok(())
    }
}

/// External forcing `f_ex(t)` for `MechanicalSystem`.
pub trait SystemForcing {
    fn eval(&self, t: f64, f_ex: &mut DVector<f64>);
}

/// Zero external forcing for `MechanicalSystem`.
#[derive(Debug, Clone, Copy, Default)]
pub struct ZeroSystemForcing;

impl SystemForcing for ZeroSystemForcing {
    #[inline]
    fn eval(&self, _t: f64, f_ex: &mut DVector<f64>) {
        f_ex.fill(0.0);
    }
}

/// Parameters for the equilibrium-averaged Newmark / Generalized-α family.
#[derive(Debug, Clone, Copy)]
pub struct GenAlphaParams {
    pub alpha_m: f64,
    pub alpha_f: f64,
    pub beta: f64,
    pub gamma: f64,
}

impl GenAlphaParams {
    /// Chung–Hulbert (1993) optimal second-order Generalized-α parameters from high-frequency
    /// spectral radius `rho_inf in [0.0, 1.0]`.
    pub fn from_spectral_radius(rho_inf: f64) -> Result<Self, NossdyncError> {
        if !rho_inf.is_finite() || !(0.0..=1.0).contains(&rho_inf) {
            return Err(NossdyncError::InvalidParameter(
                "rho_inf must be in [0.0, 1.0]",
            ));
        }
        let alpha_m = (2.0 * rho_inf - 1.0) / (rho_inf + 1.0);
        let alpha_f = rho_inf / (rho_inf + 1.0);
        let gamma = 0.5 - alpha_m + alpha_f;
        let beta = 0.25 * (1.0 - alpha_m + alpha_f).powi(2);
        Ok(Self {
            alpha_m,
            alpha_f,
            beta,
            gamma,
        })
    }

    /// Classical Newmark method (`alpha_m = alpha_f = 0`).
    pub fn newmark(beta: f64, gamma: f64) -> Self {
        Self {
            alpha_m: 0.0,
            alpha_f: 0.0,
            beta,
            gamma,
        }
    }

    /// Average constant acceleration Newmark (`beta = 0.25`, `gamma = 0.5`).
    pub fn newmark_average_acceleration() -> Self {
        Self::newmark(0.25, 0.5)
    }

    /// Hilber–Hughes–Taylor (HHT-α) method with `alpha_f in [0.0, 1/3]`.
    pub fn hht(alpha_f: f64) -> Self {
        Self {
            alpha_m: 0.0,
            alpha_f,
            beta: 0.25 * (1.0 + alpha_f).powi(2),
            gamma: 0.5 + alpha_f,
        }
    }

    /// Custom Generalized-α / Czekanski parameters.
    pub fn custom(alpha_m: f64, alpha_f: f64, beta: f64, gamma: f64) -> Self {
        Self {
            alpha_m,
            alpha_f,
            beta,
            gamma,
        }
    }
}

/// Configuration for `integrate_gen_alpha`.
#[derive(Debug, Clone)]
pub struct GenAlphaConfig {
    pub dt: f64,
    pub n_steps: usize,
    pub sample_stride: usize,
    pub params: GenAlphaParams,
    pub abs_tol: f64,
    pub rel_tol: f64,
    pub max_newton_iter: usize,
}

impl GenAlphaConfig {
    pub fn new(dt: f64, n_steps: usize, params: GenAlphaParams) -> Self {
        Self {
            dt,
            n_steps,
            sample_stride: 1,
            params,
            abs_tol: 1e-10,
            rel_tol: 1e-8,
            max_newton_iter: 30,
        }
    }

    pub fn with_sample_stride(mut self, sample_stride: usize) -> Self {
        self.sample_stride = sample_stride;
        self
    }

    pub fn with_tolerances(mut self, abs_tol: f64, rel_tol: f64, max_newton_iter: usize) -> Self {
        self.abs_tol = abs_tol;
        self.rel_tol = rel_tol;
        self.max_newton_iter = max_newton_iter;
        self
    }
}

/// Time-history output of a Generalized-α integration run.
#[derive(Debug, Clone)]
pub struct GenAlphaResult {
    pub time: Vec<f64>,
    pub q: Vec<DVector<f64>>,
    pub v: Vec<DVector<f64>>,
    pub a: Vec<DVector<f64>>,
    pub total_newton_iters: usize,
    pub max_newton_iters: usize,
}

/// Integrates a `MechanicalSystem` using the Generalized-α / Newmark family with
/// analytical-Jacobian Newton–Raphson.
pub fn integrate_gen_alpha<F: SystemForcing>(
    system: &MechanicalSystem,
    q0: &DVector<f64>,
    v0: &DVector<f64>,
    a0_opt: Option<&DVector<f64>>,
    forcing: &F,
    config: &GenAlphaConfig,
) -> Result<GenAlphaResult, NossdyncError> {
    system.validate()?;
    if !config.dt.is_finite() || config.dt <= 0.0 {
        return Err(NossdyncError::InvalidTimeStep(config.dt));
    }
    if config.sample_stride == 0 {
        return Err(NossdyncError::InvalidSampleStride(config.sample_stride));
    }
    if config.params.beta <= 0.0 || !config.params.beta.is_finite() {
        return Err(NossdyncError::InvalidParameter("beta must be > 0"));
    }

    let n = system.n_dofs();
    if q0.len() != n {
        return Err(NossdyncError::DimensionMismatch(format!(
            "q0 has length {}, expected {n}",
            q0.len()
        )));
    }
    if v0.len() != n {
        return Err(NossdyncError::DimensionMismatch(format!(
            "v0 has length {}, expected {n}",
            v0.len()
        )));
    }
    if let Some(a0) = a0_opt {
        if a0.len() != n {
            return Err(NossdyncError::DimensionMismatch(format!(
                "a0 has length {}, expected {n}",
                a0.len()
            )));
        }
    }

    let dt = config.dt;
    let p = config.params;
    let one_m_am = 1.0 - p.alpha_m;
    let one_m_af = 1.0 - p.alpha_f;

    let a1 = 1.0 / (p.beta * dt * dt);
    let a2 = 1.0 / (p.beta * dt);
    let a3 = (1.0 - 2.0 * p.beta) / (2.0 * p.beta);
    let a4 = p.gamma / (p.beta * dt);
    let a5 = 1.0 - p.gamma / p.beta;
    let a6 = (1.0 - p.gamma / (2.0 * p.beta)) * dt;

    // Constant linear part of the Newton tangent matrix.
    let j_lin = &system.m * (one_m_am * a1) + &system.d * (one_m_af * a4) + &system.k * one_m_af;

    let mut states_prev: Vec<ElementState> = system
        .nonlinear_elements
        .iter()
        .map(|e| e.initial_state())
        .collect();
    let mut states_trial = states_prev.clone();

    let mut q_s = q0.clone();
    let mut v_s = v0.clone();
    let mut f_ex_s = DVector::zeros(n);
    let mut f_nl_s = DVector::zeros(n);
    let mut j_q = DMatrix::zeros(n, n);
    let mut j_v = DMatrix::zeros(n, n);

    forcing.eval(0.0, &mut f_ex_s);
    eval_elements(
        &system.nonlinear_elements,
        &q_s,
        &v_s,
        &states_prev,
        &mut states_trial,
        &mut f_nl_s,
        &mut j_q,
        &mut j_v,
    );
    states_prev.clone_from_slice(&states_trial);

    let mut a_s = if let Some(a0) = a0_opt {
        a0.clone()
    } else {
        let mut rhs0 = &f_ex_s - &system.d * &v_s - &system.k * &q_s - &f_nl_s;
        let m_norm = system.m.amax();
        let active: Vec<usize> = (0..n)
            .filter(|&i| {
                (0..n).any(|j| {
                    system.m[(i, j)].abs() > 1e-14 * m_norm
                        || system.m[(j, i)].abs() > 1e-14 * m_norm
                })
            })
            .collect();
        if active.len() == n {
            let lu_m = LU::new(system.m.clone());
            if lu_m.is_invertible() && lu_m.solve_mut(&mut rhs0) {
                rhs0
            } else {
                DVector::zeros(n)
            }
        } else if !active.is_empty() {
            let na = active.len();
            let mut m_sub = DMatrix::zeros(na, na);
            let mut rhs_sub = DVector::zeros(na);
            for (r_new, &r_old) in active.iter().enumerate() {
                rhs_sub[r_new] = rhs0[r_old];
                for (c_new, &c_old) in active.iter().enumerate() {
                    m_sub[(r_new, c_new)] = system.m[(r_old, c_old)];
                }
            }
            let lu_sub = LU::new(m_sub);
            let mut a_full = DVector::zeros(n);
            if lu_sub.is_invertible() && lu_sub.solve_mut(&mut rhs_sub) {
                for (r_new, &r_old) in active.iter().enumerate() {
                    a_full[r_old] = rhs_sub[r_new];
                }
            }
            a_full
        } else {
            DVector::zeros(n)
        }
    };

    let n_samples = config.n_steps / config.sample_stride + 1;
    let mut res_time = Vec::with_capacity(n_samples);
    let mut res_q = Vec::with_capacity(n_samples);
    let mut res_v = Vec::with_capacity(n_samples);
    let mut res_a = Vec::with_capacity(n_samples);

    res_time.push(0.0);
    res_q.push(q_s.clone());
    res_v.push(v_s.clone());
    res_a.push(a_s.clone());

    let mut q_e = DVector::zeros(n);
    let mut v_e = DVector::zeros(n);
    let mut a_e = DVector::zeros(n);
    let mut dq = DVector::zeros(n);
    let mut f_ex_e = DVector::zeros(n);
    let mut f_nl_e = DVector::zeros(n);
    let mut r_s = DVector::zeros(n);
    let mut residual = DVector::zeros(n);
    let mut j_tan = DMatrix::zeros(n, n);

    let mut total_newton_iters = 0usize;
    let mut max_newton_iters = 0usize;

    for m in 0..config.n_steps {
        let t_next = ((m + 1) as f64) * dt;
        forcing.eval(t_next, &mut f_ex_e);

        // Previous-step equilibrium averaging contribution:
        // r_S = alpha_m * M * a_S + alpha_f * (D * v_S + K * q_S + f_nl_S - f_ex_S)
        r_s.fill(0.0);
        if p.alpha_m != 0.0 {
            r_s.gemv(p.alpha_m, &system.m, &a_s, 1.0);
        }
        if p.alpha_f != 0.0 {
            r_s.gemv(p.alpha_f, &system.d, &v_s, 1.0);
            r_s.gemv(p.alpha_f, &system.k, &q_s, 1.0);
            r_s.axpy(p.alpha_f, &f_nl_s, 1.0);
            r_s.axpy(-p.alpha_f, &f_ex_s, 1.0);
        }

        // Second-order kinematic predictor
        q_e.copy_from(&q_s);
        q_e.axpy(dt, &v_s, 1.0);
        q_e.axpy(0.5 * dt * dt, &a_s, 1.0);

        let f_ext_scale = f_ex_e.amax().max(f_ex_s.amax());
        let mut converged = false;
        let mut last_res = f64::INFINITY;

        for iter in 0..config.max_newton_iter {
            // dq = q_e - q_s
            dq.copy_from(&q_e);
            dq -= &q_s;

            // a_e = a1 * dq - a2 * v_s - a3 * a_s
            a_e.copy_from(&dq);
            a_e *= a1;
            a_e.axpy(-a2, &v_s, 1.0);
            a_e.axpy(-a3, &a_s, 1.0);

            // v_e = a4 * dq + a5 * v_s + a6 * a_s
            v_e.copy_from(&dq);
            v_e *= a4;
            v_e.axpy(a5, &v_s, 1.0);
            v_e.axpy(a6, &a_s, 1.0);

            eval_elements(
                &system.nonlinear_elements,
                &q_e,
                &v_e,
                &states_prev,
                &mut states_trial,
                &mut f_nl_e,
                &mut j_q,
                &mut j_v,
            );

            // residual = (1 - alpha_m) * M * a_e + (1 - alpha_f) * (D * v_e + K * q_e + f_nl_e - f_ex_e) + r_s
            residual.copy_from(&r_s);
            residual.gemv(one_m_am, &system.m, &a_e, 1.0);
            residual.gemv(one_m_af, &system.d, &v_e, 1.0);
            residual.gemv(one_m_af, &system.k, &q_e, 1.0);
            residual.axpy(one_m_af, &f_nl_e, 1.0);
            residual.axpy(-one_m_af, &f_ex_e, 1.0);

            let f_scale = f_ext_scale
                .max((&system.k * &q_e).amax())
                .max((&system.m * &a_e).amax())
                .max(f_nl_e.amax());
            last_res = residual.amax();
            if last_res <= config.abs_tol + config.rel_tol * f_scale {
                let used = iter + 1;
                total_newton_iters += used;
                max_newton_iters = max_newton_iters.max(used);
                converged = true;
                break;
            }

            // j_tan = j_lin + (1 - alpha_f) * (j_q + a4 * j_v)
            j_tan.copy_from(&j_lin);
            let scale_v = one_m_af * a4;
            for (t, (&jq, &jv)) in j_tan.iter_mut().zip(j_q.iter().zip(j_v.iter())) {
                *t += one_m_af * jq + scale_v * jv;
            }

            let lu = LU::new(j_tan.clone());
            if !lu.is_invertible() || !lu.solve_mut(&mut residual) {
                return Err(NossdyncError::SingularMatrix("Newton tangent Jacobian"));
            }
            q_e -= &residual;
        }

        if !converged {
            return Err(NossdyncError::NewtonNotConverged {
                step: m + 1,
                residual: last_res,
                max_iter: config.max_newton_iter,
            });
        }

        states_prev.clone_from_slice(&states_trial);
        q_s.copy_from(&q_e);
        v_s.copy_from(&v_e);
        a_s.copy_from(&a_e);
        f_nl_s.copy_from(&f_nl_e);
        f_ex_s.copy_from(&f_ex_e);

        if (m + 1) % config.sample_stride == 0 {
            res_time.push(t_next);
            res_q.push(q_s.clone());
            res_v.push(v_s.clone());
            res_a.push(a_s.clone());
        }
    }

    Ok(GenAlphaResult {
        time: res_time,
        q: res_q,
        v: res_v,
        a: res_a,
        total_newton_iters,
        max_newton_iters,
    })
}

#[allow(clippy::too_many_arguments)]
fn eval_elements(
    elements: &[Box<dyn LocalNonlinearElement>],
    q: &DVector<f64>,
    v: &DVector<f64>,
    states_prev: &[ElementState],
    states_out: &mut [ElementState],
    f_out: &mut DVector<f64>,
    j_q_out: &mut DMatrix<f64>,
    j_v_out: &mut DMatrix<f64>,
) {
    f_out.fill(0.0);
    j_q_out.fill(0.0);
    j_v_out.fill(0.0);
    for (idx, elem) in elements.iter().enumerate() {
        elem.eval_and_jacobian(
            q,
            v,
            &states_prev[idx],
            &mut states_out[idx],
            f_out,
            j_q_out,
            j_v_out,
        );
    }
}
