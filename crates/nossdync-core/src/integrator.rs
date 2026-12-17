use nalgebra::{Cholesky, DMatrix, DVector, LU};

use crate::contact::{solve_contact_step, ContactSolverConfig, ContactSolverWorkspace};
use crate::error::NossdyncError;
use crate::model::{ExternalForcing, ImposedKinematics, MasslessBoundaryModel};

/// Configuration for the semi-explicit leapfrog integrator.
#[derive(Debug, Clone)]
pub struct LeapfrogConfig {
    /// Fixed time step `dt > 0`.
    pub dt: f64,
    /// Number of time steps to integrate.
    pub n_steps: usize,
    /// Store every `sample_stride`-th step (default `1`).
    pub sample_stride: usize,
    /// Configuration for the implicit 3D Signorini–Coulomb contact solver.
    pub contact: ContactSolverConfig,
}

impl LeapfrogConfig {
    pub fn new(dt: f64, n_steps: usize) -> Self {
        Self {
            dt,
            n_steps,
            sample_stride: 1,
            contact: ContactSolverConfig::default(),
        }
    }

    pub fn with_sample_stride(mut self, sample_stride: usize) -> Self {
        self.sample_stride = sample_stride;
        self
    }

    pub fn with_contact_config(mut self, contact: ContactSolverConfig) -> Self {
        self.contact = contact;
        self
    }
}

/// Time-history output of a leapfrog integration run.
///
/// Note on velocity staggering: `u_i[s]` stores the half-step velocity `u_i^{m+1/2}` at sample `s`
/// (with `u_i[0]` storing the initial full-step velocity `u_i(0)`).
#[derive(Debug, Clone)]
pub struct SimulationResult {
    pub time: Vec<f64>,
    pub q_i: Vec<DVector<f64>>,
    pub u_i: Vec<DVector<f64>>,
    pub q_b: Vec<DVector<f64>>,
    pub lambda: Vec<DVector<f64>>,
    pub total_contact_iters: usize,
    pub max_contact_iters: usize,
}

/// Integrates a `MasslessBoundaryModel` forward in time using the semi-explicit leapfrog scheme.
///
/// - Internal dynamics are stepped explicitly (or semi-implicitly in velocity if `D_ii != 0`)
///   on a staggered half-step velocity grid.
/// - Boundary static equilibrium and 3D Signorini–Coulomb contact conditions are enforced
///   implicitly at each integer time level `t_{m+1}`.
pub fn integrate_leapfrog<F, K>(
    model: &MasslessBoundaryModel,
    q_i0: &DVector<f64>,
    u_i0: &DVector<f64>,
    forcing: &F,
    kinematics: &K,
    config: &LeapfrogConfig,
) -> Result<SimulationResult, NossdyncError>
where
    F: ExternalForcing,
    K: ImposedKinematics,
{
    model.validate()?;
    if !config.dt.is_finite() || config.dt <= 0.0 {
        return Err(NossdyncError::InvalidTimeStep(config.dt));
    }
    if config.sample_stride == 0 {
        return Err(NossdyncError::InvalidSampleStride(config.sample_stride));
    }

    let ni = model.n_internal();
    let nb = model.n_boundary();

    if q_i0.len() != ni {
        return Err(NossdyncError::DimensionMismatch(format!(
            "q_i0 has length {}, expected {ni}",
            q_i0.len()
        )));
    }
    if u_i0.len() != ni {
        return Err(NossdyncError::DimensionMismatch(format!(
            "u_i0 has length {}, expected {ni}",
            u_i0.len()
        )));
    }

    let dt = config.dt;
    let inv_dt = 1.0 / dt;

    // 1. Precompute boundary compliance W_bb = K_bb^{-1} and Delassus matrix G = (1/dt) * W_bb.
    let chol_kbb = Cholesky::new(model.k_bb.clone())
        .ok_or(NossdyncError::NotPositiveDefinite("k_bb"))?;
    let w_bb = chol_kbb.solve(&DMatrix::identity(nb, nb));
    let g_delassus = &w_bb * inv_dt;

    // 2. Pre-factor internal mass M_ii (for initial acceleration) and A_i = (1/dt)*M_ii + 0.5*D_ii.
    let chol_mii = Cholesky::new(model.m_ii.clone())
        .ok_or(NossdyncError::NotPositiveDefinite("m_ii"))?;
    let a_i = &model.m_ii * inv_dt + &model.d_ii * 0.5;
    let b_i = &model.m_ii * inv_dt - &model.d_ii * 0.5;
    let lu_ai = LU::new(a_i);
    if !lu_ai.is_invertible() {
        return Err(NossdyncError::SingularMatrix("(1/dt)*m_ii + 0.5*d_ii"));
    }

    // 3. Allocate state and scratch buffers once before the time loop.
    let mut q_i = q_i0.clone();
    let mut u_i_half = DVector::zeros(ni);
    let mut q_b = DVector::zeros(nb);
    let mut q_b_prev = DVector::zeros(nb);
    let mut q_b_free = DVector::zeros(nb);
    let mut lambda = DVector::zeros(nb);

    let mut f_i = DVector::zeros(ni);
    let mut f_b = DVector::zeros(nb);
    let mut g_imp = DVector::zeros(nb);
    let mut gamma_imp = DVector::zeros(nb);
    let mut rhs_i = DVector::zeros(ni);
    let mut rhs_b = DVector::zeros(nb);

    let mut contact_ws = ContactSolverWorkspace::new(&g_delassus, config.contact.relaxation);

    let n_samples = config.n_steps / config.sample_stride + 1;
    let mut res_time = Vec::with_capacity(n_samples);
    let mut res_q_i = Vec::with_capacity(n_samples);
    let mut res_u_i = Vec::with_capacity(n_samples);
    let mut res_q_b = Vec::with_capacity(n_samples);
    let mut res_lambda = Vec::with_capacity(n_samples);

    let mut total_contact_iters = 0usize;
    let mut max_contact_iters = 0usize;

    // 4. Initial boundary solve at t = 0.
    forcing.eval(0.0, &mut f_i, &mut f_b);
    kinematics.eval(0.0, &mut g_imp, &mut gamma_imp);

    rhs_b.copy_from(&f_b);
    model.k_bi.mul_to(&q_i, &mut q_b_free); // temporary use of q_b_free
    rhs_b -= &q_b_free;
    w_bb.mul_to(&rhs_b, &mut q_b_free);

    if nb > 0 {
        let (iters, _) = solve_contact_step(
            0,
            dt,
            &g_delassus,
            &model.contacts,
            &q_b_free,
            &q_b_prev,
            &g_imp,
            &gamma_imp,
            &mut lambda,
            &config.contact,
            &mut contact_ws,
        )?;
        total_contact_iters += iters;
        max_contact_iters = max_contact_iters.max(iters);
    }

    w_bb.mul_to(&lambda, &mut q_b);
    q_b += &q_b_free;

    // 5. Initial acceleration and half-step velocity u_i^{-1/2} = u_i^0 - (dt/2) * a_i^0.
    // rhs_i = f_i - D_ii * u_i0 - K_ii * q_i - K_ib * q_b
    rhs_i.copy_from(&f_i);
    rhs_i.gemv(-1.0, &model.d_ii, u_i0, 1.0);
    rhs_i.gemv(-1.0, &model.k_ii, &q_i, 1.0);
    rhs_i.gemv(-1.0, &model.k_ib, &q_b, 1.0);
    chol_mii.solve_mut(&mut rhs_i);
    u_i_half.copy_from(u_i0);
    u_i_half.axpy(-0.5 * dt, &rhs_i, 1.0);

    // Record t = 0 sample
    res_time.push(0.0);
    res_q_i.push(q_i.clone());
    res_u_i.push(u_i0.clone());
    res_q_b.push(q_b.clone());
    res_lambda.push(lambda.clone());

    // 6. Main zero-allocation leapfrog loop.
    for m in 0..config.n_steps {
        let t_m = (m as f64) * dt;
        let t_next = ((m + 1) as f64) * dt;

        // Internal velocity step: A_i * u_i^{m+1/2} = B_i * u_i^{m-1/2} + f_i(t_m) - K_ii*q_i^m - K_ib*q_b^m
        forcing.eval(t_m, &mut f_i, &mut f_b);
        rhs_i.copy_from(&f_i);
        rhs_i.gemv(1.0, &b_i, &u_i_half, 1.0);
        rhs_i.gemv(-1.0, &model.k_ii, &q_i, 1.0);
        rhs_i.gemv(-1.0, &model.k_ib, &q_b, 1.0);
        if !lu_ai.solve_mut(&mut rhs_i) {
            return Err(NossdyncError::SingularMatrix("(1/dt)*m_ii + 0.5*d_ii"));
        }
        u_i_half.copy_from(&rhs_i);

        // Internal position update: q_i^{m+1} = q_i^m + dt * u_i^{m+1/2}
        q_i.axpy(dt, &u_i_half, 1.0);

        // Boundary free displacement at t_{m+1}
        forcing.eval(t_next, &mut f_i, &mut f_b);
        kinematics.eval(t_next, &mut g_imp, &mut gamma_imp);

        rhs_b.copy_from(&f_b);
        rhs_b.gemv(-1.0, &model.k_bi, &q_i, 1.0);
        w_bb.mul_to(&rhs_b, &mut q_b_free);

        q_b_prev.copy_from(&q_b);

        if nb > 0 {
            let (iters, _) = solve_contact_step(
                m + 1,
                dt,
                &g_delassus,
                &model.contacts,
                &q_b_free,
                &q_b_prev,
                &g_imp,
                &gamma_imp,
                &mut lambda,
                &config.contact,
                &mut contact_ws,
            )?;
            total_contact_iters += iters;
            max_contact_iters = max_contact_iters.max(iters);
        }

        w_bb.mul_to(&lambda, &mut q_b);
        q_b += &q_b_free;

        if (m + 1) % config.sample_stride == 0 {
            res_time.push(t_next);
            res_q_i.push(q_i.clone());
            res_u_i.push(u_i_half.clone());
            res_q_b.push(q_b.clone());
            res_lambda.push(lambda.clone());
        }
    }

    Ok(SimulationResult {
        time: res_time,
        q_i: res_q_i,
        u_i: res_u_i,
        q_b: res_q_b,
        lambda: res_lambda,
        total_contact_iters,
        max_contact_iters,
    })
}
