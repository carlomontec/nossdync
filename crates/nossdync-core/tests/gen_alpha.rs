use std::f64::consts::PI;

use nalgebra::{DMatrix, DVector};
use nossdync_core::{
    integrate_gen_alpha, run_parallel_sweep, CubicSpring, GenAlphaConfig, GenAlphaParams,
    MechanicalSystem, PenaltyContact3D, SystemForcing, ZeroSystemForcing,
};

#[test]
fn linear_oscillator_energy_and_dissipation() {
    let omega = 2.0 * PI;
    let m = DMatrix::from_element(1, 1, 1.0);
    let d = DMatrix::zeros(1, 1);
    let k = DMatrix::from_element(1, 1, omega * omega);
    let sys = MechanicalSystem::new(m, d, k);

    let q0 = DVector::from_element(1, 1.0);
    let v0 = DVector::zeros(1);
    let dt = 0.005;
    let n_steps = 400; // 2 periods

    // 1. rho_inf = 1.0 (energy-conserving)
    let cfg_cons = GenAlphaConfig::new(dt, n_steps, GenAlphaParams::from_spectral_radius(1.0).unwrap());
    let res_cons = integrate_gen_alpha(&sys, &q0, &v0, None, &ZeroSystemForcing, &cfg_cons)
        .expect("conservative gen-alpha should succeed");

    let e0 = 0.5 * omega * omega;
    for s in 0..res_cons.time.len() {
        let e = 0.5 * res_cons.v[s][0].powi(2) + 0.5 * omega * omega * res_cons.q[s][0].powi(2);
        assert!(
            (e - e0).abs() / e0 < 1e-10,
            "energy drift at step {s}: e={e}, e0={e0}"
        );
    }
    let q_end = res_cons.q.last().unwrap()[0];
    assert!((q_end - 1.0).abs() < 5e-3, "expected q(2) ~ 1.0, got {q_end}");

    // 2. rho_inf = 0.5 (high-frequency dissipation)
    let cfg_diss = GenAlphaConfig::new(dt, n_steps, GenAlphaParams::from_spectral_radius(0.5).unwrap());
    let res_diss = integrate_gen_alpha(&sys, &q0, &v0, None, &ZeroSystemForcing, &cfg_diss)
        .expect("dissipative gen-alpha should succeed");
    let e_end = 0.5 * res_diss.v.last().unwrap()[0].powi(2)
        + 0.5 * omega * omega * res_diss.q.last().unwrap()[0].powi(2);
    assert!(e_end < e0, "expected numerical dissipation, got e_end={e_end} >= e0={e0}");
}

#[test]
fn duffing_oscillator_energy_conservation() {
    let k_lin = 10.0;
    let k_3 = 50.0;
    let m = DMatrix::from_element(1, 1, 1.0);
    let d = DMatrix::zeros(1, 1);
    let k = DMatrix::from_element(1, 1, k_lin);
    let sys = MechanicalSystem::new(m, d, k)
        .with_element(Box::new(CubicSpring::new(DVector::from_element(1, 1.0), k_3)));

    let q0 = DVector::from_element(1, 1.0);
    let v0 = DVector::zeros(1);
    let dt = 0.002;
    let n_steps = 1000;
    let cfg = GenAlphaConfig::new(dt, n_steps, GenAlphaParams::from_spectral_radius(1.0).unwrap());

    let res = integrate_gen_alpha(&sys, &q0, &v0, None, &ZeroSystemForcing, &cfg)
        .expect("Duffing gen-alpha should converge");

    assert!(
        res.max_newton_iters <= 6,
        "expected fast Newton convergence, got max_iters={}",
        res.max_newton_iters
    );

    let hamiltonian = |q: f64, v: f64| 0.5 * v * v + 0.5 * k_lin * q * q + 0.25 * k_3 * q.powi(4);
    let e0 = hamiltonian(q0[0], v0[0]);
    for s in 0..res.time.len() {
        let e = hamiltonian(res.q[s][0], res.v[s][0]);
        let rel = (e - e0).abs() / e0;
        assert!(rel < 1e-3, "Duffing Hamiltonian drift {rel:.3e} at step {s}");
    }
}

struct ConstantForce3D {
    f: [f64; 3],
}

impl SystemForcing for ConstantForce3D {
    fn eval(&self, _t: f64, f_ex: &mut DVector<f64>) {
        f_ex[0] = self.f[0];
        f_ex[1] = self.f[1];
        f_ex[2] = self.f[2];
    }
}

fn build_3d_penalty_system(k_n: f64, k_t: f64, mu: f64, preload: f64, gap0: f64) -> MechanicalSystem {
    let m = DMatrix::from_diagonal(&DVector::from_vec(vec![1.0, 1.0, 1.0]));
    let d = DMatrix::from_diagonal(&DVector::from_vec(vec![2.0, 2.0, 2.0]));
    let k = DMatrix::from_diagonal(&DVector::from_vec(vec![100.0, 100.0, 100.0]));
    MechanicalSystem::new(m, d, k).with_element(Box::new(
        PenaltyContact3D::new(0, 1, 2, k_n, k_t, mu)
            .with_preload(preload)
            .with_initial_gap(gap0),
    ))
}

#[test]
fn penalty_contact_3d_stick_slip_and_liftoff() {
    let q0 = DVector::zeros(3);
    let v0 = DVector::zeros(3);
    let params = GenAlphaParams::from_spectral_radius(0.8).unwrap();

    // 1. Pure stick: preload = 10, mu = 0.5 -> Coulomb radius = 5.0; f_t = (2.0, -1.0) -> ||f_t|| = 2.24 < 5.0
    let sys_stick = build_3d_penalty_system(1e4, 1e4, 0.5, 10.0, 0.0);
    let res_stick = integrate_gen_alpha(
        &sys_stick,
        &q0,
        &v0,
        None,
        &ConstantForce3D { f: [0.0, 2.0, -1.0] },
        &GenAlphaConfig::new(0.002, 200, params),
    )
    .expect("pure stick should converge");
    let q_end = res_stick.q.last().unwrap();
    // Tangential deflection is bounded by ~||f_t|| / k_t = 2.24e-4 (no macroscopic slip)
    assert!(q_end[1].hypot(q_end[2]) < 5e-4, "unexpected slip: {:?}", q_end);

    // 2. Stick-slip: preload = 10, mu = 0.3 -> radius = 3.0; f_t = (12.0, 5.0)
    let sys_slip = build_3d_penalty_system(1e4, 1e4, 0.3, 10.0, 0.0);
    let res_slip = integrate_gen_alpha(
        &sys_slip,
        &q0,
        &v0,
        None,
        &ConstantForce3D { f: [0.0, 12.0, 5.0] },
        &GenAlphaConfig::new(0.002, 300, params),
    )
    .expect("stick-slip should converge");
    let q_slip_end = res_slip.q.last().unwrap();
    // Macroscopic slip occurs: tangential displacement >> 3.0 / k_t
    assert!(
        q_slip_end[1].hypot(q_slip_end[2]) > 0.05,
        "expected macroscopic slip, got {:?}",
        q_slip_end
    );

    // 3. Liftoff: preload = 0, positive initial gap = 0.1 -> no contact force
    let sys_open = build_3d_penalty_system(1e4, 1e4, 0.4, 0.0, 0.1);
    let res_open = integrate_gen_alpha(
        &sys_open,
        &q0,
        &v0,
        None,
        &ConstantForce3D { f: [0.0, 5.0, 0.0] },
        &GenAlphaConfig::new(0.002, 100, params),
    )
    .expect("liftoff should converge");
    // Compare against unconstrained linear response in dof 1
    let sys_free = MechanicalSystem::new(
        DMatrix::from_diagonal(&DVector::from_vec(vec![1.0, 1.0, 1.0])),
        DMatrix::from_diagonal(&DVector::from_vec(vec![2.0, 2.0, 2.0])),
        DMatrix::from_diagonal(&DVector::from_vec(vec![100.0, 100.0, 100.0])),
    );
    let res_free = integrate_gen_alpha(
        &sys_free,
        &q0,
        &v0,
        None,
        &ConstantForce3D { f: [0.0, 5.0, 0.0] },
        &GenAlphaConfig::new(0.002, 100, params),
    )
    .unwrap();
    assert!((res_open.q.last().unwrap()[1] - res_free.q.last().unwrap()[1]).abs() < 1e-12);
}

struct HarmonicForcing {
    omega: f64,
}

impl SystemForcing for HarmonicForcing {
    fn eval(&self, t: f64, f_ex: &mut DVector<f64>) {
        f_ex[0] = (self.omega * t).sin();
    }
}

#[test]
fn parallel_frequency_sweep_matches_sequential() {
    let freqs: Vec<f64> = (1..=8).map(|i| 0.5 * (i as f64)).collect();
    let run_one = |&omega: &f64| -> Result<f64, nossdync_core::NossdyncError> {
        let sys = MechanicalSystem::new(
            DMatrix::from_element(1, 1, 1.0),
            DMatrix::from_element(1, 1, 0.1),
            DMatrix::from_element(1, 1, 4.0),
        )
        .with_element(Box::new(CubicSpring::new(DVector::from_element(1, 1.0), 10.0)));
        let cfg = GenAlphaConfig::new(0.01, 200, GenAlphaParams::from_spectral_radius(0.9)?);
        let res = integrate_gen_alpha(
            &sys,
            &DVector::zeros(1),
            &DVector::zeros(1),
            None,
            &HarmonicForcing { omega },
            &cfg,
        )?;
        Ok(res.q.iter().map(|q| q[0].abs()).fold(0.0_f64, f64::max))
    };

    let seq: Vec<f64> = freqs.iter().map(|f| run_one(f).unwrap()).collect();
    let par: Vec<f64> = run_parallel_sweep(&freqs, run_one)
        .into_iter()
        .map(|r| r.unwrap())
        .collect();

    assert_eq!(seq.len(), par.len());
    for (s, p) in seq.iter().zip(par.iter()) {
        assert!((s - p).abs() < 1e-14);
    }
}
