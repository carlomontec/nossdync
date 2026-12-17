use nalgebra::{DMatrix, DVector};
use nossdync_core::{
    integrate_leapfrog, ContactElement, ContactSolverConfig, ContactSolverMethod, ExternalForcing,
    LeapfrogConfig, MasslessBoundaryModel, StaticNormalGap, ZeroForcing, ZeroKinematics,
};

/// Single 3D massless-boundary contact coupled to a 3-DOF internal oscillator.
///
/// Internal DOFs `[x_n, x_t1, x_t2]` are connected to boundary DOFs `[q_n, q_t1, q_t2]`
/// via coupling stiffness `k_c` and boundary compliance stiffness `k_b`.
fn build_3d_oscillator_model(mu: f64, preload_normal: f64) -> MasslessBoundaryModel {
    let m_ii = DMatrix::from_diagonal(&DVector::from_vec(vec![1.0, 1.0, 1.0]));
    let d_ii = DMatrix::from_diagonal(&DVector::from_vec(vec![0.1, 0.1, 0.1]));
    let k_c = 100.0;
    let k_s = 50.0;
    let k_b = 200.0;

    let k_ii = DMatrix::from_diagonal(&DVector::from_vec(vec![k_s + k_c, k_s + k_c, k_s + k_c]));
    let k_ib = DMatrix::from_diagonal(&DVector::from_vec(vec![-k_c, -k_c, -k_c]));
    let k_bi = k_ib.clone();
    let k_bb = DMatrix::from_diagonal(&DVector::from_vec(vec![k_c + k_b, k_c + k_b, k_c + k_b]));

    MasslessBoundaryModel {
        m_ii,
        d_ii,
        k_ii,
        k_ib,
        k_bi,
        k_bb,
        contacts: vec![ContactElement::new(mu).with_preload(preload_normal)],
    }
}

struct ConstantTangentialForce {
    f_t1: f64,
    f_t2: f64,
}

impl ExternalForcing for ConstantTangentialForce {
    fn eval(&self, _t: f64, f_i: &mut DVector<f64>, f_b: &mut DVector<f64>) {
        f_i.fill(0.0);
        f_b.fill(0.0);
        f_b[1] = self.f_t1;
        f_b[2] = self.f_t2;
    }
}

#[test]
fn pure_stick_under_preload_and_small_tangential_force() {
    let mu = 0.5;
    let preload = 10.0; // Coulomb radius = 5.0
    let model = build_3d_oscillator_model(mu, preload);

    let forcing = ConstantTangentialForce {
        f_t1: 1.5,
        f_t2: -1.0, // ||f_t|| = sqrt(3.25) ~= 1.80 < 5.0
    };
    let q0 = DVector::zeros(3);
    let u0 = DVector::zeros(3);
    let config = LeapfrogConfig::new(0.002, 200);

    let res = integrate_leapfrog(&model, &q0, &u0, &forcing, &ZeroKinematics, &config)
        .expect("pure stick simulation should succeed");

    let last = res.lambda.len() - 1;
    let qb_last = &res.q_b[last];
    let lam_last = &res.lambda[last];

    // Sticking contact has zero tangential displacement and reaction balances applied force.
    assert!(qb_last[1].abs() < 1e-9, "unexpected slip q_t1={}", qb_last[1]);
    assert!(qb_last[2].abs() < 1e-9, "unexpected slip q_t2={}", qb_last[2]);
    assert!((lam_last[1] + 1.5).abs() < 1e-6);
    assert!((lam_last[2] - 1.0).abs() < 1e-6);
}

#[test]
fn stick_slip_respects_coulomb_cone_and_dissipation() {
    let mu = 0.3;
    let preload = 10.0; // Coulomb radius = 3.0
    let model = build_3d_oscillator_model(mu, preload);

    let forcing = ConstantTangentialForce {
        f_t1: 12.0,
        f_t2: 5.0,
    };
    let q0 = DVector::zeros(3);
    let u0 = DVector::zeros(3);
    let config = LeapfrogConfig::new(0.002, 300);

    let res = integrate_leapfrog(&model, &q0, &u0, &forcing, &ZeroKinematics, &config)
        .expect("stick-slip simulation should succeed");

    let mut max_slip = 0.0_f64;
    for m in 1..res.lambda.len() {
        let lam = &res.lambda[m];
        let total_n = lam[0] + preload;
        let norm_t = lam[1].hypot(lam[2]);
        assert!(
            norm_t <= mu * total_n + 1e-8,
            "Coulomb cone violated at step {m}: ||lam_t||={norm_t} > mu*Lambda_n={}",
            mu * total_n
        );

        let dt = config.dt;
        let gamma_t1 = (res.q_b[m][1] - res.q_b[m - 1][1]) / dt;
        let gamma_t2 = (res.q_b[m][2] - res.q_b[m - 1][2]) / dt;
        max_slip = max_slip.max(gamma_t1.hypot(gamma_t2));

        // Friction opposes slip: lambda_t . gamma_t <= 0
        let power = lam[1] * gamma_t1 + lam[2] * gamma_t2;
        assert!(
            power <= 1e-8,
            "non-dissipative friction power {power:.3e} at step {m}"
        );
    }
    assert!(max_slip > 1e-3, "expected nonzero slip, got {max_slip}");
}

#[test]
fn liftoff_yields_zero_contact_forces() {
    let model = build_3d_oscillator_model(0.4, 0.0);
    let q0 = DVector::zeros(3);
    let u0 = DVector::zeros(3);
    let config = LeapfrogConfig::new(0.002, 50);

    let res = integrate_leapfrog(
        &model,
        &q0,
        &u0,
        &ZeroForcing,
        &StaticNormalGap::new(vec![0.05]),
        &config,
    )
    .expect("liftoff simulation should succeed");

    for lam in &res.lambda {
        assert!(lam[0].abs() < 1e-12);
        assert!(lam[1].abs() < 1e-12);
        assert!(lam[2].abs() < 1e-12);
    }
}

#[test]
fn pgs_and_pjor_agree_on_3d_contact() {
    let model = build_3d_oscillator_model(0.3, 10.0);
    let forcing = ConstantTangentialForce {
        f_t1: 8.0,
        f_t2: -6.0,
    };
    let q0 = DVector::zeros(3);
    let u0 = DVector::zeros(3);

    let cfg_pgs = LeapfrogConfig::new(0.002, 150).with_contact_config(ContactSolverConfig {
        method: ContactSolverMethod::ProjectedGaussSeidel,
        relaxation: 1.0,
        ..Default::default()
    });
    let cfg_pjor = LeapfrogConfig::new(0.002, 150).with_contact_config(ContactSolverConfig {
        method: ContactSolverMethod::ProjectedJacobi,
        relaxation: 0.5,
        ..Default::default()
    });

    let res_pgs = integrate_leapfrog(&model, &q0, &u0, &forcing, &ZeroKinematics, &cfg_pgs)
        .expect("PGS should converge");
    let res_pjor = integrate_leapfrog(&model, &q0, &u0, &forcing, &ZeroKinematics, &cfg_pjor)
        .expect("PJOR should converge");

    let diff = (res_pgs.lambda.last().unwrap() - res_pjor.lambda.last().unwrap()).norm();
    assert!(diff < 1e-6, "PGS vs PJOR mismatch: {diff:.3e}");
}

#[test]
fn pjor_converges_and_matches_pgs_on_coupled_patch() {
    // 4-contact strongly coupled 12-DOF patch where K_bb^{-1} has large off-diagonal coupling
    // (naive 0.5 / G_diag PJOR would diverge, while Studer Gershgorin PJOR converges cleanly).
    let nc = 4;
    let nb = 3 * nc;
    let ni = 3;
    let m_ii = DMatrix::identity(ni, ni);
    let d_ii = DMatrix::zeros(ni, ni);
    let k_ii = DMatrix::from_diagonal_element(ni, ni, 50.0);
    let mut k_ib = DMatrix::zeros(ni, nb);
    for c in 0..nc {
        for d in 0..3 {
            k_ib[(d, 3 * c + d)] = -10.0;
        }
    }
    let k_bi = k_ib.transpose();

    // Strongly coupled SPD K_bb: soft overall, stiff relative differences between neighbors.
    let mut k_bb = DMatrix::from_diagonal_element(nb, nb, 100.0);
    for c in 0..(nc - 1) {
        for d in 0..3 {
            let i = 3 * c + d;
            let j = 3 * (c + 1) + d;
            k_bb[(i, i)] += 80.0;
            k_bb[(j, j)] += 80.0;
            k_bb[(i, j)] -= 80.0;
            k_bb[(j, i)] -= 80.0;
        }
    }

    let model = MasslessBoundaryModel {
        m_ii,
        d_ii,
        k_ii,
        k_ib,
        k_bi,
        k_bb,
        contacts: vec![ContactElement::new(0.25).with_preload(5.0); nc],
    };

    let q0 = DVector::zeros(ni);
    let u0 = DVector::from_vec(vec![0.0, 0.5, -0.3]);
    let cfg_pgs = LeapfrogConfig::new(0.002, 50).with_contact_config(ContactSolverConfig {
        method: ContactSolverMethod::ProjectedGaussSeidel,
        relaxation: 1.0,
        ..Default::default()
    });
    let cfg_pjor = LeapfrogConfig::new(0.002, 50).with_contact_config(ContactSolverConfig {
        method: ContactSolverMethod::ProjectedJacobi,
        relaxation: 1.0,
        ..Default::default()
    });

    let res_pgs = integrate_leapfrog(&model, &q0, &u0, &ZeroForcing, &ZeroKinematics, &cfg_pgs)
        .expect("PGS should converge on coupled patch");
    let res_pjor = integrate_leapfrog(&model, &q0, &u0, &ZeroForcing, &ZeroKinematics, &cfg_pjor)
        .expect("Studer Gershgorin PJOR should converge on coupled patch");

    let diff = (res_pgs.lambda.last().unwrap() - res_pjor.lambda.last().unwrap()).norm();
    assert!(diff < 1e-6, "coupled patch PGS vs PJOR mismatch: {diff:.3e}");
}
