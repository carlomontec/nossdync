use nalgebra::{DMatrix, DVector};
use nossdync_core::{
    integrate_leapfrog, ContactElement, LeapfrogConfig, MasslessBoundaryModel, StaticNormalGap,
    ZeroForcing,
};

fn build_bouncing_bar_model(n_elem: usize) -> MasslessBoundaryModel {
    let length = 1.0;
    let e_mod = 1.0;
    let rho = 1.0;
    let area = 1.0;

    let h = length / (n_elem as f64);
    let k_e = e_mod * area / h;
    let dm = rho * area * h;

    let ni = n_elem;
    let nb = 3;

    let mut m_ii = DMatrix::zeros(ni, ni);
    // Lump boundary node's half-element mass onto node 1 so total bar mass is exact (rho * A * L = 1.0).
    m_ii[(0, 0)] = 1.5 * dm;
    for j in 1..(ni - 1) {
        m_ii[(j, j)] = dm;
    }
    m_ii[(ni - 1, ni - 1)] = 0.5 * dm;

    let d_ii = DMatrix::zeros(ni, ni);

    let mut k_ii = DMatrix::zeros(ni, ni);
    for j in 0..ni {
        k_ii[(j, j)] = if j == ni - 1 { k_e } else { 2.0 * k_e };
        if j + 1 < ni {
            k_ii[(j, j + 1)] = -k_e;
            k_ii[(j + 1, j)] = -k_e;
        }
    }

    let mut k_ib = DMatrix::zeros(ni, nb);
    k_ib[(0, 0)] = -k_e;
    let k_bi = k_ib.transpose();

    let mut k_bb = DMatrix::zeros(nb, nb);
    k_bb[(0, 0)] = k_e;
    k_bb[(1, 1)] = 1.0;
    k_bb[(2, 2)] = 1.0;

    MasslessBoundaryModel {
        m_ii,
        d_ii,
        k_ii,
        k_ib,
        k_bi,
        k_bb,
        contacts: vec![ContactElement::new(0.0)],
    }
}

#[test]
fn bouncing_bar_matches_exact_wave_solution() {
    let n_elem = 20;
    let model = build_bouncing_bar_model(n_elem);

    let q_i0 = DVector::zeros(n_elem);
    let u_i0 = DVector::from_element(n_elem, -1.0);
    let g0 = 0.2;

    let dt = 0.005;
    let n_steps = 600; // t_end = 3.0
    let config = LeapfrogConfig::new(dt, n_steps);

    let res = integrate_leapfrog(
        &model,
        &q_i0,
        &u_i0,
        &ZeroForcing,
        &StaticNormalGap::new(vec![g0]),
        &config,
    )
    .expect("leapfrog integration should succeed");

    // 1. Zero penetration: g_n = q_b[0] + g0 >= -1e-8
    let min_gap = res
        .q_b
        .iter()
        .map(|qb| qb[0] + g0)
        .fold(f64::INFINITY, f64::min);
    assert!(
        min_gap >= -1e-8,
        "penetration observed: min_gap = {min_gap:.3e}"
    );

    // 2. Contact onset (~0.2) and separation (~2.2)
    let active_times: Vec<f64> = res
        .time
        .iter()
        .zip(res.lambda.iter())
        .filter(|(_, lam)| lam[0] > 0.05)
        .map(|(&t, _)| t)
        .collect();
    let t_onset = *active_times.first().expect("should impact");
    let t_sep = *active_times.last().expect("should separate");
    assert!(
        (t_onset - 0.2).abs() <= 0.02,
        "unexpected onset time {t_onset} (expected ~0.2)"
    );
    assert!(
        (t_sep - 2.2).abs() <= 0.08,
        "unexpected separation time {t_sep} (expected ~2.2)"
    );

    // 3. Mean contact force over plateau t in [0.5, 1.9] matches F_exact = 1.0 within 5%
    let plateau: Vec<f64> = res
        .time
        .iter()
        .zip(res.lambda.iter())
        .filter(|(&t, _)| (0.5..=1.9).contains(&t))
        .map(|(_, lam)| lam[0])
        .collect();
    let mean_force = plateau.iter().sum::<f64>() / (plateau.len() as f64);
    assert!(
        (mean_force - 1.0).abs() <= 0.05,
        "mean plateau force = {mean_force:.4}, expected ~1.0"
    );

    // 4. Rebound velocity & energy conservation after separation (t = 2.8 -> step 560)
    let s = 560;
    let qi = &res.q_i[s];
    let ui = &res.u_i[s];
    let qb = &res.q_b[s];

    let mean_v = ui.iter().sum::<f64>() / (ui.len() as f64);
    assert!(
        (mean_v - 1.0).abs() <= 0.05,
        "mean rebound velocity = {mean_v:.4}, expected ~1.0"
    );

    let ke = 0.5 * ui.dot(&(&model.m_ii * ui));
    let pe = 0.5
        * (qi.dot(&(&model.k_ii * qi))
            + 2.0 * qi.dot(&(&model.k_ib * qb))
            + qb.dot(&(&model.k_bb * qb)));
    let total_energy = ke + pe;
    let initial_energy = 0.5 * u_i0.dot(&(&model.m_ii * &u_i0));
    let rel_err = (total_energy - initial_energy).abs() / initial_energy;
    assert!(
        rel_err <= 0.03,
        "energy error = {:.2}% (initial={initial_energy:.4}, final={total_energy:.4})",
        rel_err * 100.0
    );
}
