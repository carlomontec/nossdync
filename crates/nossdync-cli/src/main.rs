use std::time::Instant;

use nalgebra::{DMatrix, DVector};
use nossdync_core::{
    integrate_leapfrog, ContactElement, LeapfrogConfig, MasslessBoundaryModel, StaticNormalGap,
    ZeroForcing,
};

fn build_bouncing_bar(n_elem: usize) -> MasslessBoundaryModel {
    let h = 1.0 / (n_elem as f64);
    let k_e = 1.0 / h;
    let dm = h;

    let mut m_ii = DMatrix::zeros(n_elem, n_elem);
    m_ii[(0, 0)] = 1.5 * dm;
    for j in 1..(n_elem - 1) {
        m_ii[(j, j)] = dm;
    }
    m_ii[(n_elem - 1, n_elem - 1)] = 0.5 * dm;

    let d_ii = DMatrix::zeros(n_elem, n_elem);
    let mut k_ii = DMatrix::zeros(n_elem, n_elem);
    for j in 0..n_elem {
        k_ii[(j, j)] = if j == n_elem - 1 { k_e } else { 2.0 * k_e };
        if j + 1 < n_elem {
            k_ii[(j, j + 1)] = -k_e;
            k_ii[(j + 1, j)] = -k_e;
        }
    }

    let mut k_ib = DMatrix::zeros(n_elem, 3);
    k_ib[(0, 0)] = -k_e;
    let k_bi = k_ib.transpose();

    let mut k_bb = DMatrix::zeros(3, 3);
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

fn main() {
    let n_elem = 40;
    let n_steps = 10_000;
    let dt = 0.0003; // t_end = 3.0
    let g0 = 0.2;

    let model = build_bouncing_bar(n_elem);
    let q_i0 = DVector::zeros(n_elem);
    let u_i0 = DVector::from_element(n_elem, -1.0);
    let config = LeapfrogConfig::new(dt, n_steps);

    let t0 = Instant::now();
    let res = integrate_leapfrog(
        &model,
        &q_i0,
        &u_i0,
        &ZeroForcing,
        &StaticNormalGap::new(vec![g0]),
        &config,
    )
    .expect("bouncing bar benchmark failed");
    let elapsed = t0.elapsed();

    let active_times: Vec<f64> = res
        .time
        .iter()
        .zip(res.lambda.iter())
        .filter(|(_, lam)| lam[0] > 0.05)
        .map(|(&t, _)| t)
        .collect();
    let t_onset = active_times.first().copied().unwrap_or(0.0);
    let t_sep = active_times.last().copied().unwrap_or(0.0);

    let plateau: Vec<f64> = res
        .time
        .iter()
        .zip(res.lambda.iter())
        .filter(|(&t, _)| (0.5..=1.9).contains(&t))
        .map(|(_, lam)| lam[0])
        .collect();
    let mean_force = plateau.iter().sum::<f64>() / (plateau.len().max(1) as f64);

    let s = res.time.len() - 1;
    let qi = &res.q_i[s];
    let ui = &res.u_i[s];
    let qb = &res.q_b[s];
    let ke = 0.5 * ui.dot(&(&model.m_ii * ui));
    let pe = 0.5
        * (qi.dot(&(&model.k_ii * qi))
            + 2.0 * qi.dot(&(&model.k_ib * qb))
            + qb.dot(&(&model.k_bb * qb)));
    let e0 = 0.5 * u_i0.dot(&(&model.m_ii * &u_i0));
    let e_err_pct = 100.0 * ((ke + pe) - e0).abs() / e0;

    let steps_per_sec = (n_steps as f64) / elapsed.as_secs_f64();

    println!("nossdync 1D Bouncing Bar Benchmark (N={n_elem}, steps={n_steps}, dt={dt})");
    println!("  Elapsed:            {:.3} ms ({:.0} steps/s)", elapsed.as_secs_f64() * 1e3, steps_per_sec);
    println!("  Contact iterations: {} total (max {} / step)", res.total_contact_iters, res.max_contact_iters);
    println!("  Contact window:     [{t_onset:.4}, {t_sep:.4}] (exact: [0.2000, 2.2000])");
    println!("  Mean impact force:  {mean_force:.5} (exact: 1.00000)");
    println!("  Energy drift:       {e_err_pct:.4}%");
}
