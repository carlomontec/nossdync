use nalgebra::{DMatrix, DVector};
use nossdync_core::{
    build_massless_boundary_cms, integrate_leapfrog, CmsConfig, ContactElement, ContactNodeSpec,
    CooMatrix, CscMatrix, DampingModel, DenseCholeskyBackend, DenseEigenSolver, DenseLuBackend,
    FaerSparseBackend, GeneralizedEigensolver, LeapfrogConfig, MatrixSymmetry,
    ShiftInvertLanczosSolver, SparseFactorization, SparseLdltBackend, SparseSolverBackend,
    StaticNormalGap, ZeroForcing,
};

fn build_3d_chain_km(n_nodes: usize, k_axial: f64, k_trans: f64, dm: f64) -> (CscMatrix, CscMatrix) {
    let n_dof = 3 * n_nodes;
    let mut k_coo = CooMatrix::new(n_dof, n_dof);
    let mut m_coo = CooMatrix::new(n_dof, n_dof);

    for i in 0..n_nodes {
        let m_i = if i == 0 || i == n_nodes - 1 {
            0.5 * dm
        } else {
            dm
        };
        for d in 0..3 {
            m_coo.push(3 * i + d, 3 * i + d, m_i);
        }
        if i + 1 < n_nodes {
            let ks = [k_axial, k_trans, k_trans];
            for d in 0..3 {
                let a = 3 * i + d;
                let b = 3 * (i + 1) + d;
                k_coo.push(a, a, ks[d]);
                k_coo.push(b, b, ks[d]);
                k_coo.push(a, b, -ks[d]);
                k_coo.push(b, a, -ks[d]);
            }
        }
    }
    // Weakly ground the transverse DOFs at node 0 so K_ii is SPD when node 0 is boundary,
    // and add a small spring at the far end? No, for free-free or fixed-interface tests,
    // when node 0 is boundary, K_ii is already SPD!
    (k_coo.to_csc().unwrap(), m_coo.to_csc().unwrap())
}

#[test]
fn sparse_ldlt_matches_dense_on_spd_and_indefinite() {
    // 30-DOF 3D chain fixed at node 0 (DOFs 0..3 grounded via removing or adding ground spring).
    let (mut k, m) = build_3d_chain_km(12, 120.0, 45.0, 0.25);
    // Ground node 11 slightly so full K is SPD.
    let mut k_coo = CooMatrix::new(k.nrows, k.ncols);
    for c in 0..k.ncols {
        for p in k.col_ptr[c]..k.col_ptr[c + 1] {
            k_coo.push(k.row_idx[p], c, k.values[p]);
        }
    }
    for d in 0..3 {
        k_coo.push(3 * 11 + d, 3 * 11 + d, 100.0);
    }
    k = k_coo.to_csc().unwrap();

    let sparse_backend = SparseLdltBackend;
    let chol_backend = DenseCholeskyBackend;
    let lu_backend = DenseLuBackend;

    // 1. SPD solve (single and multi-RHS)
    let f_sparse = sparse_backend
        .factorize(&k, MatrixSymmetry::SymmetricPositiveDefinite)
        .unwrap();
    let f_chol = chol_backend
        .factorize(&k, MatrixSymmetry::SymmetricPositiveDefinite)
        .unwrap();

    let rhs = DVector::from_fn(k.nrows, |i, _| ((i * 7 + 3) % 19) as f64 - 9.0);
    let x_sparse = f_sparse.solve_vec(&rhs).unwrap();
    let x_chol = f_chol.solve_vec(&rhs).unwrap();
    assert!((&x_sparse - &x_chol).norm() < 1e-10);

    let rhs_mat = DMatrix::from_fn(k.nrows, 4, |i, j| ((i + 3 * j) as f64).sin());
    let xm_sparse = f_sparse.solve_mat(&rhs_mat).unwrap();
    let xm_chol = f_chol.solve_mat(&rhs_mat).unwrap();
    assert!((&xm_sparse - &xm_chol).norm() < 1e-10);

    // 2. Indefinite shift-invert matrix K - sigma * M (sigma between 2nd and 3rd eigenvalue)
    let eig = DenseEigenSolver.solve_smallest(&k, &m, 4, 0.0).unwrap();
    let sigma = 0.5 * (eig.eigenvalues[1] + eig.eigenvalues[2]);
    let a_shift = k.add_scaled(1.0, &m, -sigma).unwrap();

    let f_indef = sparse_backend
        .factorize(&a_shift, MatrixSymmetry::SymmetricIndefinite)
        .unwrap();
    let f_lu = lu_backend
        .factorize(&a_shift, MatrixSymmetry::SymmetricIndefinite)
        .unwrap();

    let x_indef = f_indef.solve_vec(&rhs).unwrap();
    let x_lu = f_lu.solve_vec(&rhs).unwrap();
    assert!(
        (&x_indef - &x_lu).norm() / x_lu.norm() < 1e-10,
        "indefinite sparse LDLT mismatch"
    );
}

#[test]
fn shift_invert_lanczos_matches_dense_eigen() {
    // 25 nodes => 75 DOFs (> 64, so ShiftInvertLanczosSolver runs the iterative Lanczos path).
    let (mut k, m) = build_3d_chain_km(25, 100.0, 40.0, 0.2);
    // Ground last node so K is SPD.
    let mut g_coo = CooMatrix::new(k.nrows, k.ncols);
    for d in 0..3 {
        g_coo.push(3 * 24 + d, 3 * 24 + d, 100.0);
    }
    k = k.add_scaled(1.0, &g_coo.to_csc().unwrap(), 1.0).unwrap();

    let dense_sol = DenseEigenSolver.solve_smallest(&k, &m, 6, 0.0).unwrap();
    let backend = SparseLdltBackend;
    let lanczos = ShiftInvertLanczosSolver::new(&backend);
    let lanczos_sol = lanczos.solve_smallest(&k, &m, 6, 0.0).unwrap();

    for i in 0..6 {
        let rel = (lanczos_sol.eigenvalues[i] - dense_sol.eigenvalues[i]).abs()
            / dense_sol.eigenvalues[i].abs().max(1.0);
        assert!(
            rel < 1e-9,
            "mode {i}: lanczos {} vs dense {} (rel {rel})",
            lanczos_sol.eigenvalues[i],
            dense_sol.eigenvalues[i]
        );
    }

    let ortho = lanczos_sol.eigenvectors.transpose() * m.mul_mat(&lanczos_sol.eigenvectors);
    let eye = DMatrix::identity(6, 6);
    assert!((ortho - eye).norm() < 1e-8);
}

#[test]
fn cms_rom_exact_static_compliance_and_bouncing_bar() {
    // 41 nodes => 40 elements of length h = 1/40, matching bouncing_bar.rs in 3D!
    let n_elem = 40;
    let n_nodes = n_elem + 1;
    let h = 1.0 / (n_elem as f64);
    let (k_full, m_full) = build_3d_chain_km(n_nodes, 1.0 / h, 1000.0 / h, h);

    // Contact at node 0 with outward normal [-1, 0, 0]? Wait:
    // In bouncing_bar.rs, bar is on x >= 0, falling with u_x = -1.0 toward wall at x = -g0.
    // Positive q_n = gap opening = +q_x => normal = [1, 0, 0].
    let contacts = vec![ContactNodeSpec::new(
        0,
        [1.0, 0.0, 0.0],
        ContactElement::new(0.0),
    )];
    let boundary_dofs = vec![0, 1, 2];

    let backend = SparseLdltBackend;
    let eigensolver = DenseEigenSolver;
    let config = CmsConfig {
        n_modes: 30,
        shift: 0.0,
        rbm_tol: 1e-6,
        damping: DampingModel::None,
    };

    let rom = build_massless_boundary_cms(
        &k_full,
        &m_full,
        &boundary_dofs,
        &contacts,
        &config,
        &backend,
        &eigensolver,
    )
    .unwrap();

    // 1. Verify constrained static compliance G_bb_red == G_bb_full on a grounded bar:
    let mut k_grounded = k_full.clone();
    let mut g_coo = CooMatrix::new(k_full.nrows, k_full.ncols);
    for d in 0..3 {
        g_coo.push(3 * n_elem + d, 3 * n_elem + d, 100.0);
    }
    k_grounded = k_grounded.add_scaled(1.0, &g_coo.to_csc().unwrap(), 1.0).unwrap();
    let rom_g = build_massless_boundary_cms(
        &k_grounded,
        &m_full,
        &boundary_dofs,
        &contacts,
        &CmsConfig {
            n_modes: 15,
            ..Default::default()
        },
        &backend,
        &eigensolver,
    )
    .unwrap();
    let s_red = &rom_g.model.k_bb
        - &rom_g.model.k_bi
            * nalgebra::Cholesky::new(rom_g.model.k_ii.clone())
                .unwrap()
                .solve(&rom_g.model.k_ib);
    let g_red = nalgebra::Cholesky::new(s_red).unwrap().solve(&DMatrix::identity(3, 3));
    let k_g_dense = k_grounded.to_dense();
    let g_full = nalgebra::Cholesky::new(k_g_dense)
        .unwrap()
        .solve(&DMatrix::identity(k_grounded.nrows, k_grounded.nrows));
    let g_bb_full = g_full.view((0, 0), (3, 3)).into_owned();
    assert!(
        (&g_red - &g_bb_full).norm() < 1e-10,
        "MacNeal ROM static compliance mismatch: {}",
        (&g_red - &g_bb_full).norm()
    );

    // 2. Verify free-free MacNeal ROM preserves total axial mass = 1.0!
    let mut u_full = DVector::zeros(3 * n_nodes);
    for i in 0..n_nodes {
        u_full[3 * i] = -1.0; // rigid-body unit velocity in -x
    }
    let q_full = DVector::zeros(3 * n_nodes);
    let (q_i0, u_i0) = rom.project_initial_state(&q_full, &u_full, &m_full).unwrap();
    let ke0 = 0.5 * u_i0.dot(&(&rom.model.m_ii * &u_i0));
    assert!(
        (ke0 - 0.5).abs() < 1e-6,
        "initial kinetic energy {ke0} should equal 0.5 (total mass 1.0)"
    );

    // 3. Run leapfrog on the CMS_ROM and check bouncing-bar impact physics!
    let dt = 0.0003;
    let n_steps = 10_000;
    let res = integrate_leapfrog(
        &rom.model,
        &q_i0,
        &u_i0,
        &ZeroForcing,
        &StaticNormalGap::new(vec![0.2]),
        &LeapfrogConfig::new(dt, n_steps),
    )
    .unwrap();

    let active_times: Vec<f64> = res
        .time
        .iter()
        .zip(res.lambda.iter())
        .filter(|(_, lam)| lam[0] > 0.05)
        .map(|(&t, _)| t)
        .collect();
    let t_onset = *active_times.first().unwrap();
    let t_sep = *active_times.last().unwrap();
    assert!((t_onset - 0.2).abs() < 0.02, "t_onset = {t_onset}");
    assert!((t_sep - 2.2).abs() < 0.05, "t_sep = {t_sep}");

    let plateau: Vec<f64> = res
        .time
        .iter()
        .zip(res.lambda.iter())
        .filter(|(&t, _)| (0.5..=1.9).contains(&t))
        .map(|(_, lam)| lam[0])
        .collect();
    let mean_force = plateau.iter().sum::<f64>() / (plateau.len() as f64);
    assert!(
        (mean_force - 1.0).abs() < 0.02,
        "mean impact force = {mean_force}"
    );

    let s = res.time.len() - 1;
    let qi = &res.q_i[s];
    let ui = &res.u_i[s];
    let qb = &res.q_b[s];
    let ke = 0.5 * ui.dot(&(&rom.model.m_ii * ui));
    let pe = 0.5
        * (qi.dot(&(&rom.model.k_ii * qi))
            + 2.0 * qi.dot(&(&rom.model.k_ib * qb))
            + qb.dot(&(&rom.model.k_bb * qb)));
    let e_err_pct = 100.0 * ((ke + pe) - ke0).abs() / ke0;
    assert!(e_err_pct < 0.5, "energy drift = {e_err_pct}%");
}

#[test]
fn cms_rom_local_contact_frame_rotation() {
    let (k_full, m_full) = build_3d_chain_km(10, 100.0, 100.0, 0.1);
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;

    let contacts_axis = vec![ContactNodeSpec::new(
        0,
        [1.0, 0.0, 0.0],
        ContactElement::new(0.3),
    )];
    let contacts_rot = vec![ContactNodeSpec::new(
        0,
        [inv_sqrt2, inv_sqrt2, 0.0],
        ContactElement::new(0.3),
    )];

    let backend = SparseLdltBackend;
    let eig = DenseEigenSolver;
    let cfg = CmsConfig {
        n_modes: 9,
        ..Default::default()
    };

    let rom_axis = build_massless_boundary_cms(
        &k_full,
        &m_full,
        &[0, 1, 2],
        &contacts_axis,
        &cfg,
        &backend,
        &eig,
    )
    .unwrap();
    let rom_rot = build_massless_boundary_cms(
        &k_full,
        &m_full,
        &[0, 1, 2],
        &contacts_rot,
        &cfg,
        &backend,
        &eig,
    )
    .unwrap();

    // Since k_axial == k_trans == 100.0, the isotropic 3D chain has identical reduced matrices
    // in any rotated contact frame, and expand_contact_forces rotates local [n, t1, t2] back!
    assert!((&rom_axis.model.k_bb - &rom_rot.model.k_bb).norm() < 1e-10);

    let lam_loc = DVector::from_vec(vec![10.0, 0.0, 0.0]);
    let f_glob = rom_rot.expand_contact_forces(&lam_loc).unwrap();
    assert!((f_glob[0] - 10.0 * inv_sqrt2).abs() < 1e-12);
    assert!((f_glob[1] - 10.0 * inv_sqrt2).abs() < 1e-12);
    assert!(f_glob[2].abs() < 1e-12);
}

#[test]
fn faer_backend_matches_dense_and_sparse_ldlt() {
    let (mut k, m) = build_3d_chain_km(15, 120.0, 45.0, 0.25);
    let mut g_coo = CooMatrix::new(k.nrows, k.ncols);
    for d in 0..3 {
        g_coo.push(3 * 14 + d, 3 * 14 + d, 100.0);
    }
    k = k.add_scaled(1.0, &g_coo.to_csc().unwrap(), 1.0).unwrap();

    let faer_backend = FaerSparseBackend;
    let chol_backend = DenseCholeskyBackend;
    let lu_backend = DenseLuBackend;

    // 1. SPD single + multi-RHS solve
    let f_faer = faer_backend
        .factorize(&k, MatrixSymmetry::SymmetricPositiveDefinite)
        .unwrap();
    let f_chol = chol_backend
        .factorize(&k, MatrixSymmetry::SymmetricPositiveDefinite)
        .unwrap();
    let rhs = DVector::from_fn(k.nrows, |i, _| ((i * 11 + 5) % 17) as f64 - 8.0);
    assert!((f_faer.solve_vec(&rhs).unwrap() - f_chol.solve_vec(&rhs).unwrap()).norm() < 1e-10);

    let rhs_mat = DMatrix::from_fn(k.nrows, 5, |i, j| ((i + 2 * j) as f64).cos());
    assert!(
        (f_faer.solve_mat(&rhs_mat).unwrap() - f_chol.solve_mat(&rhs_mat).unwrap()).norm() < 1e-10
    );

    // 2. Indefinite shift-invert solve
    let eig = DenseEigenSolver.solve_smallest(&k, &m, 4, 0.0).unwrap();
    let sigma = 0.5 * (eig.eigenvalues[1] + eig.eigenvalues[2]);
    let a_shift = k.add_scaled(1.0, &m, -sigma).unwrap();
    let f_faer_indef = faer_backend
        .factorize(&a_shift, MatrixSymmetry::SymmetricIndefinite)
        .unwrap();
    let f_lu = lu_backend
        .factorize(&a_shift, MatrixSymmetry::SymmetricIndefinite)
        .unwrap();
    let x_faer = f_faer_indef.solve_vec(&rhs).unwrap();
    let x_lu = f_lu.solve_vec(&rhs).unwrap();
    assert!((&x_faer - &x_lu).norm() / x_lu.norm() < 1e-10);

    // 3. 1-to-1 MacNeal CmsRom parity between FaerSparseBackend and SparseLdltBackend
    let contacts = vec![ContactNodeSpec::new(
        0,
        [1.0, 0.0, 0.0],
        ContactElement::new(0.25),
    )];
    let cfg = CmsConfig {
        n_modes: 10,
        ..Default::default()
    };
    let ldlt_backend = SparseLdltBackend;
    let rom_faer = build_massless_boundary_cms(
        &k,
        &m,
        &[0, 1, 2],
        &contacts,
        &cfg,
        &faer_backend,
        &ShiftInvertLanczosSolver::new(&faer_backend),
    )
    .unwrap();
    let rom_ldlt = build_massless_boundary_cms(
        &k,
        &m,
        &[0, 1, 2],
        &contacts,
        &cfg,
        &ldlt_backend,
        &ShiftInvertLanczosSolver::new(&ldlt_backend),
    )
    .unwrap();

    assert!((&rom_faer.model.k_bb - &rom_ldlt.model.k_bb).norm() < 1e-9);
    assert!((&rom_faer.model.k_ii - &rom_ldlt.model.k_ii).norm() < 1e-9);
}

#[test]
fn macneal_project_forcing_matches_variational_transpose() {
    let (mut k, m) = build_3d_chain_km(10, 100.0, 40.0, 0.2);
    let mut g_coo = CooMatrix::new(k.nrows, k.ncols);
    for d in 0..3 {
        g_coo.push(3 * 9 + d, 3 * 9 + d, 100.0);
    }
    k = k.add_scaled(1.0, &g_coo.to_csc().unwrap(), 1.0).unwrap();

    let faer_backend = FaerSparseBackend;
    let rom = build_massless_boundary_cms(
        &k,
        &m,
        &[0, 1, 2],
        &[ContactNodeSpec::new(0, [1.0, 0.0, 0.0], ContactElement::new(0.2))],
        &CmsConfig {
            n_modes: 6,
            ..Default::default()
        },
        &faer_backend,
        &DenseEigenSolver,
    )
    .unwrap();

    // Interior load at node 5 (not on boundary): static solution q_full = K^{-1} f_full
    // must match MacNeal reduced static solution!
    let mut f_full = DVector::zeros(k.nrows);
    f_full[3 * 5] = 12.0;
    f_full[3 * 5 + 1] = -3.0;
    let (f_i, f_b) = rom.project_forcing(&f_full).unwrap();
    assert!(f_b.norm() > 1e-6, "interior load must project onto boundary via Psi_res");

    // Solve reduced static system [K_ii, K_ib; K_bi, K_bb] [q_i; q_b] = [f_i; f_b]
    let ni = rom.model.n_internal();
    let nb = rom.model.n_boundary();
    let mut k_red = DMatrix::zeros(ni + nb, ni + nb);
    k_red.view_mut((0, 0), (ni, ni)).copy_from(&rom.model.k_ii);
    k_red.view_mut((0, ni), (ni, nb)).copy_from(&rom.model.k_ib);
    k_red.view_mut((ni, 0), (nb, ni)).copy_from(&rom.model.k_bi);
    k_red.view_mut((ni, ni), (nb, nb)).copy_from(&rom.model.k_bb);

    let mut f_red = DVector::zeros(ni + nb);
    f_red.rows_mut(0, ni).copy_from(&f_i);
    f_red.rows_mut(ni, nb).copy_from(&f_b);
    let q_red = nalgebra::Cholesky::new(k_red).unwrap().solve(&f_red);
    let q_expanded = rom
        .expand_state(
            &q_red.rows(0, ni).into_owned(),
            &q_red.rows(ni, nb).into_owned(),
        )
        .unwrap();

    let f_full_chol = DenseCholeskyBackend
        .factorize(&k, MatrixSymmetry::SymmetricPositiveDefinite)
        .unwrap();
    let q_exact = f_full_chol.solve_vec(&f_full).unwrap();
    // By Betti reciprocity, MacNeal Galerkin forcing R^T f_full reproduces the EXACT
    // static boundary displacement q_b even under truncated-mode interior loads:
    assert!(
        (&q_expanded.rows(0, 3) - &q_exact.rows(0, 3)).norm() < 1e-10,
        "MacNeal boundary static deflection mismatch under interior load: {}",
        (&q_expanded.rows(0, 3) - &q_exact.rows(0, 3)).norm()
    );
}
