use std::fs;
use std::path::PathBuf;

use nalgebra::DVector;
use nossdync_core::{
    integrate_leapfrog, parse_dof_str, parse_inp_file, parse_matrix_str,
    parse_multisolver_json_str, write_simulation_frd, CalculixFeModel, CmsConfig, ContactElement,
    ContactNodeSpec, DampingModel, ElementType, FrdExportConfig, LeapfrogConfig,
    ShiftInvertLanczosSolver, SparseLdltBackend, StaticNormalGap, ZeroForcing,
};

fn temp_test_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("nossdync_test_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn parse_inp_msh_nam_with_include() {
    let dir = temp_test_dir("inp_include");

    let msh_content = "\
** Mesh file
*NODE, NSET=ALLNODES
1, 0.0, 0.0, 0.0
2, 1.0, 0.0, 0.0
3, 1.0, 1.0, 0.0
4, 0.0, 1.0, 0.0
5, 0.0, 0.0, 1.0
6, 1.0, 0.0, 1.0
7, 1.0, 1.0, 1.0
8, 0.0, 1.0, 1.0
*ELEMENT, TYPE=C3D8, ELSET=EALL
1, 1, 2, 3, 4, 5, 6, 7, 8
*ELEMENT, TYPE=C3D20, ELSET=EQUAD
2, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
13, 14, 15, 16, 17, 18, 19, 20
";
    fs::write(dir.join("mesh.msh"), msh_content).unwrap();

    let nam_content = "\
*NSET, NSET=CONTACT_FACE, GENERATE
1, 4, 1
*ELSET, ELSET=E_SUB
1, 2
";
    fs::write(dir.join("sets.nam"), nam_content).unwrap();

    let inp_content = "\
*INCLUDE, INPUT=mesh.msh
*INCLUDE, INPUT=sets.nam
*BOUNDARY
CONTACT_FACE, 2, 3, 0.0
*TRANSFORM, NSET=CONTACT_FACE, TYPE=R
1.0, 0.0, 0.0, 0.0, 1.0, 0.0
*MATERIAL, NAME=STEEL
*ELASTIC
210000.0, 0.3
*DENSITY
7.85D-9
";
    let inp_path = dir.join("job.inp");
    fs::write(&inp_path, inp_content).unwrap();

    let mesh = parse_inp_file(&inp_path).unwrap();
    assert_eq!(mesh.nodes.len(), 8);
    assert_eq!(mesh.elements.len(), 2);
    assert_eq!(mesh.elements[&1].elem_type, ElementType::C3D8);
    assert_eq!(mesh.elements[&2].elem_type, ElementType::C3D20);
    assert_eq!(mesh.elements[&2].nodes.len(), 20);
    assert_eq!(mesh.nsets["CONTACT_FACE"], vec![1, 2, 3, 4]);
    assert_eq!(mesh.elsets["E_SUB"], vec![1, 2]);
    assert_eq!(mesh.boundaries.len(), 1);
    assert_eq!(mesh.transforms.len(), 1);
    assert!((mesh.materials["STEEL"].elastic_modulus.unwrap() - 210000.0).abs() < 1e-12);
    assert!((mesh.materials["STEEL"].density.unwrap() - 7.85e-9).abs() < 1e-18);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn parse_dof_sti_mas_formats() {
    let dof_str = "1.1 1.2 1.3\n2.1 2.2 2.3\n";
    let dof_map = parse_dof_str(dof_str).unwrap();
    assert_eq!(dof_map.len(), 6);
    assert_eq!(dof_map.node_translation_dofs(2), Some([3, 4, 5]));

    // Lower-triangle-only .sti with Fortran D exponents
    let sti_str = "\
1.1, 1.1, 2.0D+02
2.1, 1.1, -1.0D+02
2.1, 2.1, 2.0D+02
1.2, 1.2, 1.5D+02
2.2, 2.2, 1.5D+02
1.3, 1.3, 1.5D+02
2.3, 2.3, 1.5D+02
";
    let k = parse_matrix_str(sti_str, Some(&dof_map)).unwrap();
    assert_eq!(k.nrows, 6);
    assert!((k.get(0, 3) - (-100.0)).abs() < 1e-12);
    assert!((k.get(3, 0) - (-100.0)).abs() < 1e-12);
    assert!(k.is_symmetric(1e-12));

    // 1-based integer COO format
    let mas_str = "\
1 1 0.5
2 2 0.5
3 3 0.5
4 4 0.5
5 5 0.5
6 6 0.5
";
    let m = parse_matrix_str(mas_str, Some(&dof_map)).unwrap();
    assert!((m.get(4, 4) - 0.5).abs() < 1e-12);
}

#[test]
fn parse_multisolver_json_all_formats() {
    let json_coo = r#"{
        "dofs": ["1.1", "1.2", "1.3", "2.1", "2.2", "2.3"],
        "stiffness": {
            "format": "coo",
            "nrows": 6,
            "ncols": 6,
            "symmetric": true,
            "rows": [0, 3, 3, 1, 2, 4, 5],
            "cols": [0, 0, 3, 1, 2, 4, 5],
            "values": [10.0, -5.0, 10.0, 4.0, 4.0, 4.0, 4.0]
        },
        "mass": {
            "format": "csr",
            "nrows": 6,
            "ncols": 6,
            "indptr": [0, 1, 2, 3, 4, 5, 6],
            "indices": [0, 1, 2, 3, 4, 5],
            "data": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        }
    }"#;

    let json_csc_dense = r#"{
        "dofs": [[1, 1], [1, 2], [1, 3], [2, 1], [2, 2], [2, 3]],
        "stiffness": {
            "format": "csc",
            "nrows": 6,
            "ncols": 6,
            "indptr": [0, 2, 3, 4, 6, 7, 8],
            "indices": [0, 3, 1, 2, 0, 3, 4, 5],
            "data": [10.0, -5.0, 4.0, 4.0, -5.0, 10.0, 4.0, 4.0]
        },
        "mass": [
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1]
        ]
    }"#;

    let m1 = parse_multisolver_json_str(json_coo).unwrap();
    let m2 = parse_multisolver_json_str(json_csc_dense).unwrap();
    assert!((m1.k.to_dense() - m2.k.to_dense()).norm() < 1e-12);
    assert!((m1.m.to_dense() - m2.m.to_dense()).norm() < 1e-12);
}

#[test]
fn end_to_end_calculix_cms_leapfrog_frd() {
    let dir = temp_test_dir("e2e_frd");

    // 3-element (16-node) 3D C3D8 hexahedral bar along +X.
    // Nodes 1..4 at x=0, 5..8 at x=1, 9..12 at x=2, 13..16 at x=3.
    let mut inp = String::from("*NODE\n");
    let coords = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
    let mut nid = 1u64;
    for ix in 0..=3 {
        let x = ix as f64;
        for &(y, z) in &coords {
            inp.push_str(&format!("{nid}, {x:.1}, {y:.1}, {z:.1}\n"));
            nid += 1;
        }
    }
    inp.push_str("*ELEMENT, TYPE=C3D8, ELSET=BAR\n");
    for e in 0..3u64 {
        let b0 = e * 4 + 1;
        let b1 = (e + 1) * 4 + 1;
        inp.push_str(&format!(
            "{}, {}, {}, {}, {}, {}, {}, {}, {}\n",
            e + 1,
            b0,
            b0 + 1,
            b0 + 2,
            b0 + 3,
            b1,
            b1 + 1,
            b1 + 2,
            b1 + 3
        ));
    }
    // Constrain y, z at node 1 so it slides cleanly along x, and couple all 16 nodes via 3D springs.
    inp.push_str("*BOUNDARY\n1, 2, 3, 0.0\n");

    let inp_path = dir.join("bar.inp");
    fs::write(&inp_path, inp).unwrap();

    // Build .dof, .sti, .mas for 16 nodes (48 DOFs).
    let mut dof_str = String::new();
    for n in 1..=16 {
        dof_str.push_str(&format!("{n}.1 {n}.2 {n}.3\n"));
    }
    let dof_path = dir.join("bar.dof");
    fs::write(&dof_path, dof_str).unwrap();

    let mut sti_str = String::new();
    let mut mas_str = String::new();
    // Assemble simple 3D spring network between adjacent slices + shear stiffness within slices
    let mut k_mat = nalgebra::DMatrix::<f64>::zeros(48, 48);
    let mut add_spring = |n1: usize, n2: usize, k_val: f64| {
        for d in 0..3 {
            let i = (n1 - 1) * 3 + d;
            let j = (n2 - 1) * 3 + d;
            k_mat[(i, i)] += k_val;
            k_mat[(j, j)] += k_val;
            k_mat[(i, j)] -= k_val;
            k_mat[(j, i)] -= k_val;
        }
    };
    for s in 0..4 {
        let base = s * 4 + 1;
        for c in 0..4 {
            let n1 = base + c;
            let n2 = base + (c + 1) % 4;
            add_spring(n1, n2, 50.0);
        }
        if s + 1 < 4 {
            let next_base = (s + 1) * 4 + 1;
            for c in 0..4 {
                add_spring(base + c, next_base + c, 100.0);
            }
        }
    }
    // Weakly ground y,z on node 16 to prevent rigid-body rotation/transverse drift
    k_mat[(15 * 3 + 1, 15 * 3 + 1)] += 10.0;
    k_mat[(15 * 3 + 2, 15 * 3 + 2)] += 10.0;

    for r in 0..48 {
        let nr = r / 3 + 1;
        let dr = r % 3 + 1;
        mas_str.push_str(&format!("{nr}.{dr}, {nr}.{dr}, 0.25\n"));
        for c in 0..=r {
            let v = k_mat[(r, c)];
            if v.abs() > 1e-12 {
                let nc = c / 3 + 1;
                let dc = c % 3 + 1;
                sti_str.push_str(&format!("{nr}.{dr}, {nc}.{dc}, {v:.6E}\n"));
            }
        }
    }
    let sti_path = dir.join("bar.sti");
    let mas_path = dir.join("bar.mas");
    fs::write(&sti_path, sti_str).unwrap();
    fs::write(&mas_path, mas_str).unwrap();

    let fe = CalculixFeModel::from_files(&inp_path, &dof_path, &sti_path, &mas_path).unwrap();
    assert_eq!(fe.dof_map.len(), 48);

    // Contact at node 2 (unconstrained, x=0) with normal [1, 0, 0]
    let fe_active = fe.eliminate_dirichlet_dofs().unwrap();
    assert_eq!(fe_active.dof_map.len(), 46);

    let backend = SparseLdltBackend;
    let eig = ShiftInvertLanczosSolver::new(&backend);
    let contacts = vec![ContactNodeSpec::new(
        2,
        [1.0, 0.0, 0.0],
        ContactElement::new(0.2),
    )];
    let rom = fe_active
        .build_cms_rom(
            &contacts,
            &CmsConfig {
                n_modes: 12,
                shift: 0.0,
                rbm_tol: 1e-6,
                damping: DampingModel::Modal { zeta: 0.01 },
            },
            &backend,
            &eig,
        )
        .unwrap();

    let mut u_full = DVector::zeros(fe_active.dof_map.len());
    for (idx, dof_id) in fe_active.dof_map.dofs.iter().enumerate() {
        if dof_id.dof == 1 {
            u_full[idx] = -1.0;
        }
    }
    let q_full = DVector::zeros(fe_active.dof_map.len());
    let (q_i0, u_i0) = rom
        .project_initial_state(&q_full, &u_full, &fe_active.m)
        .unwrap();

    let res = integrate_leapfrog(
        &rom.model,
        &q_i0,
        &u_i0,
        &ZeroForcing,
        &StaticNormalGap::new(vec![0.05]),
        &LeapfrogConfig::new(0.001, 200).with_sample_stride(50),
    )
    .unwrap();

    let max_lam = res
        .lambda
        .iter()
        .map(|l| l[0])
        .fold(0.0_f64, f64::max);
    assert!(max_lam > 1.0, "expected impact contact force > 1.0, got {max_lam}");

    let mut frd_buf = Vec::new();
    write_simulation_frd(
        &mut frd_buf,
        &fe_active.mesh,
        &fe_active.dof_map,
        &rom,
        &res,
        &FrdExportConfig {
            job_name: "bouncing_c3d8".to_string(),
            include_forces: true,
            include_velocities: true,
        },
    )
    .unwrap();
    let frd_str = String::from_utf8(frd_buf).unwrap();

    assert!(frd_str.contains("    1Cbouncing_c3d8"));
    assert!(frd_str.contains("    2C"));
    assert!(frd_str.contains("    3C"));
    assert!(frd_str.contains("    1    0    1")); // C3D8 FRD element type 1
    assert!(frd_str.contains("  100CL"));
    assert!(frd_str.contains(" -4  DISP"));
    assert!(frd_str.contains(" -4  FORC"));
    assert!(frd_str.contains(" -4  VELO"));
    assert!(frd_str.contains(" -5  ALL         4    2    0    0    1ALL"));
    assert!(frd_str.ends_with("    9999\n"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn run_declarative_case_json() {
    let dir = temp_test_dir("case_json");
    let inp = "\
*NODE
1, 0.0, 0.0, 0.0
2, 1.0, 0.0, 0.0
*ELEMENT, TYPE=B31
1, 1, 2
*NSET, NSET=NCONT
1
*NSET, NSET=NLOAD
2
*BOUNDARY
1, 2, 3, 0.0
2, 2, 3, 0.0
";
    fs::write(dir.join("m.inp"), inp).unwrap();
    fs::write(dir.join("m.dof"), "1.1 2.1\n").unwrap();
    fs::write(dir.join("m.sti"), "1 1 100.0\n1 2 -100.0\n2 2 100.0\n").unwrap();
    fs::write(dir.join("m.mas"), "1 1 0.5\n2 2 0.5\n").unwrap();

    // Actually node 1 needs all 3 DOFs for 3D contact; let's use a 2-node 3D model without constraining 1.2, 1.3.
    let inp3d = "\
*NODE
1, 0.0, 0.0, 0.0
2, 1.0, 0.0, 0.0
*ELEMENT, TYPE=B31
1, 1, 2
*NSET, NSET=NCONT
1
*NSET, NSET=NLOAD
2
*BOUNDARY
2, 2, 3, 0.0
";
    fs::write(dir.join("m.inp"), inp3d).unwrap();
    fs::write(dir.join("m.dof"), "1.1 1.2 1.3 2.1\n").unwrap();
    fs::write(
        dir.join("m.sti"),
        "1 1 100.0\n1 4 -100.0\n4 4 100.0\n2 2 50.0\n3 3 50.0\n",
    )
    .unwrap();
    fs::write(dir.join("m.mas"), "1 1 0.5\n2 2 0.5\n3 3 0.5\n4 4 0.5\n").unwrap();

    let case_json = r#"{
        "job_name": "test_case",
        "input": { "inp": "m.inp", "dof": "m.dof", "sti": "m.sti", "mas": "m.mas" },
        "cms": { "n_modes": 1 },
        "contacts": [{ "nset": "NCONT", "normal": [1.0, 0.0, 0.0], "friction_coeff": 0.2, "initial_gap": 0.001 }],
        "forcing": [{ "type": "constant", "nset": "NLOAD", "dof": 1, "amplitude": -10.0 }],
        "integration": { "t_end": 0.2, "dt": "auto", "cfl_factor": 0.4, "n_frames": 20 },
        "output": { "frd": "out.frd", "csv_summary": "out.csv" }
    }"#;
    let case_path = dir.join("case.json");
    fs::write(&case_path, case_json).unwrap();

    let report = nossdync_core::run_case_file(&case_path).unwrap();
    assert_eq!(report.job_name, "test_case");
    assert!(report.peak_normal_force > 1.0);
    assert!(dir.join("out.frd").exists());
    assert!(dir.join("out.csv").exists());

    // Also verify TOML with comments produces identical results.
    let case_toml = r#"
# Declarative TOML test case
job_name = "test_case_toml"

[input]
inp = "m.inp"
dof = "m.dof"
sti = "m.sti"
mas = "m.mas"

[cms]
n_modes = 1

[[contacts]]
nset = "NCONT"
normal = [1.0, 0.0, 0.0]
friction_coeff = 0.2
initial_gap = 0.001

[[forcing]]
type = "constant"
nset = "NLOAD"
dof = 1
amplitude = -10.0

[integration]
t_end = 0.2
dt = "auto"
cfl_factor = 0.4
n_frames = 20

[output]
frd = "out_toml.frd"
csv_summary = "out_toml.csv"
"#;
    let toml_path = dir.join("case.toml");
    fs::write(&toml_path, case_toml).unwrap();
    let report_toml = nossdync_core::run_case_file(&toml_path).unwrap();
    assert_eq!(report_toml.job_name, "test_case_toml");
    assert!((report_toml.peak_normal_force - report.peak_normal_force).abs() < 1e-12);
    assert!(dir.join("out_toml.frd").exists());
    assert!(dir.join("out_toml.csv").exists());

    // Verify .npz, auto_f1, psor, monitor_nsets, [[plots]], and standalone plot_case_file.
    let case_npz_toml = r#"
job_name = "test_npz_plots"

[input]
inp = "m.inp"
dof = "m.dof"
sti = "m.sti"
mas = "m.mas"

[cms]
n_modes = 1

[[contacts]]
nset = "NCONT"
normal = [1.0, 0.0, 0.0]
friction_coeff = 0.2
initial_gap = 0.001

[[forcing]]
type = "harmonic"
nset = "NLOAD"
dof = 1
amplitude = 10.0
frequency_hz = 5.0

[integration]
t_end = 0.1
dt = "auto"
cfl_factor = 0.4
n_frames = 40

[integration.contact_solver]
method = "psor"

[output]
npz = "signals.npz"
monitor_nsets = ["NCONT", "NLOAD"]

[[plots]]
kind = "time_series"
quantity = "disp"
monitor = "NCONT"
component = "x"
mode = "each"
output = "p_disp.png"

[[plots]]
kind = "phase_portrait"
monitor = "NCONT"
node = 1
component = "x"
output = "p_phase.png"
"#;
    let npz_case_path = dir.join("case_npz.toml");
    fs::write(&npz_case_path, case_npz_toml).unwrap();
    let rep2 = nossdync_core::run_case_file(&npz_case_path).unwrap();
    let npz_path = dir.join("signals.npz");
    assert!(npz_path.exists());
    assert!(dir.join("p_disp.png").exists());
    assert!(dir.join("p_phase.png").exists());
    assert_eq!(rep2.plot_paths.len(), 2);

    // Round-trip SignalArchive::read_npz
    let arch = nossdync_core::SignalArchive::read_npz(&npz_path).unwrap();
    assert_eq!(arch.time.len(), rep2.n_frames);
    assert!(arch.monitors.contains_key("NCONT"));
    assert!(arch.monitors.contains_key("NLOAD"));

    // Standalone post-processing from .npz
    fs::remove_file(dir.join("p_disp.png")).unwrap();
    fs::remove_file(dir.join("p_phase.png")).unwrap();
    let replots = nossdync_core::plot_case_file(&npz_path, &npz_case_path).unwrap();
    assert_eq!(replots.len(), 2);
    assert!(dir.join("p_disp.png").exists());
    assert!(dir.join("p_phase.png").exists());

    let _ = fs::remove_dir_all(&dir);
}
