use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use crate::case::{CaseInput, CaseRunReport, CaseSpec, ForcingWaveform, FrequencySpec, TimeStepSpec};
use crate::cms::DampingModel;
use crate::contact::ContactSolverMethod;
use crate::error::NossdyncError;

/// Specification for automated CalculiX GraphiX (`.fbd`) model & result screenshots.
#[derive(Debug, Clone)]
pub enum CgxFbdSpec {
    /// Generate standard `.fbd` scripts highlighting mesh, contact/forcing sets, and `.frd` displacement.
    Auto,
    /// Execute a user-supplied `.fbd` script in the case directory and collect its `hcpy_*.png` outputs.
    Script(PathBuf),
}

fn rel_to(base_dir: &Path, target: &Path) -> String {
    if let Ok(rel) = target.strip_prefix(base_dir) {
        rel.to_string_lossy().replace('\\', "/")
    } else {
        target
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| target.to_string_lossy().into_owned())
    }
}

fn human_size(path: &Path) -> String {
    let Ok(meta) = fs::metadata(path) else {
        return "-".to_string();
    };
    let b = meta.len() as f64;
    if b >= 1_048_576.0 {
        format!("{:.1} MB", b / 1_048_576.0)
    } else if b >= 1024.0 {
        format!("{:.1} KB", b / 1024.0)
    } else {
        format!("{} B", meta.len())
    }
}

fn clear_stale_hcpy(case_dir: &Path) {
    if let Ok(entries) = fs::read_dir(case_dir) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let s = name.to_string_lossy();
            if s.starts_with("hcpy_") && s.ends_with(".png") {
                let _ = fs::remove_file(entry.path());
            }
        }
    }
}

fn run_cgx_with_timeout(bin: &str, script_path: &Path, case_dir: &Path, timeout_secs: u64) -> bool {
    let script_arg = if let Ok(rel) = script_path.strip_prefix(case_dir) {
        rel.to_path_buf()
    } else {
        fs::canonicalize(script_path).unwrap_or_else(|_| script_path.to_path_buf())
    };
    let Ok(mut child) = Command::new(bin)
        .arg("-b")
        .arg(&script_arg)
        .current_dir(case_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    else {
        return false;
    };

    let deadline = Instant::now() + Duration::from_secs(timeout_secs);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return status.success(),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return false;
                }
                thread::sleep(Duration::from_millis(100));
            }
            Err(_) => return false,
        }
    }
}

fn run_cgx_session(
    candidates: &[&str],
    script_path: &Path,
    case_dir: &Path,
    out_dir: &Path,
    expected: &[(&str, &str)],
) -> Vec<(String, PathBuf)> {
    clear_stale_hcpy(case_dir);
    let mut ran_ok = false;
    for &bin in candidates {
        if run_cgx_with_timeout(bin, script_path, case_dir, 15)
            && case_dir.join("hcpy_1.png").exists()
        {
            ran_ok = true;
            break;
        }
    }
    if !ran_ok {
        clear_stale_hcpy(case_dir);
        return Vec::new();
    }

    let mut collected = Vec::new();
    for idx in 1..=16 {
        let src = case_dir.join(format!("hcpy_{idx}.png"));
        if !src.exists() {
            break;
        }
        let (caption, fname) = if let Some(&(cap, name)) = expected.get(idx - 1) {
            (cap.to_string(), name.to_string())
        } else {
            (
                format!("CalculiX GraphiX Snapshot {idx}"),
                format!("cgx_snapshot_{idx}.png"),
            )
        };
        let dst = out_dir.join(fname);
        if fs::rename(&src, &dst).is_ok()
            || (fs::copy(&src, &dst).is_ok() && fs::remove_file(&src).is_ok())
        {
            collected.push((caption, dst));
        }
    }
    clear_stale_hcpy(case_dir);
    collected
}

/// Runs CalculiX GraphiX (`cgx_glfw` or `cgx`) in batch mode (`-b`) to capture 3D model and `.frd`
/// screenshots for the Markdown report. Returns `(caption, image_path)` pairs; gracefully returns
/// an empty vector if CGX is unavailable or cannot open a display context.
#[allow(clippy::too_many_arguments)]
pub fn run_cgx_fbd_screenshots(
    case_dir: &Path,
    inp_path: Option<&Path>,
    frd_path: Option<&Path>,
    frd_disp_ds: usize,
    contact_nsets: &[String],
    forcing_nsets: &[String],
    fbd_spec: &CgxFbdSpec,
    cgx_bin: Option<&str>,
    out_dir: &Path,
) -> Vec<(String, PathBuf)> {
    if fs::create_dir_all(out_dir).is_err() {
        return Vec::new();
    }

    let candidates: Vec<&str> = match cgx_bin {
        Some(bin) => vec![bin],
        None => vec!["cgx_glfw", "cgx"],
    };

    match fbd_spec {
        CgxFbdSpec::Script(p) => run_cgx_session(&candidates, p, case_dir, out_dir, &[]),
        CgxFbdSpec::Auto => {
            let mut all_images = Vec::new();

            // Session 1: Mesh geometry + highlighted contact and forcing node sets
            if let Some(inp) = inp_path {
                let inp_rel = rel_to(case_dir, inp);
                let mut fbd = String::new();
                fbd.push_str(&format!("read {inp_rel}\n"));
                fbd.push_str("rot u 30\nrot r 45\nview elem\nplot e all\n");
                for nset in contact_nsets {
                    fbd.push_str(&format!("plus n {nset} r\n"));
                }
                for nset in forcing_nsets {
                    fbd.push_str(&format!("plus n {nset} g\n"));
                }
                fbd.push_str("hcpy png\n");

                fbd.push_str("rot -x\nview elem\nplot e all\n");
                for nset in contact_nsets {
                    fbd.push_str(&format!("plus n {nset} r\n"));
                }
                for nset in forcing_nsets {
                    fbd.push_str(&format!("plus n {nset} g\n"));
                }
                fbd.push_str("hcpy png\nquit\n");

                let tmp_mesh = case_dir.join("_nossdync_mesh.fbd");
                if fs::write(&tmp_mesh, fbd).is_ok() {
                    let expected = [
                        ("Model Isometric Mesh (Contact = Red, Load = Green)", "cgx_model_iso.png"),
                        ("Model Side View (Contact Interface & Tip Probe)", "cgx_model_side.png"),
                    ];
                    all_images.extend(run_cgx_session(
                        &candidates,
                        &tmp_mesh,
                        case_dir,
                        out_dir,
                        &expected,
                    ));
                    let _ = fs::remove_file(tmp_mesh);
                }
            }

            // Session 2: Deformed .frd displacement contour in a clean CGX session
            if let Some(frd) = frd_path.filter(|p| p.exists()) {
                let frd_rel = rel_to(case_dir, frd);
                let ds = frd_disp_ds.max(1);
                let fbd = format!(
                    "read {frd_rel}\nrot u 30\nrot r 45\nds {ds} e 4\nscal d 1.0\nview elem\nplot fv all\nhcpy png\nquit\n"
                );
                let tmp_frd = case_dir.join("_nossdync_frd.fbd");
                if fs::write(&tmp_frd, fbd).is_ok() {
                    let expected = [(
                        "3D Deformed Displacement Contour (.frd)",
                        "cgx_deformed_iso.png",
                    )];
                    all_images.extend(run_cgx_session(
                        &candidates,
                        &tmp_frd,
                        case_dir,
                        out_dir,
                        &expected,
                    ));
                    let _ = fs::remove_file(tmp_frd);
                }
            }

            all_images
        }
    }
}

/// Writes a self-contained Markdown engineering report summarizing setup, timings, contact metrics,
/// optional CalculiX GraphiX screenshots, and rendered signal/phase plots.
pub fn write_markdown_report(
    report_path: &Path,
    spec: &CaseSpec,
    report: &CaseRunReport,
    cgx_images: &[(String, PathBuf)],
) -> Result<(), NossdyncError> {
    if let Some(parent) = report_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let base_dir = report_path.parent().unwrap_or_else(|| Path::new("."));

    let mut md = String::new();
    md.push_str(&format!("# `nossdync` Engineering Report — `{}`\n\n", report.job_name));
    md.push_str("Generated automatically by `nossdync` using MacNeal's massless-boundary Component Mode Synthesis (`CMS_ROM`) and non-smooth leapfrog time integration.\n\n");

    md.push_str("## 1. Model & Simulation Setup\n\n");
    md.push_str("| Parameter | Value |\n| :--- | :--- |\n");
    md.push_str(&format!(
        "| **FE Mesh** | {} nodes, {} active DOFs |\n",
        report.n_nodes, report.n_active_dofs
    ));
    md.push_str(&format!(
        "| **MacNeal ROM** | {} internal modes + {} boundary DOFs |\n",
        report.n_internal_red, report.n_boundary
    ));
    md.push_str(&format!(
        "| **1st Free Bending Freq ($f_1$)** | {:.2} Hz |\n",
        report.f1_free_hz
    ));
    md.push_str(&format!(
        "| **Reduced Max Modal Freq ($f_{{\\max}}$)** | {:.1} Hz |\n",
        report.f_max_red_hz
    ));
    let damping_desc = match &spec.cms.config.damping {
        DampingModel::None => "None".to_string(),
        DampingModel::Modal { zeta } => format!("Modal ($\\zeta = {zeta:.4}$)"),
        DampingModel::Rayleigh { alpha, beta } => {
            format!("Rayleigh ($\\alpha = {alpha:.3e}, \\beta = {beta:.3e}$)")
        }
        DampingModel::Explicit(_) => "Explicit matrix".to_string(),
    };
    md.push_str(&format!("| **Damping Model** | {damping_desc} |\n"));

    let dt_desc = match spec.integration.dt {
        TimeStepSpec::Fixed(v) => format!("Fixed ({v:.3e} s)"),
        TimeStepSpec::Auto { cfl_factor, .. } => {
            format!("{:.3e} s (`auto`, CFL = {cfl_factor})", report.dt)
        }
    };
    md.push_str(&format!(
        "| **Time Step & Steps** | {dt_desc}, {} steps |\n",
        report.n_steps
    ));
    let method_name = match spec.integration.contact_solver.method {
        ContactSolverMethod::ProjectedJacobi => "PJOR (Projected Jacobi Over-Relaxation)",
        ContactSolverMethod::ProjectedGaussSeidel => "PSOR (Projected Gauss-Seidel)",
    };
    md.push_str(&format!(
        "| **Contact Solver** | {method_name}, relaxation = {}, tol = {:.1e} |\n\n",
        spec.integration.contact_solver.relaxation, spec.integration.contact_solver.abs_tol
    ));

    if !spec.contacts.is_empty() {
        md.push_str("### Contact Interfaces\n\n");
        md.push_str("| Group / Set | Normal | Friction ($\\mu$) | Initial Gap $g_0$ (mm) | Preload (N) |\n");
        md.push_str("| :--- | :--- | :--- | :--- | :--- |\n");
        for (i, c) in spec.contacts.iter().enumerate() {
            let label = c
                .nset
                .clone()
                .unwrap_or_else(|| format!("Group {} ({} nodes)", i + 1, c.nodes.len()));
            md.push_str(&format!(
                "| `{label}` | `[{:.2}, {:.2}, {:.2}]` | {:.3} | {:.4} | {:.2} |\n",
                c.normal[0],
                c.normal[1],
                c.normal[2],
                c.friction_coeff,
                c.initial_gap * 1e3,
                c.preload_normal
            ));
        }
        md.push('\n');
    }

    if !spec.forcing.is_empty() {
        md.push_str("### External Excitation\n\n");
        md.push_str("| Target | DOF | Amplitude (N) | Waveform |\n| :--- | :--- | :--- | :--- |\n");
        for f in &spec.forcing {
            let target = f
                .nset
                .clone()
                .unwrap_or_else(|| format!("{} nodes", f.nodes.len()));
            let dof_label = match f.dof {
                1 => "X (1)",
                2 => "Y (2)",
                3 => "Z (3)",
                d => return Err(NossdyncError::DimensionMismatch(format!("invalid DOF {d}"))),
            };
            let wf = match &f.waveform {
                ForcingWaveform::Harmonic { frequency, .. } => match frequency {
                    FrequencySpec::Hz(hz) => format!("Harmonic @ {hz:.2} Hz"),
                    FrequencySpec::AutoMode { mode_1based, ratio } => {
                        format!("Harmonic @ `auto_f{mode_1based}` (ratio {ratio})")
                    }
                },
                ForcingWaveform::Constant => "Constant".to_string(),
                ForcingWaveform::HalfSine { t_start, duration } => {
                    format!("Half-sine [{t_start:.3e}, {:.3e}] s", t_start + duration)
                }
            };
            md.push_str(&format!(
                "| `{target}` | {dof_label} | {:.2} | {wf} |\n",
                f.amplitude
            ));
        }
        md.push('\n');
    }

    md.push_str("## 2. Performance & Contact Summary\n\n");
    md.push_str("| Metric | Value |\n| :--- | :--- |\n");
    md.push_str(&format!("| **FE Import** | {:.2} ms |\n", report.load_ms));
    md.push_str(&format!("| **CMS_ROM Build** | {:.2} ms |\n", report.cms_ms));
    md.push_str(&format!(
        "| **Leapfrog Integration** | {:.2} ms ({:.0} steps/s) |\n",
        report.sim_ms,
        (report.n_steps as f64) / (report.sim_ms * 1e-3).max(1e-9)
    ));
    md.push_str(&format!(
        "| **Contact Iterations** | {} total (max {} / step) |\n",
        report.total_contact_iters, report.max_contact_iters
    ));
    md.push_str(&format!(
        "| **Min Normal Displacement** | {:.4} mm |\n",
        report.min_normal_disp * 1e3
    ));
    md.push_str(&format!(
        "| **Peak Normal / Tangential Force** | {:.2} N / {:.2} N |\n\n",
        report.peak_normal_force, report.peak_tangential_force
    ));

    if !cgx_images.is_empty() {
        md.push_str("## 3. Model Geometry & 3D Mesh (CalculiX GraphiX)\n\n");
        for (caption, img_path) in cgx_images {
            let rel = rel_to(base_dir, img_path);
            md.push_str(&format!("### {caption}\n\n![{caption}]({rel})\n\n"));
        }
    }

    if !spec.plots.is_empty() {
        let sec_num = if cgx_images.is_empty() { 3 } else { 4 };
        md.push_str(&format!("## {sec_num}. Dynamic Response & Friction Plots\n\n"));
        for p in &spec.plots {
            if p.output.exists() {
                let title = p
                    .title
                    .clone()
                    .unwrap_or_else(|| rel_to(base_dir, &p.output));
                let rel = rel_to(base_dir, &p.output);
                md.push_str(&format!("### {title}\n\n![{title}]({rel})\n\n"));
            }
        }
    }

    let sec_art = 3
        + usize::from(!cgx_images.is_empty())
        + usize::from(!spec.plots.is_empty());
    md.push_str(&format!("## {sec_art}. Output Artifacts\n\n"));
    md.push_str("| Artifact | Size | Description |\n| :--- | :--- | :--- |\n");
    if let CaseInput::CalculixFiles { inp, .. } = &spec.input {
        let rel = rel_to(base_dir, inp);
        md.push_str(&format!(
            "| [`{rel}`]({rel}) | {} | CalculiX FE input deck |\n",
            human_size(inp)
        ));
    }
    if let Some(ref npz) = report.npz_path {
        let rel = rel_to(base_dir, npz);
        md.push_str(&format!(
            "| [`{rel}`]({rel}) | {} | Binary NumPy signal archive ({} samples) |\n",
            human_size(npz),
            report.n_frames
        ));
    }
    if let Some(ref frd) = report.frd_path {
        let rel = rel_to(base_dir, frd);
        md.push_str(&format!(
            "| [`{rel}`]({rel}) | {} | 3D CalculiX-GraphiX result file ({} snapshots) |\n",
            human_size(frd),
            report.n_frd_snapshots
        ));
    }
    if let Some(ref csv) = report.csv_path {
        let rel = rel_to(base_dir, csv);
        md.push_str(&format!(
            "| [`{rel}`]({rel}) | {} | Contact kinematics & reaction CSV summary |\n",
            human_size(csv)
        ));
    }
    for (_, img) in cgx_images {
        let rel = rel_to(base_dir, img);
        md.push_str(&format!(
            "| [`{rel}`]({rel}) | {} | CGX 3D geometry/contour screenshot |\n",
            human_size(img)
        ));
    }
    for p in &report.plot_paths {
        let rel = rel_to(base_dir, p);
        md.push_str(&format!(
            "| [`{rel}`]({rel}) | {} | Rendered `plotters` PNG figure |\n",
            human_size(p)
        ));
    }

    fs::write(report_path, md)?;
    Ok(())
}
