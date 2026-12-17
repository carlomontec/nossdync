use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use nalgebra::DVector;

use crate::calculix::frd::{write_simulation_frd_file, FrdExportConfig};
use crate::calculix::json::{parse_json_str, JsonValue};
use crate::calculix::CalculixFeModel;
use crate::cms::{CmsConfig, CmsRom, ContactNodeSpec, DampingModel};
use crate::contact::{ContactSolverConfig, ContactSolverMethod};
use crate::error::NossdyncError;
use crate::integrator::{integrate_leapfrog, LeapfrogConfig};
use crate::model::{ContactElement, ExternalForcing, StaticNormalGap};
use crate::sparse::{
    DenseCholeskyBackend, DenseEigenSolver, FaerSparseBackend, ShiftInvertLanczosSolver,
    SparseLdltBackend,
};

#[derive(Debug, Clone)]
pub enum CaseInput {
    CalculixFiles {
        inp: PathBuf,
        dof: PathBuf,
        sti: PathBuf,
        mas: PathBuf,
    },
    MultiSolverJson {
        json: PathBuf,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaseSolverKind {
    Faer,
    SparseLdlt,
    DenseCholesky,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaseEigensolverKind {
    ShiftInvertLanczos,
    Dense,
}

#[derive(Debug, Clone)]
pub struct CaseCmsSpec {
    pub config: CmsConfig,
    pub solver: CaseSolverKind,
    pub eigensolver: CaseEigensolverKind,
}

#[derive(Debug, Clone)]
pub struct CaseContactGroup {
    pub nset: Option<String>,
    pub nodes: Vec<u64>,
    pub normal: [f64; 3],
    pub tangent1: Option<[f64; 3]>,
    pub friction_coeff: f64,
    pub preload_normal: f64,
    pub area: f64,
    pub initial_gap: f64,
}

#[derive(Debug, Clone)]
pub enum FrequencySpec {
    Hz(f64),
    AutoF1 { ratio: f64 },
}

#[derive(Debug, Clone)]
pub enum ForcingWaveform {
    Harmonic {
        frequency: FrequencySpec,
        phase_rad: f64,
    },
    Constant,
    HalfSine {
        t_start: f64,
        duration: f64,
    },
}

#[derive(Debug, Clone)]
pub struct CaseForcingSpec {
    pub nset: Option<String>,
    pub nodes: Vec<u64>,
    pub dof: u8,
    pub amplitude: f64,
    pub waveform: ForcingWaveform,
}

#[derive(Debug, Clone)]
pub enum TimeStepSpec {
    Fixed(f64),
    Auto {
        cfl_factor: f64,
        max_dt: Option<f64>,
    },
}

#[derive(Debug, Clone)]
pub struct CaseIntegrationSpec {
    pub t_end: f64,
    pub dt: TimeStepSpec,
    pub n_frames: usize,
    pub sample_stride: Option<usize>,
    pub contact_solver: ContactSolverConfig,
}

#[derive(Debug, Clone)]
pub struct CaseOutputSpec {
    pub frd: Option<PathBuf>,
    pub include_forces: bool,
    pub include_velocities: bool,
    pub csv_summary: Option<PathBuf>,
}

/// Declarative simulation case parsed from a JSON file.
#[derive(Debug, Clone)]
pub struct CaseSpec {
    pub job_name: String,
    pub input: CaseInput,
    pub cms: CaseCmsSpec,
    pub contacts: Vec<CaseContactGroup>,
    pub forcing: Vec<CaseForcingSpec>,
    pub integration: CaseIntegrationSpec,
    pub output: CaseOutputSpec,
}

/// Summary report returned after executing a `CaseSpec`.
#[derive(Debug, Clone)]
pub struct CaseRunReport {
    pub job_name: String,
    pub n_nodes: usize,
    pub n_active_dofs: usize,
    pub n_internal_red: usize,
    pub n_boundary: usize,
    pub load_ms: f64,
    pub cms_ms: f64,
    pub sim_ms: f64,
    pub f1_free_hz: f64,
    pub f_max_red_hz: f64,
    pub dt: f64,
    pub n_steps: usize,
    pub total_contact_iters: usize,
    pub max_contact_iters: usize,
    pub min_normal_disp: f64,
    pub peak_normal_force: f64,
    pub peak_tangential_force: f64,
    pub n_frames: usize,
    pub frd_path: Option<PathBuf>,
    pub csv_path: Option<PathBuf>,
}

fn j_err(msg: impl Into<String>) -> NossdyncError {
    NossdyncError::JsonParseError(msg.into())
}

fn req_obj<'a>(val: &'a JsonValue, ctx: &str) -> Result<&'a BTreeMap<String, JsonValue>, NossdyncError> {
    val.as_object()
        .ok_or_else(|| j_err(format!("expected JSON object for '{ctx}'")))
}

fn req_str<'a>(obj: &'a BTreeMap<String, JsonValue>, key: &str) -> Result<&'a str, NossdyncError> {
    obj.get(key)
        .and_then(|v| v.as_str())
        .ok_or_else(|| j_err(format!("missing string field '{key}'")))
}

fn req_f64(obj: &BTreeMap<String, JsonValue>, key: &str) -> Result<f64, NossdyncError> {
    obj.get(key)
        .and_then(|v| v.as_f64())
        .ok_or_else(|| j_err(format!("missing numeric field '{key}'")))
}

fn opt_vec3(obj: &BTreeMap<String, JsonValue>, key: &str) -> Result<Option<[f64; 3]>, NossdyncError> {
    let Some(val) = obj.get(key) else {
        return Ok(None);
    };
    let arr = val
        .as_array()
        .ok_or_else(|| j_err(format!("expected 3-element array for '{key}'")))?;
    if arr.len() != 3 {
        return Err(j_err(format!("expected 3 elements in '{key}'")));
    }
    Ok(Some([
        arr[0].as_f64().ok_or_else(|| j_err(format!("non-number in '{key}'")))?,
        arr[1].as_f64().ok_or_else(|| j_err(format!("non-number in '{key}'")))?,
        arr[2].as_f64().ok_or_else(|| j_err(format!("non-number in '{key}'")))?,
    ]))
}

fn opt_u64_vec(obj: &BTreeMap<String, JsonValue>, key: &str) -> Result<Vec<u64>, NossdyncError> {
    let Some(val) = obj.get(key) else {
        return Ok(Vec::new());
    };
    let arr = val
        .as_array()
        .ok_or_else(|| j_err(format!("expected array for '{key}'")))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        out.push(
            item.as_u64()
                .ok_or_else(|| j_err(format!("expected node ID integer in '{key}'")))?,
        );
    }
    Ok(out)
}

fn resolve_rel(base_dir: &Path, p: &str) -> PathBuf {
    let pb = PathBuf::from(p);
    if pb.is_absolute() {
        pb
    } else {
        base_dir.join(pb)
    }
}

/// Loads and parses a declarative JSON simulation case from `path`.
pub fn load_case_file(path: &Path) -> Result<CaseSpec, NossdyncError> {
    let content = fs::read_to_string(path)?;
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let root_val = parse_json_str(&content)?;
    let root = req_obj(&root_val, "case root")?;

    let job_name = root
        .get("job_name")
        .and_then(|v| v.as_str())
        .unwrap_or("nossdync_job")
        .to_string();

    // Input
    let inp_obj = req_obj(
        root.get("input").ok_or_else(|| j_err("missing 'input'"))?,
        "input",
    )?;
    let input = if let Some(json_p) = inp_obj.get("json").and_then(|v| v.as_str()) {
        CaseInput::MultiSolverJson {
            json: resolve_rel(base_dir, json_p),
        }
    } else {
        CaseInput::CalculixFiles {
            inp: resolve_rel(base_dir, req_str(inp_obj, "inp")?),
            dof: resolve_rel(base_dir, req_str(inp_obj, "dof")?),
            sti: resolve_rel(base_dir, req_str(inp_obj, "sti")?),
            mas: resolve_rel(base_dir, req_str(inp_obj, "mas")?),
        }
    };

    // CMS
    let mut cms_cfg = CmsConfig::default();
    let mut solver = CaseSolverKind::Faer;
    let mut eigensolver = CaseEigensolverKind::ShiftInvertLanczos;
    if let Some(cms_val) = root.get("cms") {
        let cms_obj = req_obj(cms_val, "cms")?;
        if let Some(n_modes) = cms_obj.get("n_modes").and_then(|v| v.as_usize()) {
            cms_cfg.n_modes = n_modes;
        }
        if let Some(shift) = cms_obj.get("shift").and_then(|v| v.as_f64()) {
            cms_cfg.shift = shift;
        }
        if let Some(rbm_tol) = cms_obj.get("rbm_tol").and_then(|v| v.as_f64()) {
            cms_cfg.rbm_tol = rbm_tol;
        }
        if let Some(d_val) = cms_obj.get("damping") {
            let d_obj = req_obj(d_val, "cms.damping")?;
            let dtype = req_str(d_obj, "type")?.to_ascii_lowercase();
            cms_cfg.damping = match dtype.as_str() {
                "none" => DampingModel::None,
                "modal" => DampingModel::Modal {
                    zeta: req_f64(d_obj, "zeta")?,
                },
                "rayleigh" => DampingModel::Rayleigh {
                    alpha: d_obj.get("alpha").and_then(|v| v.as_f64()).unwrap_or(0.0),
                    beta: d_obj.get("beta").and_then(|v| v.as_f64()).unwrap_or(0.0),
                },
                other => return Err(j_err(format!("unknown damping type '{other}'"))),
            };
        }
        if let Some(s) = cms_obj.get("solver").and_then(|v| v.as_str()) {
            solver = match s.to_ascii_lowercase().as_str() {
                "faer" => CaseSolverKind::Faer,
                "sparse_ldlt" | "ldlt" => CaseSolverKind::SparseLdlt,
                "dense_cholesky" | "cholesky" => CaseSolverKind::DenseCholesky,
                other => return Err(j_err(format!("unknown solver '{other}'"))),
            };
        }
        if let Some(e) = cms_obj.get("eigensolver").and_then(|v| v.as_str()) {
            eigensolver = match e.to_ascii_lowercase().as_str() {
                "shift_invert_lanczos" | "lanczos" => CaseEigensolverKind::ShiftInvertLanczos,
                "dense" => CaseEigensolverKind::Dense,
                other => return Err(j_err(format!("unknown eigensolver '{other}'"))),
            };
        }
    }

    // Contacts
    let contacts_arr = root
        .get("contacts")
        .and_then(|v| v.as_array())
        .ok_or_else(|| j_err("missing 'contacts' array"))?;
    let mut contacts = Vec::with_capacity(contacts_arr.len());
    for (idx, c_val) in contacts_arr.iter().enumerate() {
        let c_obj = req_obj(c_val, &format!("contacts[{idx}]"))?;
        let nset = c_obj
            .get("nset")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let nodes = opt_u64_vec(c_obj, "nodes")?;
        if nset.is_none() && nodes.is_empty() {
            return Err(j_err(format!(
                "contacts[{idx}] must specify 'nset' or 'nodes'"
            )));
        }
        let normal = opt_vec3(c_obj, "normal")?
            .ok_or_else(|| j_err(format!("contacts[{idx}] missing 'normal'")))?;
        let tangent1 = opt_vec3(c_obj, "tangent1")?;
        let friction_coeff = c_obj
            .get("friction_coeff")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let preload_normal = c_obj
            .get("preload_normal")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let area = c_obj.get("area").and_then(|v| v.as_f64()).unwrap_or(1.0);
        let initial_gap = c_obj
            .get("initial_gap")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        contacts.push(CaseContactGroup {
            nset,
            nodes,
            normal,
            tangent1,
            friction_coeff,
            preload_normal,
            area,
            initial_gap,
        });
    }

    // Forcing (optional)
    let mut forcing = Vec::new();
    if let Some(f_arr) = root.get("forcing").and_then(|v| v.as_array()) {
        for (idx, f_val) in f_arr.iter().enumerate() {
            let f_obj = req_obj(f_val, &format!("forcing[{idx}]"))?;
            let nset = f_obj
                .get("nset")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
            let nodes = opt_u64_vec(f_obj, "nodes")?;
            if nset.is_none() && nodes.is_empty() {
                return Err(j_err(format!(
                    "forcing[{idx}] must specify 'nset' or 'nodes'"
                )));
            }
            let dof = f_obj.get("dof").and_then(|v| v.as_u64()).unwrap_or(3) as u8;
            let amplitude = req_f64(f_obj, "amplitude")?;
            let ftype = f_obj
                .get("type")
                .and_then(|v| v.as_str())
                .unwrap_or("harmonic")
                .to_ascii_lowercase();
            let waveform = match ftype.as_str() {
                "harmonic" => {
                    let ratio = f_obj
                        .get("frequency_ratio")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(1.0);
                    let freq = match f_obj.get("frequency_hz") {
                        Some(v) if v.as_f64().is_some() => FrequencySpec::Hz(v.as_f64().unwrap()),
                        Some(v) if v.as_str() == Some("auto_f1") => FrequencySpec::AutoF1 { ratio },
                        None => FrequencySpec::AutoF1 { ratio },
                        _ => {
                            return Err(j_err(format!(
                                "forcing[{idx}].frequency_hz must be number or 'auto_f1'"
                            )))
                        }
                    };
                    let phase_rad = f_obj
                        .get("phase_rad")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0);
                    ForcingWaveform::Harmonic {
                        frequency: freq,
                        phase_rad,
                    }
                }
                "constant" => ForcingWaveform::Constant,
                "half_sine" => ForcingWaveform::HalfSine {
                    t_start: f_obj
                        .get("t_start")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0),
                    duration: req_f64(f_obj, "duration")?,
                },
                other => return Err(j_err(format!("unknown forcing type '{other}'"))),
            };
            forcing.push(CaseForcingSpec {
                nset,
                nodes,
                dof,
                amplitude,
                waveform,
            });
        }
    }

    // Integration
    let int_obj = req_obj(
        root.get("integration")
            .ok_or_else(|| j_err("missing 'integration'"))?,
        "integration",
    )?;
    let t_end = req_f64(int_obj, "t_end")?;
    let cfl_factor = int_obj
        .get("cfl_factor")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.4);
    let max_dt = int_obj.get("max_dt").and_then(|v| v.as_f64());
    let dt = match int_obj.get("dt") {
        Some(v) if v.as_f64().is_some() => TimeStepSpec::Fixed(v.as_f64().unwrap()),
        Some(v) if v.as_str() == Some("auto") => TimeStepSpec::Auto { cfl_factor, max_dt },
        None => TimeStepSpec::Auto { cfl_factor, max_dt },
        _ => return Err(j_err("integration.dt must be a positive number or 'auto'")),
    };
    let n_frames = int_obj
        .get("n_frames")
        .and_then(|v| v.as_usize())
        .unwrap_or(200);
    let sample_stride = int_obj.get("sample_stride").and_then(|v| v.as_usize());

    let mut contact_solver = ContactSolverConfig::default();
    if let Some(cs_val) = int_obj.get("contact_solver") {
        let cs_obj = req_obj(cs_val, "integration.contact_solver")?;
        if let Some(m) = cs_obj.get("method").and_then(|v| v.as_str()) {
            contact_solver.method = match m.to_ascii_lowercase().as_str() {
                "pgs" => ContactSolverMethod::ProjectedGaussSeidel,
                "pjor" => ContactSolverMethod::ProjectedJacobi,
                other => return Err(j_err(format!("unknown contact solver '{other}'"))),
            };
        }
        if let Some(max_iter) = cs_obj.get("max_iter").and_then(|v| v.as_usize()) {
            contact_solver.max_iter = max_iter;
        }
        if let Some(tol) = cs_obj.get("tol").and_then(|v| v.as_f64()) {
            contact_solver.abs_tol = tol;
        }
        if let Some(abs_tol) = cs_obj.get("abs_tol").and_then(|v| v.as_f64()) {
            contact_solver.abs_tol = abs_tol;
        }
        if let Some(rel_tol) = cs_obj.get("rel_tol").and_then(|v| v.as_f64()) {
            contact_solver.rel_tol = rel_tol;
        }
        if let Some(rel) = cs_obj.get("relaxation").and_then(|v| v.as_f64()) {
            contact_solver.relaxation = rel;
        }
    }

    // Output
    let mut output = CaseOutputSpec {
        frd: None,
        include_forces: true,
        include_velocities: false,
        csv_summary: None,
    };
    if let Some(out_val) = root.get("output") {
        let out_obj = req_obj(out_val, "output")?;
        if let Some(frd_p) = out_obj.get("frd").and_then(|v| v.as_str()) {
            output.frd = Some(resolve_rel(base_dir, frd_p));
        }
        if let Some(inc_f) = out_obj.get("include_forces").and_then(|v| v.as_bool()) {
            output.include_forces = inc_f;
        }
        if let Some(inc_v) = out_obj.get("include_velocities").and_then(|v| v.as_bool()) {
            output.include_velocities = inc_v;
        }
        if let Some(csv_p) = out_obj.get("csv_summary").and_then(|v| v.as_str()) {
            output.csv_summary = Some(resolve_rel(base_dir, csv_p));
        }
    }

    Ok(CaseSpec {
        job_name,
        input,
        cms: CaseCmsSpec {
            config: cms_cfg,
            solver,
            eigensolver,
        },
        contacts,
        forcing,
        integration: CaseIntegrationSpec {
            t_end,
            dt,
            n_frames,
            sample_stride,
            contact_solver,
        },
        output,
    })
}

struct CompiledForcingTerm {
    f_unit_i: DVector<f64>,
    f_unit_b: DVector<f64>,
    amplitude: f64,
    waveform: CompiledWaveform,
}

enum CompiledWaveform {
    Harmonic { omega: f64, phase_rad: f64 },
    Constant,
    HalfSine { t_start: f64, duration: f64 },
}

struct CompiledForcing {
    terms: Vec<CompiledForcingTerm>,
}

impl ExternalForcing for CompiledForcing {
    fn eval(&self, t: f64, f_i: &mut DVector<f64>, f_b: &mut DVector<f64>) {
        f_i.fill(0.0);
        f_b.fill(0.0);
        for term in &self.terms {
            let factor = match term.waveform {
                CompiledWaveform::Harmonic { omega, phase_rad } => {
                    term.amplitude * (omega * t + phase_rad).sin()
                }
                CompiledWaveform::Constant => term.amplitude,
                CompiledWaveform::HalfSine { t_start, duration } => {
                    if t >= t_start && t <= t_start + duration && duration > 0.0 {
                        term.amplitude * (PI * (t - t_start) / duration).sin()
                    } else {
                        0.0
                    }
                }
            };
            f_i.axpy(factor, &term.f_unit_i, 1.0);
            f_b.axpy(factor, &term.f_unit_b, 1.0);
        }
    }
}

fn resolve_nodes(
    fe: &CalculixFeModel,
    nset: Option<&str>,
    explicit: &[u64],
) -> Result<Vec<u64>, NossdyncError> {
    if let Some(name) = nset {
        let key = name.trim().to_ascii_uppercase();
        if let Some(ids) = fe.mesh.nsets.get(&key) {
            return Ok(ids.clone());
        }
        return Err(NossdyncError::MissingEntity(format!(
            "NSET '{name}' not found in mesh"
        )));
    }
    Ok(explicit.to_vec())
}

fn build_rom_with_selected_backends(
    fe: &CalculixFeModel,
    contact_specs: &[ContactNodeSpec],
    cms: &CaseCmsSpec,
) -> Result<CmsRom, NossdyncError> {
    match (cms.solver, cms.eigensolver) {
        (CaseSolverKind::Faer, CaseEigensolverKind::ShiftInvertLanczos) => {
            let b = FaerSparseBackend;
            let e = ShiftInvertLanczosSolver::new(&b);
            fe.build_cms_rom(contact_specs, &cms.config, &b, &e)
        }
        (CaseSolverKind::Faer, CaseEigensolverKind::Dense) => {
            let b = FaerSparseBackend;
            let e = DenseEigenSolver;
            fe.build_cms_rom(contact_specs, &cms.config, &b, &e)
        }
        (CaseSolverKind::SparseLdlt, CaseEigensolverKind::ShiftInvertLanczos) => {
            let b = SparseLdltBackend;
            let e = ShiftInvertLanczosSolver::new(&b);
            fe.build_cms_rom(contact_specs, &cms.config, &b, &e)
        }
        (CaseSolverKind::SparseLdlt, CaseEigensolverKind::Dense) => {
            let b = SparseLdltBackend;
            let e = DenseEigenSolver;
            fe.build_cms_rom(contact_specs, &cms.config, &b, &e)
        }
        (CaseSolverKind::DenseCholesky, CaseEigensolverKind::ShiftInvertLanczos) => {
            let b = DenseCholeskyBackend;
            let e = ShiftInvertLanczosSolver::new(&b);
            fe.build_cms_rom(contact_specs, &cms.config, &b, &e)
        }
        (CaseSolverKind::DenseCholesky, CaseEigensolverKind::Dense) => {
            let b = DenseCholeskyBackend;
            let e = DenseEigenSolver;
            fe.build_cms_rom(contact_specs, &cms.config, &b, &e)
        }
    }
}

/// Loads a `case.json` file, builds the `CmsRom`, runs `integrate_leapfrog`, and writes outputs.
pub fn run_case_file(path: &Path) -> Result<CaseRunReport, NossdyncError> {
    let spec = load_case_file(path)?;

    let t_load = Instant::now();
    let fe_raw = match &spec.input {
        CaseInput::CalculixFiles { inp, dof, sti, mas } => {
            CalculixFeModel::from_files(inp, dof, sti, mas)?
        }
        CaseInput::MultiSolverJson { json } => CalculixFeModel::from_json_file(json)?,
    };
    let fe = fe_raw.eliminate_dirichlet_dofs()?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

    let mut contact_specs = Vec::new();
    let mut initial_gaps = Vec::new();
    for grp in &spec.contacts {
        let nids = resolve_nodes(&fe, grp.nset.as_deref(), &grp.nodes)?;
        for nid in nids {
            let mut ce = ContactElement::new(grp.friction_coeff)
                .with_preload(grp.preload_normal)
                .with_area(grp.area);
            let _ = &mut ce;
            let mut cspec = ContactNodeSpec::new(nid, grp.normal, ce);
            if let Some(t1) = grp.tangent1 {
                cspec = cspec.with_tangent1(t1);
            }
            contact_specs.push(cspec);
            initial_gaps.push(grp.initial_gap);
        }
    }

    let t_cms = Instant::now();
    let rom = build_rom_with_selected_backends(&fe, &contact_specs, &spec.cms)?;
    let cms_ms = t_cms.elapsed().as_secs_f64() * 1e3;

    // 1st free-interface natural frequency directly from MacNeal CMS.
    let f1_free_hz = rom
        .free_interface_freqs_hz
        .iter()
        .copied()
        .find(|&f| f > 0.0)
        .unwrap_or(0.0);

    let f_max_red_hz = rom
        .constrained_internal_freqs_hz
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);
    let omega_max = 2.0 * PI * f_max_red_hz.max(1.0);
    let dt = match spec.integration.dt {
        TimeStepSpec::Fixed(v) => v,
        TimeStepSpec::Auto { cfl_factor, max_dt } => {
            let auto_dt = cfl_factor / omega_max;
            match max_dt {
                Some(m) => auto_dt.min(m),
                None => auto_dt,
            }
        }
    };
    if !dt.is_finite() || dt <= 0.0 {
        return Err(NossdyncError::InvalidTimeStep(dt));
    }
    let n_steps = (spec.integration.t_end / dt).ceil().max(1.0) as usize;
    let sample_stride = spec
        .integration
        .sample_stride
        .unwrap_or_else(|| (n_steps / spec.integration.n_frames.max(1)).max(1));

    let mut terms = Vec::with_capacity(spec.forcing.len());
    for fspec in &spec.forcing {
        let nids = resolve_nodes(&fe, fspec.nset.as_deref(), &fspec.nodes)?;
        let mut e_load = DVector::zeros(fe.dof_map.len());
        let share = 1.0 / (nids.len().max(1) as f64);
        for nid in nids {
            let idx = fe.dof_map.get_index(nid, fspec.dof).ok_or_else(|| {
                NossdyncError::MissingEntity(format!(
                    "forcing DOF {}.{} not found in DofMap",
                    nid, fspec.dof
                ))
            })?;
            e_load[idx] += share;
        }
        let (f_unit_i, f_unit_b) = rom.project_forcing(&e_load)?;
        let waveform = match fspec.waveform {
            ForcingWaveform::Harmonic {
                ref frequency,
                phase_rad,
            } => {
                let f_hz = match frequency {
                    FrequencySpec::Hz(v) => *v,
                    FrequencySpec::AutoF1 { ratio } => f1_free_hz * ratio,
                };
                CompiledWaveform::Harmonic {
                    omega: 2.0 * PI * f_hz,
                    phase_rad,
                }
            }
            ForcingWaveform::Constant => CompiledWaveform::Constant,
            ForcingWaveform::HalfSine { t_start, duration } => {
                CompiledWaveform::HalfSine { t_start, duration }
            }
        };
        terms.push(CompiledForcingTerm {
            f_unit_i,
            f_unit_b,
            amplitude: fspec.amplitude,
            waveform,
        });
    }
    let forcing = CompiledForcing { terms };

    let q_i0 = DVector::zeros(rom.model.n_internal());
    let u_i0 = DVector::zeros(rom.model.n_internal());
    let config = LeapfrogConfig::new(dt, n_steps)
        .with_sample_stride(sample_stride)
        .with_contact_config(spec.integration.contact_solver.clone());

    let t_sim = Instant::now();
    let res = integrate_leapfrog(
        &rom.model,
        &q_i0,
        &u_i0,
        &forcing,
        &StaticNormalGap::new(initial_gaps),
        &config,
    )?;
    let sim_ms = t_sim.elapsed().as_secs_f64() * 1e3;

    let n_c = contact_specs.len();
    let mut min_normal_disp = f64::INFINITY;
    let mut peak_normal_force = 0.0_f64;
    let mut peak_tangential_force = 0.0_f64;
    for (qb, lam) in res.q_b.iter().zip(res.lambda.iter()) {
        let mut fn_sum = 0.0;
        let mut ft_sum = 0.0;
        for c in 0..n_c {
            min_normal_disp = min_normal_disp.min(qb[3 * c]);
            fn_sum += lam[3 * c];
            ft_sum += lam[3 * c + 1].hypot(lam[3 * c + 2]);
        }
        peak_normal_force = peak_normal_force.max(fn_sum);
        peak_tangential_force = peak_tangential_force.max(ft_sum);
    }

    if let Some(ref frd_path) = spec.output.frd {
        write_simulation_frd_file(
            frd_path,
            &fe.mesh,
            &fe.dof_map,
            &rom,
            &res,
            &FrdExportConfig {
                job_name: spec.job_name.clone(),
                include_forces: spec.output.include_forces,
                include_velocities: spec.output.include_velocities,
            },
        )?;
    }

    if let Some(ref csv_path) = spec.output.csv_summary {
        let mut w = BufWriter::new(File::create(csv_path)?);
        writeln!(w, "time,min_q_n,sum_fn,sum_ft")?;
        for ((&t, qb), lam) in res
            .time
            .iter()
            .zip(res.q_b.iter())
            .zip(res.lambda.iter())
        {
            let mut min_qn = f64::INFINITY;
            let mut fn_sum = 0.0;
            let mut ft_sum = 0.0;
            for c in 0..n_c {
                min_qn = min_qn.min(qb[3 * c]);
                fn_sum += lam[3 * c];
                ft_sum += lam[3 * c + 1].hypot(lam[3 * c + 2]);
            }
            writeln!(w, "{t:.8e},{min_qn:.8e},{fn_sum:.8e},{ft_sum:.8e}")?;
        }
        w.flush()?;
    }

    Ok(CaseRunReport {
        job_name: spec.job_name,
        n_nodes: fe.mesh.nodes.len(),
        n_active_dofs: fe.dof_map.len(),
        n_internal_red: rom.model.n_internal(),
        n_boundary: rom.model.n_boundary(),
        load_ms,
        cms_ms,
        sim_ms,
        f1_free_hz,
        f_max_red_hz,
        dt,
        n_steps,
        total_contact_iters: res.total_contact_iters,
        max_contact_iters: res.max_contact_iters,
        min_normal_disp,
        peak_normal_force,
        peak_tangential_force,
        n_frames: res.time.len(),
        frd_path: spec.output.frd,
        csv_path: spec.output.csv_summary,
    })
}
