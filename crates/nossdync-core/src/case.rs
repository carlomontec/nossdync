use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use nalgebra::{DMatrix, DVector};

use crate::calculix::frd::{write_simulation_frd_file, FrdExportConfig};
use crate::calculix::json::{parse_json_str, JsonValue};
use crate::calculix::CalculixFeModel;
use crate::cms::{CmsConfig, CmsRom, ContactNodeSpec, DampingModel};
use crate::contact::{ContactSolverConfig, ContactSolverMethod};
use crate::error::NossdyncError;
use crate::integrator::{integrate_leapfrog, LeapfrogConfig, SimulationResult};
use crate::model::{ContactElement, ExternalForcing, StaticNormalGap};
use crate::npz::{MonitorSeries, SignalArchive};
use crate::plot::{
    render_plots, AggregationMode, PhaseColorMap, PlotComponent, PlotKind, PlotQuantity, PlotSpec,
};
use crate::report::{run_cgx_fbd_screenshots, write_markdown_report, CgxFbdSpec};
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
    AutoMode { mode_1based: usize, ratio: f64 },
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
    pub t_end: Option<f64>,
    pub n_periods: Option<f64>,
    pub dt: TimeStepSpec,
    pub samples_per_period: Option<usize>,
    pub n_samples: Option<usize>,
    pub sample_stride: Option<usize>,
    pub contact_solver: ContactSolverConfig,
}

#[derive(Debug, Clone)]
pub struct CaseOutputSpec {
    pub npz: Option<PathBuf>,
    pub monitor_nsets: Vec<String>,
    pub monitor_nodes: Vec<u64>,
    pub frd: Option<PathBuf>,
    pub frd_snapshots: usize,
    pub frd_period_range: Option<[f64; 2]>,
    pub include_forces: bool,
    pub include_velocities: bool,
    pub csv_summary: Option<PathBuf>,
    pub report: Option<PathBuf>,
    pub cgx_fbd: Option<CgxFbdSpec>,
    pub cgx_bin: Option<String>,
}

/// Declarative simulation case parsed from a TOML or JSON file.
#[derive(Debug, Clone)]
pub struct CaseSpec {
    pub job_name: String,
    pub input: CaseInput,
    pub cms: CaseCmsSpec,
    pub contacts: Vec<CaseContactGroup>,
    pub forcing: Vec<CaseForcingSpec>,
    pub integration: CaseIntegrationSpec,
    pub output: CaseOutputSpec,
    pub plots: Vec<PlotSpec>,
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
    pub n_frd_snapshots: usize,
    pub excitation_freq_hz: Option<f64>,
    pub npz_path: Option<PathBuf>,
    pub frd_path: Option<PathBuf>,
    pub csv_path: Option<PathBuf>,
    pub plot_paths: Vec<PathBuf>,
    pub report_path: Option<PathBuf>,
    pub cgx_image_paths: Vec<PathBuf>,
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

fn opt_range2(obj: &BTreeMap<String, JsonValue>, key: &str) -> Result<Option<[f64; 2]>, NossdyncError> {
    let Some(val) = obj.get(key) else {
        return Ok(None);
    };
    let arr = val
        .as_array()
        .ok_or_else(|| j_err(format!("expected 2-element array for '{key}'")))?;
    if arr.len() != 2 {
        return Err(j_err(format!("expected 2 elements in '{key}'")));
    }
    Ok(Some([
        arr[0].as_f64().ok_or_else(|| j_err(format!("non-number in '{key}'")))?,
        arr[1].as_f64().ok_or_else(|| j_err(format!("non-number in '{key}'")))?,
    ]))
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

fn toml_to_json_value(val: toml::Value) -> JsonValue {
    match val {
        toml::Value::String(s) => JsonValue::String(s),
        toml::Value::Integer(i) => JsonValue::Number(i as f64),
        toml::Value::Float(f) => JsonValue::Number(f),
        toml::Value::Boolean(b) => JsonValue::Bool(b),
        toml::Value::Datetime(dt) => JsonValue::String(dt.to_string()),
        toml::Value::Array(arr) => {
            JsonValue::Array(arr.into_iter().map(toml_to_json_value).collect())
        }
        toml::Value::Table(tbl) => {
            let mut map = BTreeMap::new();
            for (k, v) in tbl {
                map.insert(k, toml_to_json_value(v));
            }
            JsonValue::Object(map)
        }
    }
}

/// Loads and parses a declarative TOML (`.toml`) or JSON (`.json`) simulation case from `path`.
pub fn load_case_file(path: &Path) -> Result<CaseSpec, NossdyncError> {
    let content = fs::read_to_string(path)?;
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let is_json = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("json") || e.eq_ignore_ascii_case("jsonc"))
        .unwrap_or(false);
    let root_val = if is_json {
        parse_json_str(&content)?
    } else {
        let toml_val: toml::Value = toml::from_str(&content).map_err(|e| NossdyncError::ParseError {
            file: path.display().to_string(),
            line: e
                .span()
                .map(|sp| content[..sp.start].lines().count().max(1))
                .unwrap_or(1),
            message: e.message().to_string(),
        })?;
        toml_to_json_value(toml_val)
    };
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
                        Some(v) if v.as_str().is_some() => {
                            let s = v.as_str().unwrap().trim().to_ascii_lowercase();
                            if let Some(num_str) = s.strip_prefix("auto_f") {
                                let k = num_str.parse::<usize>().ok().filter(|&k| k >= 1).ok_or_else(|| {
                                    j_err(format!("forcing[{idx}].frequency_hz invalid auto mode '{s}'"))
                                })?;
                                FrequencySpec::AutoMode {
                                    mode_1based: k,
                                    ratio,
                                }
                            } else {
                                return Err(j_err(format!(
                                    "forcing[{idx}].frequency_hz must be a number or 'auto_f<k>' (got '{s}')"
                                )));
                            }
                        }
                        None => FrequencySpec::AutoMode {
                            mode_1based: 1,
                            ratio,
                        },
                        _ => {
                            return Err(j_err(format!(
                                "forcing[{idx}].frequency_hz must be number or 'auto_f<k>'"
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
    let t_end = int_obj.get("t_end").and_then(|v| v.as_f64());
    let n_periods = int_obj.get("n_periods").and_then(|v| v.as_f64());
    if t_end.is_none() && n_periods.is_none() {
        return Err(j_err(
            "integration must specify either 't_end' (seconds) or 'n_periods'",
        ));
    }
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
    let samples_per_period = int_obj
        .get("samples_per_period")
        .and_then(|v| v.as_usize());
    let n_samples = int_obj
        .get("n_samples")
        .or_else(|| int_obj.get("n_frames"))
        .and_then(|v| v.as_usize());
    let sample_stride = int_obj.get("sample_stride").and_then(|v| v.as_usize());

    let mut contact_solver = ContactSolverConfig::default();
    if let Some(cs_val) = int_obj.get("contact_solver") {
        let cs_obj = req_obj(cs_val, "integration.contact_solver")?;
        if let Some(m) = cs_obj.get("method").and_then(|v| v.as_str()) {
            contact_solver.method = match m.to_ascii_lowercase().as_str() {
                "psor" | "pgs" => ContactSolverMethod::ProjectedGaussSeidel,
                "pjor" => ContactSolverMethod::ProjectedJacobi,
                other => return Err(j_err(format!("unknown contact solver '{other}' (expected 'psor' or 'pjor')"))),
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
        npz: None,
        monitor_nsets: Vec::new(),
        monitor_nodes: Vec::new(),
        frd: None,
        frd_snapshots: 200,
        frd_period_range: None,
        include_forces: true,
        include_velocities: false,
        csv_summary: None,
        report: None,
        cgx_fbd: None,
        cgx_bin: None,
    };
    if let Some(out_val) = root.get("output") {
        let out_obj = req_obj(out_val, "output")?;
        if let Some(npz_p) = out_obj.get("npz").and_then(|v| v.as_str()) {
            output.npz = Some(resolve_rel(base_dir, npz_p));
        }
        if let Some(arr) = out_obj.get("monitor_nsets").and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(s) = item.as_str() {
                    output.monitor_nsets.push(s.to_string());
                }
            }
        }
        output.monitor_nodes = opt_u64_vec(out_obj, "monitor_nodes")?;
        if let Some(frd_p) = out_obj.get("frd").and_then(|v| v.as_str()) {
            output.frd = Some(resolve_rel(base_dir, frd_p));
        }
        if let Some(snaps) = out_obj.get("frd_snapshots").and_then(|v| v.as_usize()) {
            output.frd_snapshots = snaps;
        }
        output.frd_period_range = opt_range2(out_obj, "frd_period_range")?;
        if let Some(inc_f) = out_obj.get("include_forces").and_then(|v| v.as_bool()) {
            output.include_forces = inc_f;
        }
        if let Some(inc_v) = out_obj.get("include_velocities").and_then(|v| v.as_bool()) {
            output.include_velocities = inc_v;
        }
        if let Some(csv_p) = out_obj.get("csv_summary").and_then(|v| v.as_str()) {
            output.csv_summary = Some(resolve_rel(base_dir, csv_p));
        }
        if let Some(rep_p) = out_obj.get("report").and_then(|v| v.as_str()) {
            output.report = Some(resolve_rel(base_dir, rep_p));
        }
        if let Some(fbd_s) = out_obj.get("cgx_fbd").and_then(|v| v.as_str()) {
            output.cgx_fbd = Some(if fbd_s.eq_ignore_ascii_case("auto") {
                CgxFbdSpec::Auto
            } else {
                CgxFbdSpec::Script(resolve_rel(base_dir, fbd_s))
            });
        }
        if let Some(bin_s) = out_obj.get("cgx_bin").and_then(|v| v.as_str()) {
            output.cgx_bin = Some(bin_s.to_string());
        }
    }

    // Plots (optional [[plots]] array)
    let mut plots = Vec::new();
    if let Some(plots_arr) = root.get("plots").and_then(|v| v.as_array()) {
        for (idx, p_val) in plots_arr.iter().enumerate() {
            let p_obj = req_obj(p_val, &format!("plots[{idx}]"))?;
            let kind = match p_obj
                .get("kind")
                .and_then(|v| v.as_str())
                .unwrap_or("time_series")
                .to_ascii_lowercase()
                .as_str()
            {
                "time_series" | "timeseries" => PlotKind::TimeSeries,
                "phase_portrait" | "phase" => PlotKind::PhasePortrait,
                other => return Err(j_err(format!("plots[{idx}] unknown kind '{other}'"))),
            };
            let out_p = resolve_rel(base_dir, req_str(p_obj, "output")?);
            let quantity = match p_obj
                .get("quantity")
                .and_then(|v| v.as_str())
                .unwrap_or("disp")
                .to_ascii_lowercase()
                .as_str()
            {
                "disp" | "displacement" => PlotQuantity::Disp,
                "vel" | "velocity" => PlotQuantity::Vel,
                "force_n" | "fn" => PlotQuantity::ForceN,
                "force_t" | "ft" => PlotQuantity::ForceT,
                "gap" => PlotQuantity::Gap,
                "energy" => PlotQuantity::Energy,
                "contact_activity" | "activity" => PlotQuantity::ContactActivity,
                "contact_forces" | "forces" => PlotQuantity::ContactForces,
                other => return Err(j_err(format!("plots[{idx}] unknown quantity '{other}'"))),
            };
            let default_comp = match quantity {
                PlotQuantity::ForceN | PlotQuantity::Gap => PlotComponent::N,
                PlotQuantity::ForceT => PlotComponent::TMag,
                _ => PlotComponent::Z,
            };
            let component = match p_obj.get("component").and_then(|v| v.as_str()) {
                Some(c) => match c.to_ascii_lowercase().as_str() {
                    "x" => PlotComponent::X,
                    "y" => PlotComponent::Y,
                    "z" => PlotComponent::Z,
                    "mag" => PlotComponent::Mag,
                    "n" => PlotComponent::N,
                    "t1" => PlotComponent::T1,
                    "t2" => PlotComponent::T2,
                    "t_mag" | "tmag" => PlotComponent::TMag,
                    other => {
                        return Err(j_err(format!(
                            "plots[{idx}] unknown component '{other}'"
                        )))
                    }
                },
                None => default_comp,
            };
            let default_mode = match quantity {
                PlotQuantity::ForceN | PlotQuantity::ForceT => AggregationMode::Sum,
                _ => AggregationMode::Each,
            };
            let mode = match p_obj.get("mode").and_then(|v| v.as_str()) {
                Some(m) => match m.to_ascii_lowercase().as_str() {
                    "each" => AggregationMode::Each,
                    "sum" => AggregationMode::Sum,
                    "mean" | "avg" => AggregationMode::Mean,
                    "envelope" | "minmax" => AggregationMode::Envelope,
                    other => return Err(j_err(format!("plots[{idx}] unknown mode '{other}'"))),
                },
                None => default_mode,
            };
            let colormap = match p_obj
                .get("colormap")
                .and_then(|v| v.as_str())
                .unwrap_or("parula")
                .to_ascii_lowercase()
                .as_str()
            {
                "parula" => PhaseColorMap::Parula,
                "viridis" => PhaseColorMap::Viridis,
                "plasma" => PhaseColorMap::Plasma,
                "cubehelix" => PhaseColorMap::Cubehelix,
                "solid" => PhaseColorMap::Solid,
                other => return Err(j_err(format!("plots[{idx}] unknown colormap '{other}'"))),
            };
            plots.push(PlotSpec {
                kind,
                output: out_p,
                title: p_obj.get("title").and_then(|v| v.as_str()).map(|s| s.to_string()),
                xlabel: p_obj.get("xlabel").and_then(|v| v.as_str()).map(|s| s.to_string()),
                ylabel: p_obj.get("ylabel").and_then(|v| v.as_str()).map(|s| s.to_string()),
                width: p_obj.get("width").and_then(|v| v.as_u64()).unwrap_or(1600) as u32,
                height: p_obj.get("height").and_then(|v| v.as_u64()).unwrap_or(1000) as u32,
                quantity,
                monitor: p_obj.get("monitor").and_then(|v| v.as_str()).map(|s| s.to_string()),
                node: p_obj.get("node").and_then(|v| v.as_u64()),
                component,
                mode,
                period_range: opt_range2(p_obj, "period_range")?,
                t_range: opt_range2(p_obj, "t_range")?,
                show_periods_axis: p_obj
                    .get("show_periods_axis")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true),
                colormap,
            });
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
            n_periods,
            dt,
            samples_per_period,
            n_samples,
            sample_stride,
            contact_solver,
        },
        output,
        plots,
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

    // Non-rigid free-interface natural frequencies directly from MacNeal CMS.
    let free_freqs_nonzero: Vec<f64> = rom
        .free_interface_freqs_hz
        .iter()
        .copied()
        .filter(|&f| f > 0.0)
        .collect();
    let f1_free_hz = free_freqs_nonzero.first().copied().unwrap_or(0.0);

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
    let mut terms = Vec::with_capacity(spec.forcing.len());
    let mut excitation_freq_hz: Option<f64> = None;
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
                    FrequencySpec::AutoMode { mode_1based, ratio } => {
                        let base = free_freqs_nonzero.get(mode_1based - 1).copied().ok_or_else(|| {
                            NossdyncError::MissingEntity(format!(
                                "auto_f{mode_1based} requested, but only {} non-rigid free modes retained",
                                free_freqs_nonzero.len()
                            ))
                        })?;
                        base * ratio
                    }
                };
                if excitation_freq_hz.is_none() && f_hz > 0.0 {
                    excitation_freq_hz = Some(f_hz);
                }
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

    let t_end = match (spec.integration.t_end, spec.integration.n_periods) {
        (Some(t), _) => t,
        (None, Some(np)) => {
            let f_exc = excitation_freq_hz.filter(|&f| f > 0.0).ok_or(
                NossdyncError::InvalidParameter(
                    "integration.n_periods requires at least one positive harmonic forcing frequency",
                ),
            )?;
            np / f_exc
        }
        (None, None) => {
            return Err(NossdyncError::InvalidParameter(
                "integration must specify either t_end or n_periods",
            ))
        }
    };
    let n_steps = (t_end / dt).ceil().max(1.0) as usize;
    let sample_stride = if let Some(stride) = spec.integration.sample_stride {
        stride.max(1)
    } else if let Some(spp) = spec.integration.samples_per_period {
        let f_exc = excitation_freq_hz.filter(|&f| f > 0.0).ok_or(
            NossdyncError::InvalidParameter(
                "integration.samples_per_period requires a positive harmonic forcing frequency",
            ),
        )?;
        let steps_per_period = 1.0 / (f_exc * dt);
        (steps_per_period / (spp.max(1) as f64)).round().max(1.0) as usize
    } else if let Some(ns) = spec.integration.n_samples {
        (n_steps / ns.max(1)).max(1)
    } else {
        (n_steps / 2000).max(1)
    };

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
        &StaticNormalGap::new(initial_gaps.clone()),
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

    let mut n_frd_snapshots = 0usize;
    if let Some(ref frd_path) = spec.output.frd {
        let candidate_indices: Vec<usize> = if let Some([p0, p1]) = spec.output.frd_period_range {
            let f_exc = excitation_freq_hz.filter(|&f| f > 0.0).ok_or(
                NossdyncError::InvalidParameter(
                    "output.frd_period_range requires a positive harmonic forcing frequency",
                ),
            )?;
            let t0 = p0 / f_exc;
            let t1 = p1 / f_exc;
            res.time
                .iter()
                .enumerate()
                .filter(|(_, &t)| t >= t0 - 1e-15 && t <= t1 + 1e-15)
                .map(|(i, _)| i)
                .collect()
        } else {
            (0..res.time.len()).collect()
        };

        let target = spec.output.frd_snapshots.max(1);
        let picked: Vec<usize> = if candidate_indices.len() <= target {
            candidate_indices
        } else {
            let last = candidate_indices.len() - 1;
            let denom = (target - 1).max(1);
            (0..target)
                .map(|k| candidate_indices[(k * last) / denom])
                .collect()
        };
        n_frd_snapshots = picked.len();

        let frd_res = SimulationResult {
            time: picked.iter().map(|&i| res.time[i]).collect(),
            q_i: picked.iter().map(|&i| res.q_i[i].clone()).collect(),
            u_i: picked.iter().map(|&i| res.u_i[i].clone()).collect(),
            q_b: picked.iter().map(|&i| res.q_b[i].clone()).collect(),
            lambda: picked.iter().map(|&i| res.lambda[i].clone()).collect(),
            total_contact_iters: res.total_contact_iters,
            max_contact_iters: res.max_contact_iters,
        };

        write_simulation_frd_file(
            frd_path,
            &fe.mesh,
            &fe.dof_map,
            &rom,
            &frd_res,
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

    // Build SignalArchive when .npz or [[plots]] are requested.
    let need_archive = spec.output.npz.is_some() || !spec.plots.is_empty();
    let mut plot_paths = Vec::new();
    if need_archive {
        let n_frames = res.time.len();
        let mut energy = Vec::with_capacity(n_frames);
        let mut contact_q_b = DMatrix::zeros(n_frames, 3 * n_c);
        let mut contact_gap_n = DMatrix::zeros(n_frames, n_c);
        let mut contact_lambda = DMatrix::zeros(n_frames, 3 * n_c);

        // Prepare monitor node sets (including "ALL" and optional monitor_nodes).
        let mut mon_defs: Vec<(String, Vec<u64>)> = Vec::new();
        for name in &spec.output.monitor_nsets {
            if name.eq_ignore_ascii_case("ALL") {
                mon_defs.push(("ALL".to_string(), fe.mesh.nodes.keys().copied().collect()));
            } else {
                let nids = resolve_nodes(&fe, Some(name), &[])?;
                mon_defs.push((name.to_ascii_uppercase(), nids));
            }
        }
        if !spec.output.monitor_nodes.is_empty() {
            mon_defs.push(("CUSTOM".to_string(), spec.output.monitor_nodes.clone()));
        }

        let mut monitors = BTreeMap::new();
        struct MonitorBasis {
            name: String,
            phi_mon: DMatrix<f64>,
            psi_res_mon: DMatrix<f64>,
            active_rows: Vec<(usize, usize)>,
        }
        let mut mon_bases = Vec::with_capacity(mon_defs.len());
        let n_m = rom.phi.ncols();
        let n_b = rom.psi_res.ncols();
        for (name, nids) in &mon_defs {
            monitors.insert(
                name.clone(),
                MonitorSeries {
                    node_ids: nids.clone(),
                    disp: DMatrix::zeros(n_frames, 3 * nids.len()),
                    vel: DMatrix::zeros(n_frames, 3 * nids.len()),
                },
            );
            let mut active_rows = Vec::new();
            for (j, &nid) in nids.iter().enumerate() {
                for dir in 0..3 {
                    if let Some(dof_idx) = fe.dof_map.get_index(nid, (dir + 1) as u8) {
                        active_rows.push((3 * j + dir, dof_idx));
                    }
                }
            }
            let n_rows = active_rows.len();
            let mut phi_mon = DMatrix::zeros(n_rows, n_m);
            let mut psi_res_mon = DMatrix::zeros(n_rows, n_b);
            for (r, &(_, dof_idx)) in active_rows.iter().enumerate() {
                for c in 0..n_m {
                    phi_mon[(r, c)] = rom.phi[(dof_idx, c)];
                }
                for c in 0..n_b {
                    psi_res_mon[(r, c)] = rom.psi_res[(dof_idx, c)];
                }
            }
            mon_bases.push(MonitorBasis {
                name: name.clone(),
                phi_mon,
                psi_res_mon,
                active_rows,
            });
        }

        for s in 0..n_frames {
            let qi = &res.q_i[s];
            let ui = &res.u_i[s];
            let qb = &res.q_b[s];
            let lam = &res.lambda[s];

            let ke = 0.5 * ui.dot(&(&rom.model.m_ii * ui));
            let pe = 0.5
                * (qi.dot(&(&rom.model.k_ii * qi))
                    + 2.0 * qi.dot(&(&rom.model.k_ib * qb))
                    + qb.dot(&(&rom.model.k_bb * qb)));
            energy.push([ke, pe, ke + pe]);

            for c in 0..n_c {
                contact_q_b[(s, 3 * c)] = qb[3 * c];
                contact_q_b[(s, 3 * c + 1)] = qb[3 * c + 1];
                contact_q_b[(s, 3 * c + 2)] = qb[3 * c + 2];
                contact_gap_n[(s, c)] = qb[3 * c] + initial_gaps[c];
                contact_lambda[(s, 3 * c)] = lam[3 * c];
                contact_lambda[(s, 3 * c + 1)] = lam[3 * c + 1];
                contact_lambda[(s, 3 * c + 2)] = lam[3 * c + 2];
            }

            if !mon_bases.is_empty() {
                let lam_eff = &rom.model.k_bb * (qb - &rom.phi_b * qi);
                for mb in &mon_bases {
                    let q_mon = &mb.phi_mon * qi + &mb.psi_res_mon * &lam_eff;
                    let u_mon = &mb.phi_mon * ui;
                    let mon = monitors.get_mut(&mb.name).unwrap();
                    for (r, &(col, _)) in mb.active_rows.iter().enumerate() {
                        mon.disp[(s, col)] = q_mon[r];
                        mon.vel[(s, col)] = u_mon[r];
                    }
                }
            }
        }

        let archive = SignalArchive {
            time: res.time.clone(),
            excitation_freq_hz,
            energy,
            contact_nodes: contact_specs.iter().map(|c| c.node_id).collect(),
            contact_q_b,
            contact_gap_n,
            contact_lambda,
            monitors,
        };

        if let Some(ref npz_path) = spec.output.npz {
            archive.write_npz(npz_path)?;
        }
        if !spec.plots.is_empty() {
            render_plots(&archive, &spec.plots)?;
            plot_paths = spec.plots.iter().map(|p| p.output.clone()).collect();
        }
    }

    let mut out_report = CaseRunReport {
        job_name: spec.job_name.clone(),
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
        n_frd_snapshots,
        excitation_freq_hz,
        npz_path: spec.output.npz.clone(),
        frd_path: spec.output.frd.clone(),
        csv_path: spec.output.csv_summary.clone(),
        plot_paths,
        report_path: spec.output.report.clone(),
        cgx_image_paths: Vec::new(),
    };

    if let Some(ref rep_path) = spec.output.report {
        let case_dir = path.parent().unwrap_or_else(|| Path::new("."));
        let inp_path = match &spec.input {
            CaseInput::CalculixFiles { inp, .. } => Some(inp.as_path()),
            CaseInput::MultiSolverJson { .. } => None,
        };
        let contact_nsets: Vec<String> = spec
            .contacts
            .iter()
            .filter_map(|c| c.nset.clone())
            .collect();
        let forcing_nsets: Vec<String> = spec
            .forcing
            .iter()
            .filter_map(|f| f.nset.clone())
            .collect();
        let plots_dir = spec
            .plots
            .first()
            .and_then(|p| p.output.parent().map(|d| d.to_path_buf()))
            .unwrap_or_else(|| case_dir.join("plots"));

        let frd_disp_ds = {
            let mid = (n_frd_snapshots / 2).max(1);
            if spec.output.include_forces {
                2 * mid - 1
            } else {
                mid
            }
        };
        let cgx_images = if let Some(ref fbd_spec) = spec.output.cgx_fbd {
            run_cgx_fbd_screenshots(
                case_dir,
                inp_path,
                spec.output.frd.as_deref(),
                frd_disp_ds,
                &contact_nsets,
                &forcing_nsets,
                fbd_spec,
                spec.output.cgx_bin.as_deref(),
                &plots_dir,
            )
        } else {
            Vec::new()
        };
        out_report.cgx_image_paths = cgx_images.iter().map(|(_, p)| p.clone()).collect();
        write_markdown_report(rep_path, &spec, &out_report, &cgx_images)?;
    }

    Ok(out_report)
}

/// Standalone post-processing: reads a `.npz` signal archive and renders all `[[plots]]` from `case_path`.
pub fn plot_case_file(npz_path: &Path, case_path: &Path) -> Result<Vec<PathBuf>, NossdyncError> {
    let archive = SignalArchive::read_npz(npz_path)?;
    let spec = load_case_file(case_path)?;
    render_plots(&archive, &spec.plots)?;
    Ok(spec.plots.into_iter().map(|p| p.output).collect())
}
