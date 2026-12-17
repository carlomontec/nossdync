use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use nalgebra::DVector;

use crate::calculix::inp::{CalculixMesh, ElementType};
use crate::calculix::matrix::DofMap;
use crate::cms::CmsRom;
use crate::error::NossdyncError;
use crate::integrator::SimulationResult;

/// Formats a floating-point number into CalculiX's exact 12-character Fortran scientific notation
/// (e.g. ` 1.23456E+00` or `-1.23456E-03`).
pub fn fmt_frd_f64(v: f64) -> String {
    if !v.is_finite() || v == 0.0 || v.abs() < 1e-99 {
        return " 0.00000E+00".to_string();
    }
    let sign = if v.is_sign_negative() { '-' } else { ' ' };
    let sci = format!("{:.5E}", v.abs());
    if let Some((mant, exp_str)) = sci.split_once('E') {
        let exp: i32 = exp_str.parse().unwrap_or(0).clamp(-99, 99);
        let exp_sign = if exp < 0 { '-' } else { '+' };
        format!("{sign}{mant}E{exp_sign}{:02}", exp.abs())
    } else {
        " 0.00000E+00".to_string()
    }
}

/// Configuration for `.frd` result export compatible with `CalculiX-GraphiX-GLFW`.
#[derive(Debug, Clone)]
pub struct FrdExportConfig {
    pub job_name: String,
    pub include_forces: bool,
    pub include_velocities: bool,
}

impl Default for FrdExportConfig {
    fn default() -> Self {
        Self {
            job_name: "nossdync".to_string(),
            include_forces: true,
            include_velocities: false,
        }
    }
}

/// A single full-order time step to export to `.frd`.
#[derive(Debug, Clone)]
pub struct FrdTimeStep {
    pub time: f64,
    pub displacements: DVector<f64>,
    pub contact_forces: Option<DVector<f64>>,
    pub velocities: Option<DVector<f64>>,
}

/// Remaps `.inp` node ordering to `.frd` node ordering for quadratic 3D elements (`HE20`, `PE15`).
fn remap_inp_to_frd_nodes(elem_type: &ElementType, nodes: &[u64]) -> Vec<u64> {
    match elem_type {
        ElementType::C3D20 | ElementType::C3D20R if nodes.len() == 20 => {
            // CalculiX .inp: 0..8 corners, 8..12 bottom edges, 12..16 top edges, 16..20 vertical edges
            // CalculiX .frd HE20: 0..8 corners, 8..12 bottom edges, 12..16 vertical edges, 16..20 top edges
            let mut out = Vec::with_capacity(20);
            out.extend_from_slice(&nodes[0..12]);
            out.extend_from_slice(&nodes[16..20]);
            out.extend_from_slice(&nodes[12..16]);
            out
        }
        ElementType::C3D15 if nodes.len() == 15 => {
            // CalculiX .inp: 0..6 corners, 6..9 bottom edges, 9..12 top edges, 12..15 vertical edges
            // CalculiX .frd PE15: 0..6 corners, 6..9 bottom edges, 9..12 vertical edges, 12..15 top edges
            let mut out = Vec::with_capacity(15);
            out.extend_from_slice(&nodes[0..9]);
            out.extend_from_slice(&nodes[12..15]);
            out.extend_from_slice(&nodes[9..12]);
            out
        }
        _ => nodes.to_vec(),
    }
}

fn nodal_vec3(vec: &DVector<f64>, dof_map: &DofMap, node_id: u64) -> [f64; 3] {
    let mut out = [0.0; 3];
    for dir in 0..3 {
        if let Some(idx) = dof_map.get_index(node_id, (dir + 1) as u8) {
            if idx < vec.len() {
                out[dir] = vec[idx];
            }
        }
    }
    out
}

fn write_nodal_vector_block<W: Write>(
    writer: &mut W,
    mesh: &CalculixMesh,
    dof_map: &DofMap,
    step_num: usize,
    time: f64,
    block_name: &str,
    comp_prefix: char,
    data: &DVector<f64>,
) -> Result<(), NossdyncError> {
    let n_nodes = mesh.nodes.len();
    writeln!(
        writer,
        "  100CL  {:>4}{}          {:>12}                     0    1",
        step_num,
        fmt_frd_f64(time),
        n_nodes
    )?;
    writeln!(writer, " -4  {:<8}    4    1", block_name)?;
    writeln!(writer, " -5  {}1          4    2    1    0", comp_prefix)?;
    writeln!(writer, " -5  {}2          4    2    2    0", comp_prefix)?;
    writeln!(writer, " -5  {}3          4    2    3    0", comp_prefix)?;
    writeln!(writer, " -5  ALL         4    2    0    0    1ALL")?;

    for &nid in mesh.nodes.keys() {
        let [v1, v2, v3] = nodal_vec3(data, dof_map, nid);
        writeln!(
            writer,
            " -1{:>10}{}{}{}",
            nid,
            fmt_frd_f64(v1),
            fmt_frd_f64(v2),
            fmt_frd_f64(v3),
        )?;
    }
    writeln!(writer, " -3")?;
    Ok(())
}

/// Writes mesh and time-step results in CalculiX `.frd` ASCII format.
pub fn write_frd<W: Write>(
    writer: &mut W,
    mesh: &CalculixMesh,
    dof_map: &DofMap,
    steps: &[FrdTimeStep],
    config: &FrdExportConfig,
) -> Result<(), NossdyncError> {
    writeln!(writer, "    1C{}", config.job_name)?;
    writeln!(writer, "    1UDATE              2026-12-17")?;

    // 2C: Nodal coordinates
    writeln!(
        writer,
        "    2C                  {:>12}                                     1",
        mesh.nodes.len()
    )?;
    for (&nid, &[x, y, z]) in &mesh.nodes {
        writeln!(
            writer,
            " -1{:>10}{}{}{}",
            nid,
            fmt_frd_f64(x),
            fmt_frd_f64(y),
            fmt_frd_f64(z)
        )?;
    }
    writeln!(writer, " -3")?;

    // 3C: Elements
    let exportable_elems: Vec<_> = mesh
        .elements
        .values()
        .filter_map(|e| e.elem_type.frd_type_code().map(|code| (e, code)))
        .collect();
    writeln!(
        writer,
        "    3C                  {:>12}                                     1",
        exportable_elems.len()
    )?;
    for (elem, code) in exportable_elems {
        writeln!(writer, " -1{:>10}{:>5}    0    1", elem.id, code)?;
        let ordered = remap_inp_to_frd_nodes(&elem.elem_type, &elem.nodes);
        for chunk in ordered.chunks(10) {
            write!(writer, " -2")?;
            for &nid in chunk {
                write!(writer, "{:>10}", nid)?;
            }
            writeln!(writer)?;
        }
    }
    writeln!(writer, " -3")?;

    // 100CL: Time-step result blocks
    for (idx, step) in steps.iter().enumerate() {
        let step_num = idx + 1;
        write_nodal_vector_block(
            writer,
            mesh,
            dof_map,
            step_num,
            step.time,
            "DISP",
            'D',
            &step.displacements,
        )?;

        if config.include_forces {
            if let Some(ref forces) = step.contact_forces {
                write_nodal_vector_block(
                    writer,
                    mesh,
                    dof_map,
                    step_num,
                    step.time,
                    "FORC",
                    'F',
                    forces,
                )?;
            }
        }

        if config.include_velocities {
            if let Some(ref velos) = step.velocities {
                write_nodal_vector_block(
                    writer,
                    mesh,
                    dof_map,
                    step_num,
                    step.time,
                    "VELO",
                    'V',
                    velos,
                )?;
            }
        }
    }

    writeln!(writer, "    9999")?;
    writer.flush()?;
    Ok(())
}

/// Writes `.frd` output to a file path.
pub fn write_frd_file(
    path: &Path,
    mesh: &CalculixMesh,
    dof_map: &DofMap,
    steps: &[FrdTimeStep],
    config: &FrdExportConfig,
) -> Result<(), NossdyncError> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    write_frd(&mut writer, mesh, dof_map, steps, config)
}

/// Expands a `SimulationResult` from `integrate_leapfrog` using `CmsRom` and writes `.frd`.
pub fn write_simulation_frd<W: Write>(
    writer: &mut W,
    mesh: &CalculixMesh,
    dof_map: &DofMap,
    rom: &CmsRom,
    result: &SimulationResult,
    config: &FrdExportConfig,
) -> Result<(), NossdyncError> {
    if dof_map.len() != rom.n_full_dofs {
        return Err(NossdyncError::DimensionMismatch(format!(
            "dof_map has {} DOFs, expected {} to match CmsRom",
            dof_map.len(),
            rom.n_full_dofs
        )));
    }
    let mut steps = Vec::with_capacity(result.time.len());
    for (s, &t) in result.time.iter().enumerate() {
        let displacements = rom.expand_state(&result.q_i[s], &result.q_b[s])?;
        let contact_forces = if config.include_forces {
            Some(rom.expand_contact_forces(&result.lambda[s])?)
        } else {
            None
        };
        let velocities = if config.include_velocities {
            let zero_b = DVector::zeros(rom.boundary_dofs.len());
            Some(rom.expand_state(&result.u_i[s], &zero_b)?)
        } else {
            None
        };
        steps.push(FrdTimeStep {
            time: t,
            displacements,
            contact_forces,
            velocities,
        });
    }
    write_frd(writer, mesh, dof_map, &steps, config)
}

/// Expands a `SimulationResult` using `CmsRom` and writes `.frd` to a file path.
pub fn write_simulation_frd_file(
    path: &Path,
    mesh: &CalculixMesh,
    dof_map: &DofMap,
    rom: &CmsRom,
    result: &SimulationResult,
    config: &FrdExportConfig,
) -> Result<(), NossdyncError> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    write_simulation_frd(&mut writer, mesh, dof_map, rom, result, config)
}
