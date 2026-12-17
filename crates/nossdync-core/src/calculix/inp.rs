use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::error::NossdyncError;

/// CalculiX / Abaqus element types supported by the importer and `.frd` exporter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ElementType {
    C3D4,
    C3D10,
    C3D8,
    C3D8R,
    C3D8I,
    C3D20,
    C3D20R,
    C3D6,
    C3D15,
    S3,
    S4,
    S4R,
    S6,
    S8,
    S8R,
    B31,
    B32,
    T3D2,
    T3D3,
    CPS3,
    CPS4,
    CPS6,
    CPS8,
    CPE3,
    CPE4,
    CPE6,
    CPE8,
    Other(String),
}

impl ElementType {
    pub fn from_keyword(s: &str) -> Self {
        match s.trim().to_ascii_uppercase().as_str() {
            "C3D4" => Self::C3D4,
            "C3D10" => Self::C3D10,
            "C3D8" => Self::C3D8,
            "C3D8R" => Self::C3D8R,
            "C3D8I" => Self::C3D8I,
            "C3D20" => Self::C3D20,
            "C3D20R" => Self::C3D20R,
            "C3D6" => Self::C3D6,
            "C3D15" => Self::C3D15,
            "S3" => Self::S3,
            "S4" => Self::S4,
            "S4R" => Self::S4R,
            "S6" => Self::S6,
            "S8" => Self::S8,
            "S8R" => Self::S8R,
            "B31" => Self::B31,
            "B32" => Self::B32,
            "T3D2" => Self::T3D2,
            "T3D3" => Self::T3D3,
            "CPS3" => Self::CPS3,
            "CPS4" => Self::CPS4,
            "CPS6" => Self::CPS6,
            "CPS8" => Self::CPS8,
            "CPE3" => Self::CPE3,
            "CPE4" => Self::CPE4,
            "CPE6" => Self::CPE6,
            "CPE8" => Self::CPE8,
            other => Self::Other(other.to_string()),
        }
    }

    pub fn expected_nodes(&self) -> Option<usize> {
        match self {
            Self::B31 | Self::T3D2 => Some(2),
            Self::B32 | Self::T3D3 | Self::S3 | Self::CPS3 | Self::CPE3 => Some(3),
            Self::C3D4 | Self::S4 | Self::S4R | Self::CPS4 | Self::CPE4 => Some(4),
            Self::C3D6 | Self::S6 | Self::CPS6 | Self::CPE6 => Some(6),
            Self::C3D8 | Self::C3D8R | Self::C3D8I | Self::S8 | Self::S8R | Self::CPS8 | Self::CPE8 => {
                Some(8)
            }
            Self::C3D10 => Some(10),
            Self::C3D15 => Some(15),
            Self::C3D20 | Self::C3D20R => Some(20),
            Self::Other(_) => None,
        }
    }

    /// Returns the CalculiX `.frd` element type code (matching `CalculiX-GraphiX-GLFW`).
    pub fn frd_type_code(&self) -> Option<u8> {
        match self {
            Self::C3D8 | Self::C3D8R | Self::C3D8I => Some(1), // HE8
            Self::C3D6 => Some(2),                             // PE6
            Self::C3D4 => Some(3),                             // TE4
            Self::C3D20 | Self::C3D20R => Some(4),             // HE20
            Self::C3D15 => Some(5),                            // PE15
            Self::C3D10 => Some(6),                            // TE10
            Self::S3 | Self::CPS3 | Self::CPE3 => Some(7),     // TR3
            Self::S6 | Self::CPS6 | Self::CPE6 => Some(8),     // TR6
            Self::S4 | Self::S4R | Self::CPS4 | Self::CPE4 => Some(9), // QU4
            Self::S8 | Self::S8R | Self::CPS8 | Self::CPE8 => Some(10), // QU8
            Self::B31 | Self::T3D2 => Some(11),                // BE2
            Self::B32 | Self::T3D3 => Some(12),                // BE3
            Self::Other(_) => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Element {
    pub id: u64,
    pub elem_type: ElementType,
    pub nodes: Vec<u64>,
}

#[derive(Debug, Clone)]
pub enum Surface {
    Node(Vec<String>),
    Element(Vec<(String, String)>),
}

#[derive(Debug, Clone)]
pub struct BoundaryCondition {
    /// Node ID (as string) or node set name.
    pub target: String,
    /// First constrained DOF (1..=6).
    pub first_dof: u8,
    /// Last constrained DOF (1..=6).
    pub last_dof: u8,
    /// Prescribed value (0.0 for homogeneous Dirichlet).
    pub value: f64,
}

#[derive(Debug, Clone)]
pub struct Transform {
    pub nset: String,
    pub transform_type: String,
    pub coords: [f64; 6],
}

#[derive(Debug, Clone, Default)]
pub struct Material {
    pub name: String,
    pub elastic_modulus: Option<f64>,
    pub poissons_ratio: Option<f64>,
    pub density: Option<f64>,
}

/// Parsed CalculiX finite-element mesh and deck metadata (`.inp`, `.msh`, `.nam`).
#[derive(Debug, Clone, Default)]
pub struct CalculixMesh {
    pub nodes: BTreeMap<u64, [f64; 3]>,
    pub elements: BTreeMap<u64, Element>,
    pub nsets: BTreeMap<String, Vec<u64>>,
    pub elsets: BTreeMap<String, Vec<u64>>,
    pub surfaces: BTreeMap<String, Surface>,
    pub boundaries: Vec<BoundaryCondition>,
    pub transforms: Vec<Transform>,
    pub materials: BTreeMap<String, Material>,
}

impl CalculixMesh {
    /// Resolves a `*BOUNDARY` target (either an integer node ID or an `*NSET` name)
    /// into concrete node IDs.
    pub fn resolve_nset_or_node(&self, target: &str) -> Result<Vec<u64>, NossdyncError> {
        let key = target.trim().to_ascii_uppercase();
        if let Some(nodes) = self.nsets.get(&key) {
            return Ok(nodes.clone());
        }
        if let Ok(nid) = target.trim().parse::<u64>() {
            return Ok(vec![nid]);
        }
        Err(NossdyncError::MissingEntity(format!(
            "node or NSET '{target}' not found"
        )))
    }
}

#[derive(Debug, Clone)]
enum Section {
    None,
    Node { nset: Option<String> },
    Element { elem_type: ElementType, elset: Option<String> },
    Nset { name: String, generate: bool },
    Elset { name: String, generate: bool },
    Surface { name: String, is_node: bool },
    Boundary,
    Transform { nset: String, transform_type: String },
    Material,
    Elastic { material: String },
    Density { material: String },
}

fn parse_keyword_line(line: &str) -> (String, BTreeMap<String, String>) {
    let mut parts = line.trim_start_matches('*').split(',');
    let kw = parts
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_uppercase();
    let mut params = BTreeMap::new();
    for p in parts {
        let p = p.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((k, v)) = p.split_once('=') {
            params.insert(k.trim().to_ascii_uppercase(), v.trim().to_string());
        } else {
            params.insert(p.to_ascii_uppercase(), String::new());
        }
    }
    (kw, params)
}

fn parse_f64_token(tok: &str, file: &str, line: usize) -> Result<f64, NossdyncError> {
    let normalized = tok.trim().replace(['D', 'd'], "E");
    normalized.parse::<f64>().map_err(|_| NossdyncError::ParseError {
        file: file.to_string(),
        line,
        message: format!("invalid float '{tok}'"),
    })
}

fn parse_u64_token(tok: &str, file: &str, line: usize) -> Result<u64, NossdyncError> {
    tok.trim().parse::<u64>().map_err(|_| NossdyncError::ParseError {
        file: file.to_string(),
        line,
        message: format!("invalid integer '{tok}'"),
    })
}

/// Parses a CalculiX `.inp`, `.msh`, or `.nam` string without resolving `*INCLUDE` files.
pub fn parse_inp_str(content: &str) -> Result<CalculixMesh, NossdyncError> {
    let mut mesh = CalculixMesh::default();
    parse_inp_into(content, "<memory>", None, &mut mesh, 0)?;
    Ok(mesh)
}

/// Parses a CalculiX `.inp`, `.msh`, or `.nam` file, resolving `*INCLUDE` directives recursively.
pub fn parse_inp_file(path: &Path) -> Result<CalculixMesh, NossdyncError> {
    let mut mesh = CalculixMesh::default();
    let content = fs::read_to_string(path)?;
    let file_label = path.display().to_string();
    parse_inp_into(&content, &file_label, path.parent(), &mut mesh, 0)?;
    Ok(mesh)
}

fn parse_inp_into(
    content: &str,
    file_label: &str,
    base_dir: Option<&Path>,
    mesh: &mut CalculixMesh,
    depth: usize,
) -> Result<(), NossdyncError> {
    if depth > 16 {
        return Err(NossdyncError::ParseError {
            file: file_label.to_string(),
            line: 0,
            message: "*INCLUDE recursion depth exceeded 16".to_string(),
        });
    }

    let mut section = Section::None;
    let mut active_material: Option<String> = None;
    let mut pending_elem: Option<(u64, ElementType, Option<String>, Vec<u64>)> = None;

    let flush_pending_elem =
        |pending: &mut Option<(u64, ElementType, Option<String>, Vec<u64>)>,
         mesh: &mut CalculixMesh| {
            if let Some((id, elem_type, elset, nodes)) = pending.take() {
                if let Some(name) = elset {
                    mesh.elsets.entry(name).or_default().push(id);
                }
                mesh.elements.insert(
                    id,
                    Element {
                        id,
                        elem_type,
                        nodes,
                    },
                );
            }
        };

    for (idx, raw_line) in content.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with("**") {
            continue;
        }

        if trimmed.starts_with('*') {
            flush_pending_elem(&mut pending_elem, mesh);
            let (kw, params) = parse_keyword_line(trimmed);

            if kw == "INCLUDE" {
                let input_path = params.get("INPUT").ok_or_else(|| NossdyncError::ParseError {
                    file: file_label.to_string(),
                    line: line_no,
                    message: "*INCLUDE missing INPUT= parameter".to_string(),
                })?;
                let resolved = match base_dir {
                    Some(dir) => dir.join(input_path),
                    None => Path::new(input_path).to_path_buf(),
                };
                let inc_content = fs::read_to_string(&resolved)?;
                parse_inp_into(
                    &inc_content,
                    &resolved.display().to_string(),
                    resolved.parent(),
                    mesh,
                    depth + 1,
                )?;
                section = Section::None;
                continue;
            }

            section = match kw.as_str() {
                "NODE" => Section::Node {
                    nset: params.get("NSET").map(|s| s.to_ascii_uppercase()),
                },
                "ELEMENT" => {
                    let type_str = params.get("TYPE").ok_or_else(|| NossdyncError::ParseError {
                        file: file_label.to_string(),
                        line: line_no,
                        message: "*ELEMENT missing TYPE= parameter".to_string(),
                    })?;
                    Section::Element {
                        elem_type: ElementType::from_keyword(type_str),
                        elset: params.get("ELSET").map(|s| s.to_ascii_uppercase()),
                    }
                }
                "NSET" => {
                    let name = params
                        .get("NSET")
                        .ok_or_else(|| NossdyncError::ParseError {
                            file: file_label.to_string(),
                            line: line_no,
                            message: "*NSET missing NSET= parameter".to_string(),
                        })?
                        .to_ascii_uppercase();
                    Section::Nset {
                        name,
                        generate: params.contains_key("GENERATE"),
                    }
                }
                "ELSET" => {
                    let name = params
                        .get("ELSET")
                        .ok_or_else(|| NossdyncError::ParseError {
                            file: file_label.to_string(),
                            line: line_no,
                            message: "*ELSET missing ELSET= parameter".to_string(),
                        })?
                        .to_ascii_uppercase();
                    Section::Elset {
                        name,
                        generate: params.contains_key("GENERATE"),
                    }
                }
                "SURFACE" => {
                    let name = params
                        .get("NAME")
                        .ok_or_else(|| NossdyncError::ParseError {
                            file: file_label.to_string(),
                            line: line_no,
                            message: "*SURFACE missing NAME= parameter".to_string(),
                        })?
                        .to_ascii_uppercase();
                    let is_node = params
                        .get("TYPE")
                        .map(|t| t.eq_ignore_ascii_case("NODE"))
                        .unwrap_or(false);
                    Section::Surface { name, is_node }
                }
                "BOUNDARY" => Section::Boundary,
                "TRANSFORM" => {
                    let nset = params
                        .get("NSET")
                        .unwrap_or(&String::new())
                        .to_ascii_uppercase();
                    let ttype = params
                        .get("TYPE")
                        .cloned()
                        .unwrap_or_else(|| "R".to_string());
                    Section::Transform {
                        nset,
                        transform_type: ttype,
                    }
                }
                "MATERIAL" => {
                    let name = params
                        .get("NAME")
                        .ok_or_else(|| NossdyncError::ParseError {
                            file: file_label.to_string(),
                            line: line_no,
                            message: "*MATERIAL missing NAME= parameter".to_string(),
                        })?
                        .to_ascii_uppercase();
                    active_material = Some(name.clone());
                    mesh.materials
                        .entry(name.clone())
                        .or_insert_with(|| Material {
                            name,
                            ..Default::default()
                        });
                    Section::Material
                }
                "ELASTIC" => match &active_material {
                    Some(mat) => Section::Elastic {
                        material: mat.clone(),
                    },
                    None => Section::None,
                },
                "DENSITY" => match &active_material {
                    Some(mat) => Section::Density {
                        material: mat.clone(),
                    },
                    None => Section::None,
                },
                _ => Section::None,
            };
            continue;
        }

        // Data line processing.
        let tokens: Vec<&str> = trimmed
            .split(',')
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect();
        if tokens.is_empty() {
            continue;
        }

        match &section {
            Section::None | Section::Material => {}
            Section::Node { nset } => {
                if tokens.len() < 3 {
                    return Err(NossdyncError::ParseError {
                        file: file_label.to_string(),
                        line: line_no,
                        message: "expected at least node ID and x, y coordinates".to_string(),
                    });
                }
                let nid = parse_u64_token(tokens[0], file_label, line_no)?;
                let x = parse_f64_token(tokens[1], file_label, line_no)?;
                let y = parse_f64_token(tokens[2], file_label, line_no)?;
                let z = if tokens.len() >= 4 {
                    parse_f64_token(tokens[3], file_label, line_no)?
                } else {
                    0.0
                };
                mesh.nodes.insert(nid, [x, y, z]);
                if let Some(name) = nset {
                    mesh.nsets.entry(name.clone()).or_default().push(nid);
                }
            }
            Section::Element { elem_type, elset } => {
                if let Some((eid, ref etype, ref eset, ref mut nodes)) = pending_elem {
                    for tok in &tokens {
                        nodes.push(parse_u64_token(tok, file_label, line_no)?);
                    }
                    if let Some(expected) = etype.expected_nodes() {
                        if nodes.len() >= expected {
                            let finished = pending_elem.take().unwrap();
                            if let Some(name) = finished.2 {
                                mesh.elsets.entry(name).or_default().push(finished.0);
                            }
                            mesh.elements.insert(
                                eid,
                                Element {
                                    id: eid,
                                    elem_type: finished.1,
                                    nodes: finished.3,
                                },
                            );
                        }
                    } else {
                        let _ = eset;
                    }
                } else {
                    let eid = parse_u64_token(tokens[0], file_label, line_no)?;
                    let mut nodes = Vec::with_capacity(tokens.len() - 1);
                    for tok in &tokens[1..] {
                        nodes.push(parse_u64_token(tok, file_label, line_no)?);
                    }
                    let done = match elem_type.expected_nodes() {
                        Some(expected) => nodes.len() >= expected,
                        None => true,
                    };
                    if done {
                        if let Some(name) = elset {
                            mesh.elsets.entry(name.clone()).or_default().push(eid);
                        }
                        mesh.elements.insert(
                            eid,
                            Element {
                                id: eid,
                                elem_type: elem_type.clone(),
                                nodes,
                            },
                        );
                    } else {
                        pending_elem = Some((eid, elem_type.clone(), elset.clone(), nodes));
                    }
                }
            }
            Section::Nset { name, generate } => {
                let entry = mesh.nsets.entry(name.clone()).or_default();
                if *generate {
                    if tokens.len() < 2 {
                        return Err(NossdyncError::ParseError {
                            file: file_label.to_string(),
                            line: line_no,
                            message: "*NSET, GENERATE requires start, stop[, step]".to_string(),
                        });
                    }
                    let start = parse_u64_token(tokens[0], file_label, line_no)?;
                    let stop = parse_u64_token(tokens[1], file_label, line_no)?;
                    let step = if tokens.len() >= 3 {
                        parse_u64_token(tokens[2], file_label, line_no)?.max(1)
                    } else {
                        1
                    };
                    let mut cur = start;
                    while cur <= stop {
                        entry.push(cur);
                        cur = cur.saturating_add(step);
                    }
                } else {
                    for tok in &tokens {
                        entry.push(parse_u64_token(tok, file_label, line_no)?);
                    }
                }
            }
            Section::Elset { name, generate } => {
                let entry = mesh.elsets.entry(name.clone()).or_default();
                if *generate {
                    if tokens.len() < 2 {
                        return Err(NossdyncError::ParseError {
                            file: file_label.to_string(),
                            line: line_no,
                            message: "*ELSET, GENERATE requires start, stop[, step]".to_string(),
                        });
                    }
                    let start = parse_u64_token(tokens[0], file_label, line_no)?;
                    let stop = parse_u64_token(tokens[1], file_label, line_no)?;
                    let step = if tokens.len() >= 3 {
                        parse_u64_token(tokens[2], file_label, line_no)?.max(1)
                    } else {
                        1
                    };
                    let mut cur = start;
                    while cur <= stop {
                        entry.push(cur);
                        cur = cur.saturating_add(step);
                    }
                } else {
                    for tok in &tokens {
                        entry.push(parse_u64_token(tok, file_label, line_no)?);
                    }
                }
            }
            Section::Surface { name, is_node } => {
                if *is_node {
                    let surf = mesh
                        .surfaces
                        .entry(name.clone())
                        .or_insert_with(|| Surface::Node(Vec::new()));
                    if let Surface::Node(items) = surf {
                        for tok in &tokens {
                            items.push((*tok).to_string());
                        }
                    }
                } else if tokens.len() >= 2 {
                    let surf = mesh
                        .surfaces
                        .entry(name.clone())
                        .or_insert_with(|| Surface::Element(Vec::new()));
                    if let Surface::Element(items) = surf {
                        items.push((tokens[0].to_string(), tokens[1].to_string()));
                    }
                }
            }
            Section::Boundary => {
                if tokens.len() < 2 {
                    continue;
                }
                let target = tokens[0].to_string();
                let first_dof = parse_u64_token(tokens[1], file_label, line_no)? as u8;
                let last_dof = if tokens.len() >= 3 && !tokens[2].is_empty() {
                    parse_u64_token(tokens[2], file_label, line_no)? as u8
                } else {
                    first_dof
                };
                let value = if tokens.len() >= 4 {
                    parse_f64_token(tokens[3], file_label, line_no)?
                } else {
                    0.0
                };
                mesh.boundaries.push(BoundaryCondition {
                    target,
                    first_dof,
                    last_dof,
                    value,
                });
            }
            Section::Transform {
                nset,
                transform_type,
            } => {
                if tokens.len() >= 6 {
                    let mut coords = [0.0; 6];
                    for (i, tok) in tokens.iter().take(6).enumerate() {
                        coords[i] = parse_f64_token(tok, file_label, line_no)?;
                    }
                    mesh.transforms.push(Transform {
                        nset: nset.clone(),
                        transform_type: transform_type.clone(),
                        coords,
                    });
                }
            }
            Section::Elastic { material } => {
                if tokens.len() >= 2 {
                    let e = parse_f64_token(tokens[0], file_label, line_no)?;
                    let nu = parse_f64_token(tokens[1], file_label, line_no)?;
                    if let Some(mat) = mesh.materials.get_mut(material) {
                        mat.elastic_modulus = Some(e);
                        mat.poissons_ratio = Some(nu);
                    }
                }
            }
            Section::Density { material } => {
                if !tokens.is_empty() {
                    let rho = parse_f64_token(tokens[0], file_label, line_no)?;
                    if let Some(mat) = mesh.materials.get_mut(material) {
                        mat.density = Some(rho);
                    }
                }
            }
        }
    }

    flush_pending_elem(&mut pending_elem, mesh);
    Ok(())
}
