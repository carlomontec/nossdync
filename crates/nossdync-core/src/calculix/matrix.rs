use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::error::NossdyncError;
use crate::sparse::{CooMatrix, CscMatrix};

/// Identifier for a nodal degree of freedom (`node` ID and 1-based `dof` in `1..=6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DofId {
    pub node: u64,
    pub dof: u8,
}

/// Bidirectional mapping between CalculiX `(node, dof)` pairs and 0-based matrix indices.
#[derive(Debug, Clone, Default)]
pub struct DofMap {
    pub dofs: Vec<DofId>,
    index_of: HashMap<DofId, usize>,
}

impl DofMap {
    pub fn from_dofs(dofs: Vec<DofId>) -> Self {
        let mut index_of = HashMap::with_capacity(dofs.len());
        for (idx, &id) in dofs.iter().enumerate() {
            index_of.insert(id, idx);
        }
        Self { dofs, index_of }
    }

    pub fn len(&self) -> usize {
        self.dofs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.dofs.is_empty()
    }

    #[inline]
    pub fn get_index(&self, node: u64, dof: u8) -> Option<usize> {
        self.index_of.get(&DofId { node, dof }).copied()
    }

    /// Returns the 0-based matrix indices `[ix, iy, iz]` for translational DOFs `1, 2, 3` of `node`.
    pub fn node_translation_dofs(&self, node: u64) -> Option<[usize; 3]> {
        Some([
            self.get_index(node, 1)?,
            self.get_index(node, 2)?,
            self.get_index(node, 3)?,
        ])
    }
}

fn parse_node_dot_dof(tok: &str, file: &str, line: usize) -> Result<DofId, NossdyncError> {
    let (n_str, d_str) = tok
        .trim()
        .split_once('.')
        .ok_or_else(|| NossdyncError::ParseError {
            file: file.to_string(),
            line,
            message: format!("expected 'node.dof' token, got '{tok}'"),
        })?;
    let node = n_str.parse::<u64>().map_err(|_| NossdyncError::ParseError {
        file: file.to_string(),
        line,
        message: format!("invalid node ID in '{tok}'"),
    })?;
    let dof = d_str.parse::<u8>().map_err(|_| NossdyncError::ParseError {
        file: file.to_string(),
        line,
        message: format!("invalid DOF index in '{tok}'"),
    })?;
    Ok(DofId { node, dof })
}

fn parse_fortran_f64(tok: &str, file: &str, line: usize) -> Result<f64, NossdyncError> {
    let normalized = tok.trim().replace(['D', 'd'], "E");
    normalized.parse::<f64>().map_err(|_| NossdyncError::ParseError {
        file: file.to_string(),
        line,
        message: format!("invalid float '{tok}'"),
    })
}

/// Parses a CalculiX `.dof` string.
///
/// Supports:
/// - `node.dof` tokens separated by whitespace or commas (standard CalculiX `.dof` output)
/// - `idx node dof` (3 integers per line)
/// - `node dof` (2 integers per line)
pub fn parse_dof_str(content: &str) -> Result<DofMap, NossdyncError> {
    parse_dof_str_with_label(content, "<memory>")
}

pub fn parse_dof_file(path: &Path) -> Result<DofMap, NossdyncError> {
    let content = fs::read_to_string(path)?;
    parse_dof_str_with_label(&content, &path.display().to_string())
}

fn parse_dof_str_with_label(content: &str, file: &str) -> Result<DofMap, NossdyncError> {
    let mut dofs = Vec::new();
    for (idx, raw_line) in content.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("**") {
            continue;
        }
        let tokens: Vec<&str> = trimmed
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|s| !s.is_empty())
            .collect();
        if tokens.is_empty() {
            continue;
        }
        if tokens.iter().all(|t| t.contains('.')) {
            for tok in tokens {
                dofs.push(parse_node_dot_dof(tok, file, line_no)?);
            }
        } else if tokens.len() == 3 {
            let node = tokens[1].parse::<u64>().map_err(|_| NossdyncError::ParseError {
                file: file.to_string(),
                line: line_no,
                message: format!("invalid node ID '{}'", tokens[1]),
            })?;
            let dof = tokens[2].parse::<u8>().map_err(|_| NossdyncError::ParseError {
                file: file.to_string(),
                line: line_no,
                message: format!("invalid DOF '{}'", tokens[2]),
            })?;
            dofs.push(DofId { node, dof });
        } else if tokens.len() == 2 {
            let node = tokens[0].parse::<u64>().map_err(|_| NossdyncError::ParseError {
                file: file.to_string(),
                line: line_no,
                message: format!("invalid node ID '{}'", tokens[0]),
            })?;
            let dof = tokens[1].parse::<u8>().map_err(|_| NossdyncError::ParseError {
                file: file.to_string(),
                line: line_no,
                message: format!("invalid DOF '{}'", tokens[1]),
            })?;
            dofs.push(DofId { node, dof });
        } else {
            return Err(NossdyncError::ParseError {
                file: file.to_string(),
                line: line_no,
                message: format!("unrecognized .dof line format: '{trimmed}'"),
            });
        }
    }
    Ok(DofMap::from_dofs(dofs))
}

/// Parses a CalculiX `.sti` or `.mas` sparse matrix string into a symmetric `CscMatrix`.
///
/// Supports:
/// - CalculiX `node1.dir1, node2.dir2, val` format (requires `dof_map`)
/// - 1-based integer `row col val` COO format (including MatrixMarket `%%MatrixMarket`)
/// - Fortran `D`/`d` scientific notation exponents
/// - Automatic mirroring when only lower (`r >= c`) or upper (`r <= c`) triangle is present
pub fn parse_matrix_str(
    content: &str,
    dof_map: Option<&DofMap>,
) -> Result<CscMatrix, NossdyncError> {
    parse_matrix_lines(content.lines().map(Ok), dof_map, "<memory>")
}

pub fn parse_matrix_file(
    path: &Path,
    dof_map: Option<&DofMap>,
) -> Result<CscMatrix, NossdyncError> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let label = path.display().to_string();
    parse_matrix_lines(reader.lines(), dof_map, &label)
}

fn parse_matrix_lines<'a, I, S>(
    lines: I,
    dof_map: Option<&DofMap>,
    file: &str,
) -> Result<CscMatrix, NossdyncError>
where
    I: Iterator<Item = std::io::Result<S>>,
    S: AsRef<str>,
{
    let mut is_mm = false;
    let mut mm_symmetric = false;
    let mut mm_header_read = false;
    let mut declared_dim: Option<usize> = dof_map.map(|d| d.len());

    let mut raw_entries: Vec<(usize, usize, f64)> = Vec::new();
    let mut max_idx = 0usize;
    let mut has_upper = false;
    let mut has_lower = false;

    for (idx, line_res) in lines.enumerate() {
        let line_no = idx + 1;
        let raw_line = line_res?;
        let trimmed = raw_line.as_ref().trim();
        if trimmed.is_empty() || trimmed.starts_with("**") {
            continue;
        }
        if trimmed.starts_with("%%MatrixMarket") {
            is_mm = true;
            mm_symmetric = trimmed.to_ascii_lowercase().contains("symmetric");
            continue;
        }
        if trimmed.starts_with('%') || trimmed.starts_with('#') || trimmed.starts_with('*') {
            continue;
        }

        let tokens: Vec<&str> = trimmed
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|s| !s.is_empty())
            .collect();

        if is_mm && !mm_header_read {
            if tokens.len() >= 3 {
                let nrows = tokens[0].parse::<usize>().map_err(|_| NossdyncError::ParseError {
                    file: file.to_string(),
                    line: line_no,
                    message: "invalid MatrixMarket row count".to_string(),
                })?;
                declared_dim = Some(nrows);
                mm_header_read = true;
                continue;
            }
        }

        if tokens.len() < 3 {
            return Err(NossdyncError::ParseError {
                file: file.to_string(),
                line: line_no,
                message: format!("expected 3 tokens (row, col, value), got '{}'", trimmed),
            });
        }

        let (r, c) = if tokens[0].contains('.') && tokens[1].contains('.') {
            let map = dof_map.ok_or_else(|| {
                NossdyncError::MissingEntity(
                    "DofMap is required to parse node.dof matrix entries".to_string(),
                )
            })?;
            let d1 = parse_node_dot_dof(tokens[0], file, line_no)?;
            let d2 = parse_node_dot_dof(tokens[1], file, line_no)?;
            let r = map.get_index(d1.node, d1.dof).ok_or_else(|| {
                NossdyncError::MissingEntity(format!("DOF {}.{} not in DofMap", d1.node, d1.dof))
            })?;
            let c = map.get_index(d2.node, d2.dof).ok_or_else(|| {
                NossdyncError::MissingEntity(format!("DOF {}.{} not in DofMap", d2.node, d2.dof))
            })?;
            (r, c)
        } else {
            let r1 = tokens[0].parse::<usize>().map_err(|_| NossdyncError::ParseError {
                file: file.to_string(),
                line: line_no,
                message: format!("invalid row index '{}'", tokens[0]),
            })?;
            let c1 = tokens[1].parse::<usize>().map_err(|_| NossdyncError::ParseError {
                file: file.to_string(),
                line: line_no,
                message: format!("invalid col index '{}'", tokens[1]),
            })?;
            if r1 == 0 || c1 == 0 {
                return Err(NossdyncError::ParseError {
                    file: file.to_string(),
                    line: line_no,
                    message: "expected 1-based matrix indices".to_string(),
                });
            }
            (r1 - 1, c1 - 1)
        };

        let val = parse_fortran_f64(tokens[2], file, line_no)?;
        if r < c {
            has_upper = true;
        } else if r > c {
            has_lower = true;
        }
        max_idx = max_idx.max(r + 1).max(c + 1);
        raw_entries.push((r, c, val));
    }

    let dim = declared_dim.unwrap_or(max_idx).max(max_idx);
    let mirror = mm_symmetric || (has_lower ^ has_upper);

    let mut coo = CooMatrix::with_capacity(
        dim,
        dim,
        if mirror {
            raw_entries.len() * 2
        } else {
            raw_entries.len()
        },
    );
    for (r, c, v) in raw_entries {
        coo.push(r, c, v);
        if mirror && r != c {
            coo.push(c, r, v);
        }
    }

    coo.to_csc()
}
