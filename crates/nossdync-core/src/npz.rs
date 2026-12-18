use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use nalgebra::DMatrix;

use crate::calculix::json::{parse_json_str, JsonValue};
use crate::error::NossdyncError;

/// Time-history displacement and velocity for a named monitor node set.
#[derive(Debug, Clone)]
pub struct MonitorSeries {
    pub node_ids: Vec<u64>,
    /// Row-major `(n_frames, 3 * node_ids.len())` global Cartesian displacements `[ux, uy, uz, ...]`.
    pub disp: DMatrix<f64>,
    /// Row-major `(n_frames, 3 * node_ids.len())` global Cartesian velocities `[vx, vy, vz, ...]`.
    pub vel: DMatrix<f64>,
}

/// Binary time-history archive exported as `.npz` (NumPy ZIP archive of `.npy` `<f8` arrays).
#[derive(Debug, Clone)]
pub struct SignalArchive {
    pub time: Vec<f64>,
    /// Primary excitation frequency in Hz (if harmonic forcing is active).
    pub excitation_freq_hz: Option<f64>,
    /// `[KE, PE, Total]` per frame.
    pub energy: Vec<[f64; 3]>,
    pub contact_nodes: Vec<u64>,
    /// `(n_frames, 3 * n_contacts)` local contact displacements `[q_n, q_t1, q_t2, ...]`.
    pub contact_q_b: DMatrix<f64>,
    /// `(n_frames, n_contacts)` total normal gaps `q_n + g_imp_n`.
    pub contact_gap_n: DMatrix<f64>,
    /// `(n_frames, 3 * n_contacts)` local contact forces `[lambda_n, lambda_t1, lambda_t2, ...]`.
    pub contact_lambda: DMatrix<f64>,
    pub monitors: BTreeMap<String, MonitorSeries>,
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn encode_npy_f64(shape: &[usize], row_major_data: &[f64]) -> Vec<u8> {
    let shape_str = match shape.len() {
        1 => format!("({},)", shape[0]),
        2 => format!("({}, {})", shape[0], shape[1]),
        _ => unreachable!("only 1D/2D arrays supported"),
    };
    let dict_base = format!("{{'descr': '<f8', 'fortran_order': False, 'shape': {shape_str}, }}");
    let unpadded = 10 + dict_base.len() + 1;
    let pad = (64 - (unpadded % 64)) % 64;
    let header_len = dict_base.len() + pad + 1;

    let mut out = Vec::with_capacity(10 + header_len + row_major_data.len() * 8);
    out.extend_from_slice(b"\x93NUMPY");
    out.push(1);
    out.push(0);
    out.extend_from_slice(&(header_len as u16).to_le_bytes());
    out.extend_from_slice(dict_base.as_bytes());
    for _ in 0..pad {
        out.push(b' ');
    }
    out.push(b'\n');
    for &v in row_major_data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn dmatrix_to_row_major(m: &DMatrix<f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for r in 0..m.nrows() {
        for c in 0..m.ncols() {
            out.push(m[(r, c)]);
        }
    }
    out
}

fn decode_npy_f64(bytes: &[u8]) -> Result<(Vec<usize>, Vec<f64>), NossdyncError> {
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return Err(NossdyncError::ParseError {
            file: "<npz>".to_string(),
            line: 0,
            message: "invalid .npy magic header".to_string(),
        });
    }
    let major = bytes[6];
    let (header_len, data_start) = if major == 1 {
        let hl = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        (hl, 10 + hl)
    } else if major == 2 && bytes.len() >= 12 {
        let hl = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        (hl, 12 + hl)
    } else {
        return Err(NossdyncError::ParseError {
            file: "<npz>".to_string(),
            line: 0,
            message: format!("unsupported .npy version {major}"),
        });
    };

    if bytes.len() < data_start {
        return Err(NossdyncError::ParseError {
            file: "<npz>".to_string(),
            line: 0,
            message: "truncated .npy header".to_string(),
        });
    }
    let header = std::str::from_utf8(&bytes[data_start - header_len..data_start]).map_err(|_| {
        NossdyncError::ParseError {
            file: "<npz>".to_string(),
            line: 0,
            message: "non-UTF8 .npy header".to_string(),
        }
    })?;

    if !header.contains("'<f8'") && !header.contains("\"<f8\"") {
        return Err(NossdyncError::ParseError {
            file: "<npz>".to_string(),
            line: 0,
            message: format!("expected '<f8' dtype in .npy header: {header}"),
        });
    }

    let shape_pos = header.find("'shape'").or_else(|| header.find("\"shape\"")).ok_or_else(|| {
        NossdyncError::ParseError {
            file: "<npz>".to_string(),
            line: 0,
            message: "missing shape in .npy header".to_string(),
        }
    })?;
    let paren_open = header[shape_pos..]
        .find('(')
        .map(|p| shape_pos + p + 1)
        .ok_or_else(|| NossdyncError::ParseError {
            file: "<npz>".to_string(),
            line: 0,
            message: "invalid shape tuple in .npy header".to_string(),
        })?;
    let paren_close = header[paren_open..]
        .find(')')
        .map(|p| paren_open + p)
        .ok_or_else(|| NossdyncError::ParseError {
            file: "<npz>".to_string(),
            line: 0,
            message: "unclosed shape tuple in .npy header".to_string(),
        })?;

    let shape: Vec<usize> = header[paren_open..paren_close]
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse::<usize>().map_err(|_| NossdyncError::ParseError {
                file: "<npz>".to_string(),
                line: 0,
                message: format!("invalid shape dim '{s}'"),
            })
        })
        .collect::<Result<Vec<_>, _>>()?;

    let raw = &bytes[data_start..];
    let n_elems: usize = shape.iter().product();
    if raw.len() < n_elems * 8 {
        return Err(NossdyncError::ParseError {
            file: "<npz>".to_string(),
            line: 0,
            message: "truncated .npy payload".to_string(),
        });
    }
    let mut vals = Vec::with_capacity(n_elems);
    for chunk in raw[..n_elems * 8].chunks_exact(8) {
        vals.push(f64::from_le_bytes(chunk.try_into().unwrap()));
    }
    Ok((shape, vals))
}

fn write_zip_store(path: &Path, entries: &[(&str, Vec<u8>)]) -> Result<(), NossdyncError> {
    let mut w = BufWriter::new(File::create(path)?);
    let mut central_dir = Vec::new();
    let mut offset = 0u32;

    for (name, data) in entries {
        let name_bytes = name.as_bytes();
        let crc = crc32_ieee(data);
        let size = data.len() as u32;
        let name_len = name_bytes.len() as u16;

        // Local file header
        w.write_all(&0x0403_4B50u32.to_le_bytes())?;
        w.write_all(&20u16.to_le_bytes())?; // version needed
        w.write_all(&0u16.to_le_bytes())?; // flags
        w.write_all(&0u16.to_le_bytes())?; // compression: STORE (0)
        w.write_all(&0u16.to_le_bytes())?; // mod time
        w.write_all(&0u16.to_le_bytes())?; // mod date
        w.write_all(&crc.to_le_bytes())?;
        w.write_all(&size.to_le_bytes())?;
        w.write_all(&size.to_le_bytes())?;
        w.write_all(&name_len.to_le_bytes())?;
        w.write_all(&0u16.to_le_bytes())?; // extra len
        w.write_all(name_bytes)?;
        w.write_all(data)?;

        // Central directory header
        central_dir.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
        central_dir.extend_from_slice(&20u16.to_le_bytes()); // version made by
        central_dir.extend_from_slice(&20u16.to_le_bytes()); // version needed
        central_dir.extend_from_slice(&0u16.to_le_bytes()); // flags
        central_dir.extend_from_slice(&0u16.to_le_bytes()); // compression: STORE
        central_dir.extend_from_slice(&0u16.to_le_bytes()); // mod time
        central_dir.extend_from_slice(&0u16.to_le_bytes()); // mod date
        central_dir.extend_from_slice(&crc.to_le_bytes());
        central_dir.extend_from_slice(&size.to_le_bytes());
        central_dir.extend_from_slice(&size.to_le_bytes());
        central_dir.extend_from_slice(&name_len.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes()); // extra len
        central_dir.extend_from_slice(&0u16.to_le_bytes()); // comment len
        central_dir.extend_from_slice(&0u16.to_le_bytes()); // disk number
        central_dir.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        central_dir.extend_from_slice(&0u32.to_le_bytes()); // external attrs
        central_dir.extend_from_slice(&offset.to_le_bytes());
        central_dir.extend_from_slice(name_bytes);

        offset = offset
            .checked_add(30 + name_bytes.len() as u32 + size)
            .ok_or(NossdyncError::InvalidParameter("NPZ archive exceeds 4 GiB ZIP32 limit"))?;
    }

    let cd_offset = offset;
    let cd_size = central_dir.len() as u32;
    let n_entries = entries.len() as u16;
    w.write_all(&central_dir)?;

    // End of central directory
    w.write_all(&0x0605_4B50u32.to_le_bytes())?;
    w.write_all(&0u16.to_le_bytes())?;
    w.write_all(&0u16.to_le_bytes())?;
    w.write_all(&n_entries.to_le_bytes())?;
    w.write_all(&n_entries.to_le_bytes())?;
    w.write_all(&cd_size.to_le_bytes())?;
    w.write_all(&cd_offset.to_le_bytes())?;
    w.write_all(&0u16.to_le_bytes())?;
    w.flush()?;
    Ok(())
}

fn read_zip_store(path: &Path) -> Result<BTreeMap<String, Vec<u8>>, NossdyncError> {
    let bytes = fs::read(path)?;
    let mut pos = 0usize;
    let mut map = BTreeMap::new();
    while pos + 4 <= bytes.len() {
        let sig = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
        if sig != 0x0403_4B50 {
            break;
        }
        if pos + 30 > bytes.len() {
            return Err(NossdyncError::ParseError {
                file: path.display().to_string(),
                line: 0,
                message: "truncated ZIP local header".to_string(),
            });
        }
        let method = u16::from_le_bytes(bytes[pos + 8..pos + 10].try_into().unwrap());
        if method != 0 {
            return Err(NossdyncError::ParseError {
                file: path.display().to_string(),
                line: 0,
                message: format!("unsupported ZIP compression method {method} (only uncompressed STORE .npz is supported)"),
            });
        }
        let comp_size = u32::from_le_bytes(bytes[pos + 18..pos + 22].try_into().unwrap()) as usize;
        let name_len = u16::from_le_bytes(bytes[pos + 26..pos + 28].try_into().unwrap()) as usize;
        let extra_len = u16::from_le_bytes(bytes[pos + 28..pos + 30].try_into().unwrap()) as usize;
        let name_start = pos + 30;
        let data_start = name_start + name_len + extra_len;
        let data_end = data_start + comp_size;
        if data_end > bytes.len() {
            return Err(NossdyncError::ParseError {
                file: path.display().to_string(),
                line: 0,
                message: "truncated ZIP entry data".to_string(),
            });
        }
        let name = std::str::from_utf8(&bytes[name_start..name_start + name_len])
            .map_err(|_| NossdyncError::ParseError {
                file: path.display().to_string(),
                line: 0,
                message: "non-UTF8 ZIP entry name".to_string(),
            })?
            .to_string();
        map.insert(name, bytes[data_start..data_end].to_vec());
        pos = data_end;
    }
    Ok(map)
}

impl SignalArchive {
    /// Writes all signals to an uncompressed `.npz` archive readable by Python/Julia/nossdync.
    pub fn write_npz(&self, path: &Path) -> Result<(), NossdyncError> {
        let n_frames = self.time.len();
        let mut energy_flat = Vec::with_capacity(n_frames * 3);
        for &[ke, pe, tot] in &self.energy {
            energy_flat.push(ke);
            energy_flat.push(pe);
            energy_flat.push(tot);
        }

        let mut meta = String::from("{\n");
        if let Some(f_exc) = self.excitation_freq_hz {
            meta.push_str(&format!("  \"excitation_freq_hz\": {f_exc:.12},\n"));
        }
        meta.push_str("  \"contact_nodes\": [");
        for (i, nid) in self.contact_nodes.iter().enumerate() {
            if i > 0 {
                meta.push_str(", ");
            }
            meta.push_str(&nid.to_string());
        }
        meta.push_str("],\n  \"monitors\": {\n");
        for (m_idx, (name, mon)) in self.monitors.iter().enumerate() {
            if m_idx > 0 {
                meta.push_str(",\n");
            }
            meta.push_str(&format!("    \"{name}\": ["));
            for (i, nid) in mon.node_ids.iter().enumerate() {
                if i > 0 {
                    meta.push_str(", ");
                }
                meta.push_str(&nid.to_string());
            }
            meta.push(']');
        }
        meta.push_str("\n  }\n}\n");

        let mut owned_entries: Vec<(String, Vec<u8>)> = vec![
            ("meta.json".to_string(), meta.into_bytes()),
            ("time.npy".to_string(), encode_npy_f64(&[n_frames], &self.time)),
            ("energy.npy".to_string(), encode_npy_f64(&[n_frames, 3], &energy_flat)),
            (
                "contact_disp_local.npy".to_string(),
                encode_npy_f64(
                    &[self.contact_q_b.nrows(), self.contact_q_b.ncols()],
                    &dmatrix_to_row_major(&self.contact_q_b),
                ),
            ),
            (
                "contact_gap_n.npy".to_string(),
                encode_npy_f64(
                    &[self.contact_gap_n.nrows(), self.contact_gap_n.ncols()],
                    &dmatrix_to_row_major(&self.contact_gap_n),
                ),
            ),
            (
                "contact_force_local.npy".to_string(),
                encode_npy_f64(
                    &[self.contact_lambda.nrows(), self.contact_lambda.ncols()],
                    &dmatrix_to_row_major(&self.contact_lambda),
                ),
            ),
        ];

        for (name, mon) in &self.monitors {
            let key = name.to_ascii_lowercase();
            owned_entries.push((
                format!("monitor_{key}_disp.npy"),
                encode_npy_f64(
                    &[mon.disp.nrows(), mon.disp.ncols()],
                    &dmatrix_to_row_major(&mon.disp),
                ),
            ));
            owned_entries.push((
                format!("monitor_{key}_vel.npy"),
                encode_npy_f64(
                    &[mon.vel.nrows(), mon.vel.ncols()],
                    &dmatrix_to_row_major(&mon.vel),
                ),
            ));
        }

        let refs: Vec<(&str, Vec<u8>)> = owned_entries
            .iter()
            .map(|(k, v)| (k.as_str(), v.clone()))
            .collect();
        write_zip_store(path, &refs)
    }

    /// Reads a `.npz` signal archive written by `write_npz`.
    pub fn read_npz(path: &Path) -> Result<Self, NossdyncError> {
        let entries = read_zip_store(path)?;
        let get_bytes = |name: &str| -> Result<&[u8], NossdyncError> {
            entries
                .get(name)
                .map(|v| v.as_slice())
                .ok_or_else(|| NossdyncError::MissingEntity(format!("'{name}' in {}", path.display())))
        };

        let (_, time) = decode_npy_f64(get_bytes("time.npy")?)?;
        let (e_shape, e_vals) = decode_npy_f64(get_bytes("energy.npy")?)?;
        let mut energy = Vec::with_capacity(e_shape[0]);
        for row in e_vals.chunks_exact(3) {
            energy.push([row[0], row[1], row[2]]);
        }

        let to_mat = |name: &str| -> Result<DMatrix<f64>, NossdyncError> {
            let (sh, vals) = decode_npy_f64(get_bytes(name)?)?;
            if sh.len() != 2 {
                return Err(NossdyncError::DimensionMismatch(format!(
                    "expected 2D array for '{name}'"
                )));
            }
            Ok(DMatrix::from_row_slice(sh[0], sh[1], &vals))
        };

        let contact_q_b = to_mat("contact_disp_local.npy")?;
        let contact_gap_n = to_mat("contact_gap_n.npy")?;
        let contact_lambda = to_mat("contact_force_local.npy")?;

        let meta_str = std::str::from_utf8(get_bytes("meta.json")?).map_err(|_| {
            NossdyncError::JsonParseError("non-UTF8 meta.json in .npz".to_string())
        })?;
        let meta_val: JsonValue = parse_json_str(meta_str)?;
        let meta_obj = meta_val
            .as_object()
            .ok_or_else(|| NossdyncError::JsonParseError("meta.json must be object".to_string()))?;

        let excitation_freq_hz = meta_obj
            .get("excitation_freq_hz")
            .and_then(|v| v.as_f64());

        let mut contact_nodes = Vec::new();
        if let Some(arr) = meta_obj.get("contact_nodes").and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(id) = item.as_u64() {
                    contact_nodes.push(id);
                }
            }
        }

        let mut monitors = BTreeMap::new();
        if let Some(mon_obj) = meta_obj.get("monitors").and_then(|v| v.as_object()) {
            for (name, val) in mon_obj {
                let mut node_ids = Vec::new();
                if let Some(arr) = val.as_array() {
                    for item in arr {
                        if let Some(id) = item.as_u64() {
                            node_ids.push(id);
                        }
                    }
                }
                let key = name.to_ascii_lowercase();
                let disp = to_mat(&format!("monitor_{key}_disp.npy"))?;
                let vel = to_mat(&format!("monitor_{key}_vel.npy"))?;
                monitors.insert(name.clone(), MonitorSeries { node_ids, disp, vel });
            }
        }

        Ok(Self {
            time,
            excitation_freq_hz,
            energy,
            contact_nodes,
            contact_q_b,
            contact_gap_n,
            contact_lambda,
            monitors,
        })
    }
}
