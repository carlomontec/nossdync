use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::calculix::inp::{CalculixMesh, Element, ElementType};
use crate::calculix::matrix::{DofId, DofMap};
use crate::calculix::CalculixFeModel;
use crate::error::NossdyncError;
use crate::sparse::{CooMatrix, CscMatrix, CsrMatrix};

#[derive(Debug, Clone)]
pub(crate) enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    pub(crate) fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(o) => Some(o),
            _ => None,
        }
    }

    pub(crate) fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(a) => Some(a),
            _ => None,
        }
    }

    pub(crate) fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    pub(crate) fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(n) => Some(*n),
            _ => None,
        }
    }

    pub(crate) fn as_u64(&self) -> Option<u64> {
        self.as_f64()
            .filter(|&n| n >= 0.0 && n.fract() == 0.0)
            .map(|n| n as u64)
    }

    pub(crate) fn as_usize(&self) -> Option<usize> {
        self.as_u64().map(|n| n as usize)
    }

    pub(crate) fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }
}

pub(crate) fn parse_json_str(input: &str) -> Result<JsonValue, NossdyncError> {
    let mut parser = JsonParser::new(input);
    parser.parse_value()
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn err(&self, msg: impl Into<String>) -> NossdyncError {
        NossdyncError::JsonParseError(format!("at byte {}: {}", self.pos, msg.into()))
    }

    fn parse_value(&mut self) -> Result<JsonValue, NossdyncError> {
        let b = self.peek().ok_or_else(|| self.err("unexpected EOF"))?;
        match b {
            b'n' => {
                if self.bytes[self.pos..].starts_with(b"null") {
                    self.pos += 4;
                    Ok(JsonValue::Null)
                } else {
                    Err(self.err("expected 'null'"))
                }
            }
            b't' => {
                if self.bytes[self.pos..].starts_with(b"true") {
                    self.pos += 4;
                    Ok(JsonValue::Bool(true))
                } else {
                    Err(self.err("expected 'true'"))
                }
            }
            b'f' => {
                if self.bytes[self.pos..].starts_with(b"false") {
                    self.pos += 5;
                    Ok(JsonValue::Bool(false))
                } else {
                    Err(self.err("expected 'false'"))
                }
            }
            b'"' => self.parse_string().map(JsonValue::String),
            b'[' => self.parse_array(),
            b'{' => self.parse_object(),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(self.err(format!("unexpected byte '{}'", b as char))),
        }
    }

    fn parse_string(&mut self) -> Result<String, NossdyncError> {
        self.pos += 1; // skip opening '"'
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    if self.pos >= self.bytes.len() {
                        return Err(self.err("unterminated escape sequence"));
                    }
                    let esc = self.bytes[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            if self.pos + 4 > self.bytes.len() {
                                return Err(self.err("invalid \\uXXXX escape"));
                            }
                            let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                                .map_err(|_| self.err("invalid UTF-8 in \\uXXXX"))?;
                            let code = u32::from_str_radix(hex, 16)
                                .map_err(|_| self.err("invalid hex in \\uXXXX"))?;
                            let ch = char::from_u32(code)
                                .ok_or_else(|| self.err("invalid unicode scalar"))?;
                            out.push(ch);
                            self.pos += 4;
                        }
                        _ => return Err(self.err(format!("unknown escape \\{}", esc as char))),
                    }
                }
                _ => {
                    // Handle UTF-8 multi-byte characters cleanly.
                    if b < 0x80 {
                        out.push(b as char);
                    } else {
                        self.pos -= 1;
                        let s = std::str::from_utf8(&self.bytes[self.pos..])
                            .map_err(|_| self.err("invalid UTF-8 in string"))?;
                        let ch = s.chars().next().ok_or_else(|| self.err("EOF in string"))?;
                        out.push(ch);
                        self.pos += ch.len_utf8();
                    }
                }
            }
        }
        Err(self.err("unterminated string"))
    }

    fn parse_number(&mut self) -> Result<JsonValue, NossdyncError> {
        let start = self.pos;
        if self.bytes[self.pos] == b'-' {
            self.pos += 1;
        }
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| self.err("invalid number bytes"))?;
        let val = s
            .parse::<f64>()
            .map_err(|_| self.err(format!("invalid number '{s}'")))?;
        Ok(JsonValue::Number(val))
    }

    fn parse_array(&mut self) -> Result<JsonValue, NossdyncError> {
        self.pos += 1; // skip '['
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return Err(self.err("expected ',' or ']' in array")),
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, NossdyncError> {
        self.pos += 1; // skip '{'
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            if self.peek() != Some(b'"') {
                return Err(self.err("expected string key in object"));
            }
            let key = self.parse_string()?;
            if self.peek() != Some(b':') {
                return Err(self.err("expected ':' after object key"));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            map.insert(key, val);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => return Err(self.err("expected ',' or '}' in object")),
            }
        }
    }
}

fn get_any<'a>(obj: &'a BTreeMap<String, JsonValue>, keys: &[&str]) -> Option<&'a JsonValue> {
    for &k in keys {
        if let Some(v) = obj.get(k) {
            return Some(v);
        }
    }
    None
}

fn parse_usize_vec(val: &JsonValue, name: &str) -> Result<Vec<usize>, NossdyncError> {
    let arr = val
        .as_array()
        .ok_or_else(|| NossdyncError::JsonParseError(format!("expected array for '{name}'")))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        out.push(item.as_usize().ok_or_else(|| {
            NossdyncError::JsonParseError(format!("expected non-negative integer in '{name}'"))
        })?);
    }
    Ok(out)
}

fn parse_f64_vec(val: &JsonValue, name: &str) -> Result<Vec<f64>, NossdyncError> {
    let arr = val
        .as_array()
        .ok_or_else(|| NossdyncError::JsonParseError(format!("expected array for '{name}'")))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        out.push(item.as_f64().ok_or_else(|| {
            NossdyncError::JsonParseError(format!("expected number in '{name}'"))
        })?);
    }
    Ok(out)
}

fn parse_json_matrix(val: &JsonValue, default_dim: Option<usize>) -> Result<CscMatrix, NossdyncError> {
    // Allow bare 2D dense array directly.
    if let Some(rows_arr) = val.as_array() {
        let nrows = rows_arr.len();
        let mut coo = CooMatrix::new(nrows, nrows);
        for (r, row_val) in rows_arr.iter().enumerate() {
            let row = parse_f64_vec(row_val, "dense row")?;
            if r == 0 && row.len() != nrows {
                coo.ncols = row.len();
            }
            for (c, v) in row.into_iter().enumerate() {
                if v != 0.0 {
                    coo.push(r, c, v);
                }
            }
        }
        return coo.to_csc();
    }

    let obj = val
        .as_object()
        .ok_or_else(|| NossdyncError::JsonParseError("matrix must be JSON object or 2D array".to_string()))?;

    let format = get_any(obj, &["format", "type"])
        .and_then(|v| v.as_str())
        .map(|s| s.to_ascii_lowercase());
    let symmetric = get_any(obj, &["symmetric"])
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let one_based = get_any(obj, &["one_based", "oneBased"])
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let offset = usize::from(one_based);

    let nrows = get_any(obj, &["nrows", "rows_count", "n"])
        .and_then(|v| v.as_usize())
        .or(default_dim);
    let ncols = get_any(obj, &["ncols", "cols_count", "n"])
        .and_then(|v| v.as_usize())
        .or(nrows);

    let inferred_format = format.unwrap_or_else(|| {
        if get_any(obj, &["rows", "row_idx", "entries"]).is_some()
            && get_any(obj, &["indptr", "row_ptr", "col_ptr"]).is_none()
        {
            "coo".to_string()
        } else if get_any(obj, &["row_ptr"]).is_some() {
            "csr".to_string()
        } else if get_any(obj, &["col_ptr"]).is_some() {
            "csc".to_string()
        } else if get_any(obj, &["indptr"]).is_some() {
            "csr".to_string()
        } else {
            "dense".to_string()
        }
    });

    let csc = match inferred_format.as_str() {
        "coo" => {
            let mut entries_list = Vec::new();
            let mut max_rc = 0usize;
            if let Some(entries_val) = get_any(obj, &["entries"]) {
                let arr = entries_val
                    .as_array()
                    .ok_or_else(|| NossdyncError::JsonParseError("entries must be array".to_string()))?;
                for item in arr {
                    let triplet = item.as_array().ok_or_else(|| {
                        NossdyncError::JsonParseError("COO entry must be [r, c, v]".to_string())
                    })?;
                    if triplet.len() < 3 {
                        return Err(NossdyncError::JsonParseError("COO entry needs 3 elements".to_string()));
                    }
                    let r = triplet[0].as_usize().ok_or_else(|| NossdyncError::JsonParseError("invalid row".to_string()))? - offset;
                    let c = triplet[1].as_usize().ok_or_else(|| NossdyncError::JsonParseError("invalid col".to_string()))? - offset;
                    let v = triplet[2].as_f64().ok_or_else(|| NossdyncError::JsonParseError("invalid val".to_string()))?;
                    max_rc = max_rc.max(r + 1).max(c + 1);
                    entries_list.push((r, c, v));
                }
            } else {
                let rows = parse_usize_vec(
                    get_any(obj, &["rows", "row_idx"])
                        .ok_or_else(|| NossdyncError::JsonParseError("COO matrix missing 'rows'".to_string()))?,
                    "rows",
                )?;
                let cols = parse_usize_vec(
                    get_any(obj, &["cols", "col_idx"])
                        .ok_or_else(|| NossdyncError::JsonParseError("COO matrix missing 'cols'".to_string()))?,
                    "cols",
                )?;
                let vals = parse_f64_vec(
                    get_any(obj, &["values", "data"])
                        .ok_or_else(|| NossdyncError::JsonParseError("COO matrix missing 'values'".to_string()))?,
                    "values",
                )?;
                if rows.len() != cols.len() || rows.len() != vals.len() {
                    return Err(NossdyncError::DimensionMismatch(
                        "COO rows/cols/values lengths differ".to_string(),
                    ));
                }
                for ((r_raw, c_raw), v) in rows.into_iter().zip(cols).zip(vals) {
                    let r = r_raw - offset;
                    let c = c_raw - offset;
                    max_rc = max_rc.max(r + 1).max(c + 1);
                    entries_list.push((r, c, v));
                }
            }
            let nr = nrows.unwrap_or(max_rc);
            let nc = ncols.unwrap_or(nr);
            let mut coo = CooMatrix::with_capacity(nr, nc, entries_list.len() * if symmetric { 2 } else { 1 });
            for (r, c, v) in entries_list {
                coo.push(r, c, v);
                if symmetric && r != c {
                    coo.push(c, r, v);
                }
            }
            coo.to_csc()?
        }
        "csr" => {
            let row_ptr = parse_usize_vec(
                get_any(obj, &["indptr", "row_ptr"])
                    .ok_or_else(|| NossdyncError::JsonParseError("CSR matrix missing 'indptr'/'row_ptr'".to_string()))?,
                "row_ptr",
            )?;
            let col_idx = parse_usize_vec(
                get_any(obj, &["indices", "col_idx"])
                    .ok_or_else(|| NossdyncError::JsonParseError("CSR matrix missing 'indices'/'col_idx'".to_string()))?,
                "col_idx",
            )?;
            let values = parse_f64_vec(
                get_any(obj, &["data", "values"])
                    .ok_or_else(|| NossdyncError::JsonParseError("CSR matrix missing 'data'/'values'".to_string()))?,
                "values",
            )?;
            let nr = nrows.unwrap_or_else(|| row_ptr.len().saturating_sub(1));
            let nc = ncols.unwrap_or(nr);
            let raw_csc = CsrMatrix {
                nrows: nr,
                ncols: nc,
                row_ptr,
                col_idx,
                values,
            }
            .to_csc();
            if symmetric {
                let t = raw_csc.transpose();
                // Mirror off-diagonal if only one triangle was stored.
                let mut coo = CooMatrix::new(nr, nc);
                for c in 0..nc {
                    for p in raw_csc.col_ptr[c]..raw_csc.col_ptr[c + 1] {
                        let r = raw_csc.row_idx[p];
                        let v = raw_csc.values[p];
                        coo.push(r, c, v);
                        if r != c && t.get(r, c) == 0.0 {
                            coo.push(c, r, v);
                        }
                    }
                }
                coo.to_csc()?
            } else {
                raw_csc
            }
        }
        "csc" => {
            let col_ptr = parse_usize_vec(
                get_any(obj, &["indptr", "col_ptr"])
                    .ok_or_else(|| NossdyncError::JsonParseError("CSC matrix missing 'indptr'/'col_ptr'".to_string()))?,
                "col_ptr",
            )?;
            let row_idx = parse_usize_vec(
                get_any(obj, &["indices", "row_idx"])
                    .ok_or_else(|| NossdyncError::JsonParseError("CSC matrix missing 'indices'/'row_idx'".to_string()))?,
                "row_idx",
            )?;
            let values = parse_f64_vec(
                get_any(obj, &["data", "values"])
                    .ok_or_else(|| NossdyncError::JsonParseError("CSC matrix missing 'data'/'values'".to_string()))?,
                "values",
            )?;
            let nc = ncols.unwrap_or_else(|| col_ptr.len().saturating_sub(1));
            let nr = nrows.unwrap_or(nc);
            let raw_csc = CscMatrix {
                nrows: nr,
                ncols: nc,
                col_ptr,
                row_idx,
                values,
            };
            if symmetric {
                let t = raw_csc.transpose();
                let mut coo = CooMatrix::new(nr, nc);
                for c in 0..nc {
                    for p in raw_csc.col_ptr[c]..raw_csc.col_ptr[c + 1] {
                        let r = raw_csc.row_idx[p];
                        let v = raw_csc.values[p];
                        coo.push(r, c, v);
                        if r != c && t.get(r, c) == 0.0 {
                            coo.push(c, r, v);
                        }
                    }
                }
                coo.to_csc()?
            } else {
                raw_csc
            }
        }
        "dense" => {
            let data_val = get_any(obj, &["data", "values"])
                .ok_or_else(|| NossdyncError::JsonParseError("dense matrix missing 'data'/'values'".to_string()))?;
            let arr = data_val
                .as_array()
                .ok_or_else(|| NossdyncError::JsonParseError("dense data must be array".to_string()))?;
            if arr.first().and_then(|v| v.as_array()).is_some() {
                return parse_json_matrix(data_val, default_dim);
            }
            let flat = parse_f64_vec(data_val, "data")?;
            let nr = nrows.unwrap_or_else(|| (flat.len() as f64).sqrt().round() as usize);
            let nc = ncols.unwrap_or(nr);
            if flat.len() != nr * nc {
                return Err(NossdyncError::DimensionMismatch(format!(
                    "dense flat array length {} != {}x{}",
                    flat.len(),
                    nr,
                    nc
                )));
            }
            let mut coo = CooMatrix::new(nr, nc);
            for r in 0..nr {
                for c in 0..nc {
                    let v = flat[r * nc + c];
                    if v != 0.0 {
                        coo.push(r, c, v);
                    }
                }
            }
            coo.to_csc()?
        }
        other => {
            return Err(NossdyncError::JsonParseError(format!(
                "unsupported matrix format '{other}'"
            )))
        }
    };

    Ok(csc)
}

fn parse_dof_map_json(val: &JsonValue) -> Result<DofMap, NossdyncError> {
    let arr = val
        .as_array()
        .ok_or_else(|| NossdyncError::JsonParseError("dofs must be an array".to_string()))?;
    let mut dofs = Vec::with_capacity(arr.len());
    for item in arr {
        if let Some(s) = item.as_str() {
            let (n_str, d_str) = s.split_once('.').ok_or_else(|| {
                NossdyncError::JsonParseError(format!("expected 'node.dof' string, got '{s}'"))
            })?;
            let node = n_str
                .parse::<u64>()
                .map_err(|_| NossdyncError::JsonParseError(format!("invalid node in '{s}'")))?;
            let dof = d_str
                .parse::<u8>()
                .map_err(|_| NossdyncError::JsonParseError(format!("invalid dof in '{s}'")))?;
            dofs.push(DofId { node, dof });
        } else if let Some(pair) = item.as_array() {
            if pair.len() < 2 {
                return Err(NossdyncError::JsonParseError("DOF pair needs [node, dof]".to_string()));
            }
            let node = pair[0]
                .as_u64()
                .ok_or_else(|| NossdyncError::JsonParseError("invalid node ID".to_string()))?;
            let dof = pair[1]
                .as_u64()
                .ok_or_else(|| NossdyncError::JsonParseError("invalid DOF index".to_string()))?
                as u8;
            dofs.push(DofId { node, dof });
        } else if let Some(obj) = item.as_object() {
            let node = get_any(obj, &["node", "node_id"])
                .and_then(|v| v.as_u64())
                .ok_or_else(|| NossdyncError::JsonParseError("DOF object missing 'node'".to_string()))?;
            let dof = get_any(obj, &["dof", "dir"])
                .and_then(|v| v.as_u64())
                .ok_or_else(|| NossdyncError::JsonParseError("DOF object missing 'dof'".to_string()))?
                as u8;
            dofs.push(DofId { node, dof });
        } else {
            return Err(NossdyncError::JsonParseError("invalid DOF entry".to_string()));
        }
    }
    Ok(DofMap::from_dofs(dofs))
}

fn parse_mesh_from_json(root: &BTreeMap<String, JsonValue>) -> Result<CalculixMesh, NossdyncError> {
    let mut mesh = CalculixMesh::default();

    if let Some(nodes_val) = root.get("nodes") {
        if let Some(obj) = nodes_val.as_object() {
            for (k, v) in obj {
                let nid = k.parse::<u64>().map_err(|_| {
                    NossdyncError::JsonParseError(format!("invalid node ID key '{k}'"))
                })?;
                let coords = parse_f64_vec(v, "node coords")?;
                if coords.len() >= 3 {
                    mesh.nodes.insert(nid, [coords[0], coords[1], coords[2]]);
                }
            }
        } else if let Some(arr) = nodes_val.as_array() {
            for item in arr {
                if let Some(obj) = item.as_object() {
                    let nid = get_any(obj, &["id", "node"])
                        .and_then(|v| v.as_u64())
                        .ok_or_else(|| NossdyncError::JsonParseError("node missing 'id'".to_string()))?;
                    let coords = if let Some(c) = obj.get("coords") {
                        parse_f64_vec(c, "coords")?
                    } else {
                        vec![
                            obj.get("x").and_then(|v| v.as_f64()).unwrap_or(0.0),
                            obj.get("y").and_then(|v| v.as_f64()).unwrap_or(0.0),
                            obj.get("z").and_then(|v| v.as_f64()).unwrap_or(0.0),
                        ]
                    };
                    mesh.nodes.insert(nid, [coords[0], coords[1], coords[2]]);
                } else if let Some(row) = item.as_array() {
                    if row.len() >= 4 {
                        let nid = row[0].as_u64().ok_or_else(|| {
                            NossdyncError::JsonParseError("invalid node ID".to_string())
                        })?;
                        let x = row[1].as_f64().unwrap_or(0.0);
                        let y = row[2].as_f64().unwrap_or(0.0);
                        let z = row[3].as_f64().unwrap_or(0.0);
                        mesh.nodes.insert(nid, [x, y, z]);
                    }
                }
            }
        }
    }

    if let Some(elems_val) = root.get("elements") {
        if let Some(arr) = elems_val.as_array() {
            for item in arr {
                if let Some(obj) = item.as_object() {
                    let id = get_any(obj, &["id", "elem"])
                        .and_then(|v| v.as_u64())
                        .ok_or_else(|| NossdyncError::JsonParseError("element missing 'id'".to_string()))?;
                    let type_str = get_any(obj, &["type", "elem_type"])
                        .and_then(|v| v.as_str())
                        .unwrap_or("C3D8");
                    let nodes_arr = obj
                        .get("nodes")
                        .and_then(|v| v.as_array())
                        .ok_or_else(|| NossdyncError::JsonParseError("element missing 'nodes'".to_string()))?;
                    let mut nodes = Vec::with_capacity(nodes_arr.len());
                    for n in nodes_arr {
                        nodes.push(n.as_u64().ok_or_else(|| {
                            NossdyncError::JsonParseError("invalid element node ID".to_string())
                        })?);
                    }
                    mesh.elements.insert(
                        id,
                        Element {
                            id,
                            elem_type: ElementType::from_keyword(type_str),
                            nodes,
                        },
                    );
                }
            }
        }
    }

    if let Some(nsets_val) = get_any(root, &["nsets", "node_sets"]) {
        if let Some(obj) = nsets_val.as_object() {
            for (name, val) in obj {
                if let Some(arr) = val.as_array() {
                    let mut ids = Vec::with_capacity(arr.len());
                    for v in arr {
                        if let Some(id) = v.as_u64() {
                            ids.push(id);
                        }
                    }
                    mesh.nsets.insert(name.to_ascii_uppercase(), ids);
                }
            }
        }
    }

    if let Some(elsets_val) = get_any(root, &["elsets", "element_sets"]) {
        if let Some(obj) = elsets_val.as_object() {
            for (name, val) in obj {
                if let Some(arr) = val.as_array() {
                    let mut ids = Vec::with_capacity(arr.len());
                    for v in arr {
                        if let Some(id) = v.as_u64() {
                            ids.push(id);
                        }
                    }
                    mesh.elsets.insert(name.to_ascii_uppercase(), ids);
                }
            }
        }
    }

    Ok(mesh)
}

/// Parses a `CalculiX-CrunchiX-MultiSolver` JSON string into a `CalculixFeModel`.
pub fn parse_multisolver_json_str(content: &str) -> Result<CalculixFeModel, NossdyncError> {
    let mut parser = JsonParser::new(content);
    let root_val = parser.parse_value()?;
    let root = root_val
        .as_object()
        .ok_or_else(|| NossdyncError::JsonParseError("JSON root must be an object".to_string()))?;

    let dof_map = if let Some(dofs_val) = get_any(root, &["dofs", "dof_map"]) {
        parse_dof_map_json(dofs_val)?
    } else {
        DofMap::default()
    };
    let default_dim = if dof_map.is_empty() {
        None
    } else {
        Some(dof_map.len())
    };

    let k_val = get_any(root, &["stiffness", "K", "k"])
        .ok_or_else(|| NossdyncError::JsonParseError("JSON missing 'stiffness' / 'K'".to_string()))?;
    let m_val = get_any(root, &["mass", "M", "m"])
        .ok_or_else(|| NossdyncError::JsonParseError("JSON missing 'mass' / 'M'".to_string()))?;

    let k = parse_json_matrix(k_val, default_dim)?;
    let m = parse_json_matrix(m_val, Some(k.nrows))?;
    let d = match get_any(root, &["damping", "D", "C", "d"]) {
        Some(d_val) => Some(parse_json_matrix(d_val, Some(k.nrows))?),
        None => None,
    };

    let mesh = parse_mesh_from_json(root)?;

    Ok(CalculixFeModel {
        mesh,
        dof_map,
        k,
        m,
        d,
    })
}

/// Parses a `CalculiX-CrunchiX-MultiSolver` JSON file into a `CalculixFeModel`.
pub fn parse_multisolver_json_file(path: &Path) -> Result<CalculixFeModel, NossdyncError> {
    let content = fs::read_to_string(path)?;
    parse_multisolver_json_str(&content)
}
