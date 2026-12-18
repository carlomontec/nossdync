use std::path::PathBuf;

use plotters::prelude::*;

use crate::error::NossdyncError;
use crate::npz::SignalArchive;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlotKind {
    TimeSeries,
    PhasePortrait,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlotQuantity {
    Disp,
    Vel,
    ForceN,
    ForceT,
    Gap,
    Energy,
    ContactActivity,
    ContactForces,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlotComponent {
    X,
    Y,
    Z,
    Mag,
    N,
    T1,
    T2,
    TMag,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AggregationMode {
    Each,
    Sum,
    Mean,
    Envelope,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhaseColorMap {
    Parula,
    Viridis,
    Plasma,
    Cubehelix,
    Solid,
}

#[derive(Debug, Clone)]
pub struct PlotSpec {
    pub kind: PlotKind,
    pub output: PathBuf,
    pub title: Option<String>,
    pub xlabel: Option<String>,
    pub ylabel: Option<String>,
    pub width: u32,
    pub height: u32,
    pub quantity: PlotQuantity,
    pub monitor: Option<String>,
    pub node: Option<u64>,
    pub component: PlotComponent,
    pub mode: AggregationMode,
    pub period_range: Option<[f64; 2]>,
    pub t_range: Option<[f64; 2]>,
    pub show_periods_axis: bool,
    pub colormap: PhaseColorMap,
}

impl Default for PlotSpec {
    fn default() -> Self {
        Self {
            kind: PlotKind::TimeSeries,
            output: PathBuf::from("plot.png"),
            title: None,
            xlabel: None,
            ylabel: None,
            width: 1600,
            height: 1000,
            quantity: PlotQuantity::Disp,
            monitor: None,
            node: None,
            component: PlotComponent::Z,
            mode: AggregationMode::Each,
            period_range: None,
            t_range: None,
            show_periods_axis: true,
            colormap: PhaseColorMap::Parula,
        }
    }
}

fn palette_color(idx: usize) -> RGBColor {
    const COLORS: [RGBColor; 6] = [
        RGBColor(0x1F, 0x77, 0xB4),
        RGBColor(0xD6, 0x27, 0x28),
        RGBColor(0x2C, 0xA0, 0x2C),
        RGBColor(0xFF, 0x7F, 0x0E),
        RGBColor(0x94, 0x67, 0xBD),
        RGBColor(0x17, 0xBE, 0xCF),
    ];
    COLORS[idx % COLORS.len()]
}

fn interp_stops(stops: &[(f64, u8, u8, u8)], u: f64) -> RGBColor {
    let u = u.clamp(0.0, 1.0);
    for w in stops.windows(2) {
        let (u0, r0, g0, b0) = w[0];
        let (u1, r1, g1, b1) = w[1];
        if u <= u1 || w[1].0 >= 1.0 {
            let t = if (u1 - u0).abs() > 1e-12 {
                ((u - u0) / (u1 - u0)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let r = (r0 as f64 + t * (r1 as f64 - r0 as f64)).round() as u8;
            let g = (g0 as f64 + t * (g1 as f64 - g0 as f64)).round() as u8;
            let b = (b0 as f64 + t * (b1 as f64 - b0 as f64)).round() as u8;
            return RGBColor(r, g, b);
        }
    }
    let last = stops[stops.len() - 1];
    RGBColor(last.1, last.2, last.3)
}

fn eval_colormap(cmap: PhaseColorMap, u: f64) -> RGBColor {
    let u = u.clamp(0.0, 1.0);
    match cmap {
        PhaseColorMap::Solid => palette_color(0),
        PhaseColorMap::Parula => {
            // Tuned for white-background legibility (deep navy -> blue -> teal -> green -> amber)
            const STOPS: [(f64, u8, u8, u8); 6] = [
                (0.0, 53, 42, 135),
                (0.22, 20, 100, 210),
                (0.45, 6, 156, 178),
                (0.68, 55, 184, 120),
                (0.86, 145, 190, 62),
                (1.0, 228, 172, 22),
            ];
            interp_stops(&STOPS, u)
        }
        PhaseColorMap::Viridis => {
            const STOPS: [(f64, u8, u8, u8); 6] = [
                (0.0, 68, 1, 84),
                (0.25, 59, 82, 139),
                (0.50, 33, 145, 140),
                (0.75, 94, 201, 98),
                (0.90, 170, 205, 50),
                (1.0, 225, 190, 25),
            ];
            interp_stops(&STOPS, u)
        }
        PhaseColorMap::Plasma => {
            const STOPS: [(f64, u8, u8, u8); 6] = [
                (0.0, 13, 8, 135),
                (0.25, 126, 3, 168),
                (0.50, 204, 71, 120),
                (0.75, 240, 118, 70),
                (0.90, 240, 155, 40),
                (1.0, 225, 185, 20),
            ];
            interp_stops(&STOPS, u)
        }
        PhaseColorMap::Cubehelix => {
            // Dave Green's cubehelix with luminance in [0.18, 0.78] so both ends stay crisp on white.
            let lum = 0.18 + 0.60 * u;
            let angle = 2.0 * std::f64::consts::PI * (0.5 / 3.0 + (-1.5) * u);
            let amp = 1.0 * lum * (1.0 - lum) / 2.0;
            let cos_a = angle.cos();
            let sin_a = angle.sin();
            let r = (lum + amp * (-0.14861 * cos_a + 1.78277 * sin_a)).clamp(0.0, 1.0);
            let g = (lum + amp * (-0.29227 * cos_a - 0.90649 * sin_a)).clamp(0.0, 1.0);
            let b = (lum + amp * (1.97294 * cos_a)).clamp(0.0, 1.0);
            RGBColor((r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8)
        }
    }
}

fn extract_global_node_series(
    mat: &nalgebra::DMatrix<f64>,
    node_idx: usize,
    comp: PlotComponent,
) -> Result<Vec<f64>, NossdyncError> {
    let n_frames = mat.nrows();
    let base = 3 * node_idx;
    let mut out = Vec::with_capacity(n_frames);
    for r in 0..n_frames {
        let v = match comp {
            PlotComponent::X => mat[(r, base)],
            PlotComponent::Y => mat[(r, base + 1)],
            PlotComponent::Z => mat[(r, base + 2)],
            PlotComponent::Mag => {
                let x = mat[(r, base)];
                let y = mat[(r, base + 1)];
                let z = mat[(r, base + 2)];
                (x * x + y * y + z * z).sqrt()
            }
            _ => {
                return Err(NossdyncError::InvalidParameter(
                    "global monitor displacement/velocity requires component x, y, z, or mag",
                ))
            }
        };
        out.push(v);
    }
    Ok(out)
}

fn extract_local_contact_series(
    mat: &nalgebra::DMatrix<f64>,
    contact_idx: usize,
    comp: PlotComponent,
) -> Result<Vec<f64>, NossdyncError> {
    let n_frames = mat.nrows();
    let base = 3 * contact_idx;
    let mut out = Vec::with_capacity(n_frames);
    for r in 0..n_frames {
        let v = match comp {
            PlotComponent::N => mat[(r, base)],
            PlotComponent::T1 => mat[(r, base + 1)],
            PlotComponent::T2 => mat[(r, base + 2)],
            PlotComponent::TMag | PlotComponent::Mag => {
                let t1 = mat[(r, base + 1)];
                let t2 = mat[(r, base + 2)];
                t1.hypot(t2)
            }
            _ => {
                return Err(NossdyncError::InvalidParameter(
                    "local contact signal requires component n, t1, t2, or t_mag",
                ))
            }
        };
        out.push(v);
    }
    Ok(out)
}

fn aggregate_curves(
    curves: Vec<(String, Vec<f64>)>,
    mode: AggregationMode,
) -> Vec<(String, Vec<f64>)> {
    if curves.is_empty() || mode == AggregationMode::Each {
        return curves;
    }
    let n_frames = curves[0].1.len();
    let m = curves.len() as f64;
    match mode {
        AggregationMode::Each => curves,
        AggregationMode::Sum => {
            let mut acc = vec![0.0; n_frames];
            for (_, y) in &curves {
                for (i, &val) in y.iter().enumerate() {
                    acc[i] += val;
                }
            }
            vec![("sum".to_string(), acc)]
        }
        AggregationMode::Mean => {
            let mut acc = vec![0.0; n_frames];
            for (_, y) in &curves {
                for (i, &val) in y.iter().enumerate() {
                    acc[i] += val;
                }
            }
            for v in &mut acc {
                *v /= m;
            }
            vec![("mean".to_string(), acc)]
        }
        AggregationMode::Envelope => {
            let mut min_v = vec![f64::INFINITY; n_frames];
            let mut max_v = vec![f64::NEG_INFINITY; n_frames];
            for (_, y) in &curves {
                for (i, &val) in y.iter().enumerate() {
                    min_v[i] = min_v[i].min(val);
                    max_v[i] = max_v[i].max(val);
                }
            }
            vec![("min".to_string(), min_v), ("max".to_string(), max_v)]
        }
    }
}

fn resolve_frame_indices(
    archive: &SignalArchive,
    spec: &PlotSpec,
) -> Result<Vec<usize>, NossdyncError> {
    let n = archive.time.len();
    let (t_lo, t_hi) = if let Some([p0, p1]) = spec.period_range {
        let f_exc = archive.excitation_freq_hz.filter(|&f| f > 0.0).ok_or(
            NossdyncError::InvalidParameter(
                "plot period_range requires harmonic excitation_freq_hz in SignalArchive",
            ),
        )?;
        (p0 / f_exc, p1 / f_exc)
    } else if let Some([t0, t1]) = spec.t_range {
        (t0, t1)
    } else {
        return Ok((0..n).collect());
    };

    let indices: Vec<usize> = archive
        .time
        .iter()
        .enumerate()
        .filter(|(_, &t)| t >= t_lo - 1e-15 && t <= t_hi + 1e-15)
        .map(|(i, _)| i)
        .collect();
    if indices.is_empty() {
        return Err(NossdyncError::InvalidParameter(
            "no simulation frames fall inside the requested plot t_range / period_range",
        ));
    }
    Ok(indices)
}

fn slice_vec(vals: &[f64], indices: &[usize]) -> Vec<f64> {
    indices.iter().map(|&i| vals[i]).collect()
}

fn build_time_series(
    archive: &SignalArchive,
    spec: &PlotSpec,
    indices: &[usize],
) -> Result<(Vec<(String, Vec<f64>)>, String), NossdyncError> {
    match spec.quantity {
        PlotQuantity::Energy => {
            let ke: Vec<f64> = indices.iter().map(|&r| archive.energy[r][0]).collect();
            let pe: Vec<f64> = indices.iter().map(|&r| archive.energy[r][1]).collect();
            let tot: Vec<f64> = indices.iter().map(|&r| archive.energy[r][2]).collect();
            Ok((
                vec![
                    ("Kinetic".to_string(), ke),
                    ("Potential".to_string(), pe),
                    ("Total".to_string(), tot),
                ],
                "Energy (J)".to_string(),
            ))
        }
        PlotQuantity::ContactActivity => {
            let nc = archive.contact_nodes.len();
            let mut active_indices = Vec::new();
            for c in 0..nc {
                let nid = archive.contact_nodes[c];
                if spec.node.is_none() || spec.node == Some(nid) {
                    active_indices.push(c);
                }
            }
            if active_indices.is_empty() {
                return Err(NossdyncError::MissingEntity(
                    "no matching contact nodes for contact_activity plot".to_string(),
                ));
            }
            let y: Vec<f64> = indices
                .iter()
                .map(|&r| {
                    let is_active = active_indices.iter().any(|&c| {
                        archive.contact_lambda[(r, 3 * c)] > 1e-12
                            || archive.contact_gap_n[(r, c)] <= 1e-12
                    });
                    if is_active {
                        1.0
                    } else {
                        0.0
                    }
                })
                .collect();
            Ok((
                vec![("contact activity".to_string(), y)],
                "Contact activity".to_string(),
            ))
        }
        PlotQuantity::ContactForces => {
            let nc = archive.contact_nodes.len();
            let mut active_indices = Vec::new();
            for c in 0..nc {
                let nid = archive.contact_nodes[c];
                if spec.node.is_none() || spec.node == Some(nid) {
                    active_indices.push(c);
                }
            }
            if active_indices.is_empty() {
                return Err(NossdyncError::MissingEntity(
                    "no matching contact nodes for contact_forces plot".to_string(),
                ));
            }
            let mut fn_series = Vec::with_capacity(indices.len());
            let mut ft_series = Vec::with_capacity(indices.len());
            for &r in indices {
                let mut fn_sum = 0.0;
                let mut ft_sum = 0.0;
                for &c in &active_indices {
                    fn_sum += archive.contact_lambda[(r, 3 * c)];
                    ft_sum += archive.contact_lambda[(r, 3 * c + 1)]
                        .hypot(archive.contact_lambda[(r, 3 * c + 2)]);
                }
                fn_series.push(fn_sum);
                ft_series.push(ft_sum);
            }
            Ok((
                vec![
                    ("normal".to_string(), fn_series),
                    ("tangential".to_string(), ft_series),
                ],
                "Contact force (N)".to_string(),
            ))
        }
        PlotQuantity::Gap => {
            let nc = archive.contact_nodes.len();
            let mut raw = Vec::new();
            for c in 0..nc {
                let nid = archive.contact_nodes[c];
                if spec.node.is_some() && spec.node != Some(nid) {
                    continue;
                }
                let y = indices
                    .iter()
                    .map(|&r| archive.contact_gap_n[(r, c)])
                    .collect();
                raw.push((format!("node {nid}"), y));
            }
            if raw.is_empty() {
                return Err(NossdyncError::MissingEntity(
                    "no matching contact nodes for gap plot".to_string(),
                ));
            }
            Ok((aggregate_curves(raw, spec.mode), "Normal gap (m)".to_string()))
        }
        PlotQuantity::ForceN | PlotQuantity::ForceT => {
            let comp = if spec.quantity == PlotQuantity::ForceN {
                PlotComponent::N
            } else if matches!(
                spec.component,
                PlotComponent::T1 | PlotComponent::T2 | PlotComponent::TMag
            ) {
                spec.component
            } else {
                PlotComponent::TMag
            };
            let nc = archive.contact_nodes.len();
            let mut raw = Vec::new();
            for c in 0..nc {
                let nid = archive.contact_nodes[c];
                if spec.node.is_some() && spec.node != Some(nid) {
                    continue;
                }
                let y = slice_vec(
                    &extract_local_contact_series(&archive.contact_lambda, c, comp)?,
                    indices,
                );
                raw.push((format!("node {nid}"), y));
            }
            if raw.is_empty() {
                return Err(NossdyncError::MissingEntity(
                    "no matching contact nodes for force plot".to_string(),
                ));
            }
            let ylabel = if comp == PlotComponent::N {
                "Normal contact force (N)"
            } else {
                "Tangential contact force (N)"
            };
            Ok((aggregate_curves(raw, spec.mode), ylabel.to_string()))
        }
        PlotQuantity::Disp | PlotQuantity::Vel => {
            let is_local = matches!(
                spec.component,
                PlotComponent::N | PlotComponent::T1 | PlotComponent::T2 | PlotComponent::TMag
            );
            if is_local {
                if spec.quantity == PlotQuantity::Vel {
                    return Err(NossdyncError::InvalidParameter(
                        "local contact coordinates (n, t1, t2) are only stored for disp/force/gap; use global x/y/z for monitor vel",
                    ));
                }
                let nc = archive.contact_nodes.len();
                let mut raw = Vec::new();
                for c in 0..nc {
                    let nid = archive.contact_nodes[c];
                    if spec.node.is_some() && spec.node != Some(nid) {
                        continue;
                    }
                    let y = slice_vec(
                        &extract_local_contact_series(&archive.contact_q_b, c, spec.component)?,
                        indices,
                    );
                    raw.push((format!("node {nid}"), y));
                }
                return Ok((
                    aggregate_curves(raw, spec.mode),
                    "Local displacement (m)".to_string(),
                ));
            }

            let mon_name = spec.monitor.as_deref().ok_or_else(|| {
                NossdyncError::InvalidParameter(
                    "disp/vel plot in global coordinates requires 'monitor' set name",
                )
            })?;
            let key_upper = mon_name.to_ascii_uppercase();
            let mon = archive
                .monitors
                .get(mon_name)
                .or_else(|| archive.monitors.get(&key_upper))
                .ok_or_else(|| {
                    NossdyncError::MissingEntity(format!(
                        "monitor set '{mon_name}' not found in .npz archive"
                    ))
                })?;
            let mat = if spec.quantity == PlotQuantity::Disp {
                &mon.disp
            } else {
                &mon.vel
            };
            let mut raw = Vec::new();
            for (idx, &nid) in mon.node_ids.iter().enumerate() {
                if spec.node.is_some() && spec.node != Some(nid) {
                    continue;
                }
                let y = slice_vec(
                    &extract_global_node_series(mat, idx, spec.component)?,
                    indices,
                );
                raw.push((format!("node {nid}"), y));
            }
            if raw.is_empty() {
                return Err(NossdyncError::MissingEntity(format!(
                    "no matching nodes in monitor set '{mon_name}'"
                )));
            }
            let ylabel = if spec.quantity == PlotQuantity::Disp {
                "Displacement (m)"
            } else {
                "Velocity (m/s)"
            };
            Ok((aggregate_curves(raw, spec.mode), ylabel.to_string()))
        }
    }
}

fn padded_range(vals: &[f64]) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in vals {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if !lo.is_finite() || !hi.is_finite() {
        return (-1.0, 1.0);
    }
    let span = (hi - lo).abs();
    let pad = if span > 1e-15 { 0.06 * span } else { 1.0 };
    (lo - pad, hi + pad)
}

fn decimate_time_series(t: &[f64], y: &[f64], n_bins: usize) -> Vec<(f64, f64)> {
    let n = t.len().min(y.len());
    if n <= 2 * n_bins || n_bins == 0 {
        return t.iter().copied().zip(y.iter().copied()).collect();
    }
    let t_min = t[0];
    let t_span = (t[n - 1] - t_min).max(1e-30);
    let mut out = Vec::with_capacity(4 * n_bins);

    let mut i = 0;
    for b in 0..n_bins {
        let bin_end = t_min + t_span * ((b + 1) as f64) / (n_bins as f64);
        let start = i;
        while i < n && (t[i] <= bin_end || b + 1 == n_bins) {
            i += 1;
        }
        if start == i {
            continue;
        }
        let mut min_idx = start;
        let mut max_idx = start;
        for k in (start + 1)..i {
            if y[k] < y[min_idx] {
                min_idx = k;
            }
            if y[k] > y[max_idx] {
                max_idx = k;
            }
        }
        let mut picks = [start, min_idx, max_idx, i - 1];
        picks.sort_unstable();
        let mut prev = usize::MAX;
        for idx in picks {
            if idx != prev {
                out.push((t[idx], y[idx]));
                prev = idx;
            }
        }
    }
    out
}

/// Renders a single `PlotSpec` from `archive` to a high-DPI PNG file using 2x SSAA.
pub fn render_plot(archive: &SignalArchive, spec: &PlotSpec) -> Result<(), NossdyncError> {
    if archive.time.is_empty() {
        return Err(NossdyncError::InvalidParameter(
            "cannot plot an empty SignalArchive",
        ));
    }
    if let Some(parent) = spec.output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let indices = resolve_frame_indices(archive, spec)?;
    let w2 = spec.width * 2;
    let h2 = spec.height * 2;
    let mut hi_res = vec![255u8; (w2 as usize) * (h2 as usize) * 3];

    {
        let root = BitMapBackend::with_buffer(&mut hi_res, (w2, h2)).into_drawing_area();
        root.fill(&WHITE)
            .map_err(|e| NossdyncError::JsonParseError(format!("plot error: {e}")))?;

        match spec.kind {
            PlotKind::TimeSeries => {
                let (curves, default_ylabel) = build_time_series(archive, spec, &indices)?;
                let t_slice: Vec<f64> = indices.iter().map(|&i| archive.time[i]).collect();
                let (y_min, y_max) = if spec.quantity == PlotQuantity::ContactActivity {
                    (-0.05, 1.15)
                } else {
                    let mut all_y = Vec::new();
                    for (_, y) in &curves {
                        all_y.extend_from_slice(y);
                    }
                    padded_range(&all_y)
                };
                let t_min = *t_slice.first().unwrap();
                let t_max = *t_slice.last().unwrap();
                let t_span_max = if (t_max - t_min).abs() > 1e-15 {
                    t_max
                } else {
                    t_min + 1.0
                };

                let title = spec.title.as_deref().unwrap_or("nossdync Time History");
                let xlabel = spec.xlabel.as_deref().unwrap_or("Time (s)");
                let ylabel = spec.ylabel.as_deref().unwrap_or(&default_ylabel);
                let f_exc_opt = if spec.show_periods_axis {
                    archive.excitation_freq_hz.filter(|&f| f > 0.0)
                } else {
                    None
                };

                let mut builder = ChartBuilder::on(&root);
                builder
                    .caption(title, ("sans-serif", 56).into_font())
                    .margin(48)
                    .x_label_area_size(110)
                    .y_label_area_size(190);
                if f_exc_opt.is_some() {
                    builder.top_x_label_area_size(110);
                }

                let mut chart = builder
                    .build_cartesian_2d(t_min..t_span_max, y_min..y_max)
                    .map_err(|e| NossdyncError::JsonParseError(format!("plot error: {e}")))?;

                macro_rules! draw_time_series_body {
                    ($c:expr) => {
                        if spec.quantity == PlotQuantity::ContactActivity {
                            $c.configure_mesh()
                                .x_desc(xlabel)
                                .y_desc(ylabel)
                                .y_labels(5)
                                .y_label_formatter(&|v| {
                                    if (v - 0.0).abs() < 0.05 {
                                        "inactive".to_string()
                                    } else if (v - 1.0).abs() < 0.05 {
                                        "active".to_string()
                                    } else {
                                        String::new()
                                    }
                                })
                                .label_style(("sans-serif", 36))
                                .axis_desc_style(("sans-serif", 40))
                                .draw()
                                .map_err(|e| {
                                    NossdyncError::JsonParseError(format!("plot error: {e}"))
                                })?;

                            let active_times: Vec<f64> = t_slice
                                .iter()
                                .zip(curves[0].1.iter())
                                .filter(|(_, &v)| v > 0.5)
                                .map(|(&t, _)| t)
                                .collect();
                            let color = RGBColor(0x1F, 0x77, 0xB4);
                            for &t in &active_times {
                                $c.draw_series(LineSeries::new(
                                    [(t, 0.0), (t, 1.0)],
                                    color.stroke_width(2),
                                ))
                                .map_err(|e| {
                                    NossdyncError::JsonParseError(format!("plot error: {e}"))
                                })?;
                            }
                            if active_times.len() <= 100 {
                                $c.draw_series(
                                    active_times
                                        .iter()
                                        .map(|&t| Circle::new((t, 1.0), 8, color.stroke_width(3))),
                                )
                                .map_err(|e| {
                                    NossdyncError::JsonParseError(format!("plot error: {e}"))
                                })?;
                            }
                        } else {
                            $c.configure_mesh()
                                .x_desc(xlabel)
                                .y_desc(ylabel)
                                .label_style(("sans-serif", 36))
                                .axis_desc_style(("sans-serif", 40))
                                .draw()
                                .map_err(|e| {
                                    NossdyncError::JsonParseError(format!("plot error: {e}"))
                                })?;

                            let stroke_w = if t_slice.len() <= 4000 { 3 } else { 2 };
                            for (idx, (label, y)) in curves.iter().enumerate() {
                                let color = if spec.quantity == PlotQuantity::ContactForces {
                                    if idx == 0 {
                                        RGBColor(0x1F, 0x77, 0xB4)
                                    } else {
                                        RGBColor(0xD9, 0x53, 0x19)
                                    }
                                } else {
                                    palette_color(idx)
                                };
                                let pts = decimate_time_series(&t_slice, y, spec.width as usize);
                                $c.draw_series(pts.windows(2).map(|w| {
                                    PathElement::new(
                                        vec![w[0], w[1]],
                                        color.stroke_width(stroke_w),
                                    )
                                }))
                                .map_err(|e| {
                                    NossdyncError::JsonParseError(format!("plot error: {e}"))
                                })?
                                .label(label.clone())
                                .legend(move |(x, y)| {
                                    PathElement::new(
                                        vec![(x, y), (x + 48, y)],
                                        color.stroke_width(4),
                                    )
                                });
                            }

                            if curves.len() > 1 && curves.len() <= 12 {
                                $c.configure_series_labels()
                                    .background_style(WHITE.mix(0.85))
                                    .border_style(BLACK)
                                    .label_font(("sans-serif", 32))
                                    .draw()
                                    .map_err(|e| {
                                        NossdyncError::JsonParseError(format!("plot error: {e}"))
                                    })?;
                            }
                        }
                    };
                }

                if let Some(f_exc) = f_exc_opt {
                    let p_min = t_min * f_exc;
                    let p_max = t_span_max * f_exc;
                    let mut chart_dual = chart.set_secondary_coord(p_min..p_max, y_min..y_max);
                    chart_dual
                        .configure_secondary_axes()
                        .x_desc("Excitation periods (t * f_exc)")
                        .label_style(("sans-serif", 36))
                        .axis_desc_style(("sans-serif", 40))
                        .draw()
                        .map_err(|e| NossdyncError::JsonParseError(format!("plot error: {e}")))?;
                    draw_time_series_body!(chart_dual);
                } else {
                    draw_time_series_body!(chart);
                }
            }
            PlotKind::PhasePortrait => {
                // Strictly require ONE single node and ONE single translational DOF (x, y, or z).
                let nid = spec.node.ok_or(NossdyncError::InvalidParameter(
                    "phase_portrait requires an explicit single 'node' ID",
                ))?;
                if !matches!(
                    spec.component,
                    PlotComponent::X | PlotComponent::Y | PlotComponent::Z
                ) {
                    return Err(NossdyncError::InvalidParameter(
                        "phase_portrait requires a single translational DOF component ('x', 'y', or 'z')",
                    ));
                }
                let mon_name = spec.monitor.as_deref().ok_or(NossdyncError::InvalidParameter(
                    "phase_portrait requires 'monitor' set name containing the target node",
                ))?;
                let mon = archive
                    .monitors
                    .get(mon_name)
                    .or_else(|| archive.monitors.get(&mon_name.to_ascii_uppercase()))
                    .ok_or_else(|| {
                        NossdyncError::MissingEntity(format!(
                            "monitor set '{mon_name}' not found in .npz archive"
                        ))
                    })?;
                let node_idx = mon
                    .node_ids
                    .iter()
                    .position(|&id| id == nid)
                    .ok_or_else(|| {
                        NossdyncError::MissingEntity(format!(
                            "node {nid} not found in monitor set '{mon_name}'"
                        ))
                    })?;

                let q = slice_vec(
                    &extract_global_node_series(&mon.disp, node_idx, spec.component)?,
                    &indices,
                );
                let v = slice_vec(
                    &extract_global_node_series(&mon.vel, node_idx, spec.component)?,
                    &indices,
                );
                let (q_min, q_max) = padded_range(&q);
                let (v_min, v_max) = padded_range(&v);

                let title = spec
                    .title
                    .as_deref()
                    .unwrap_or("nossdync Phase Portrait");
                let xlabel = spec.xlabel.as_deref().unwrap_or("Displacement (m)");
                let ylabel = spec.ylabel.as_deref().unwrap_or("Velocity (m/s)");

                let stroke_w = if q.len() <= 4000 { 3 } else { 2 };
                let pts: Vec<(f64, f64)> = q.into_iter().zip(v).collect();
                if spec.colormap == PhaseColorMap::Solid {
                    let mut chart = ChartBuilder::on(&root)
                        .caption(title, ("sans-serif", 56).into_font())
                        .margin(48)
                        .x_label_area_size(110)
                        .y_label_area_size(180)
                        .build_cartesian_2d(q_min..q_max, v_min..v_max)
                        .map_err(|e| NossdyncError::JsonParseError(format!("plot error: {e}")))?;

                    chart
                        .configure_mesh()
                        .x_desc(xlabel)
                        .y_desc(ylabel)
                        .label_style(("sans-serif", 36))
                        .axis_desc_style(("sans-serif", 40))
                        .draw()
                        .map_err(|e| NossdyncError::JsonParseError(format!("plot error: {e}")))?;

                    chart
                        .draw_series(pts.windows(2).map(|w| {
                            PathElement::new(
                                vec![w[0], w[1]],
                                palette_color(0).stroke_width(stroke_w),
                            )
                        }))
                        .map_err(|e| NossdyncError::JsonParseError(format!("plot error: {e}")))?;
                } else {
                    let (plot_area, cbar_area) = root.split_horizontally(w2 - 260);
                    let mut chart = ChartBuilder::on(&plot_area)
                        .caption(title, ("sans-serif", 56).into_font())
                        .margin(48)
                        .x_label_area_size(110)
                        .y_label_area_size(180)
                        .build_cartesian_2d(q_min..q_max, v_min..v_max)
                        .map_err(|e| NossdyncError::JsonParseError(format!("plot error: {e}")))?;

                    chart
                        .configure_mesh()
                        .x_desc(xlabel)
                        .y_desc(ylabel)
                        .label_style(("sans-serif", 36))
                        .axis_desc_style(("sans-serif", 40))
                        .draw()
                        .map_err(|e| NossdyncError::JsonParseError(format!("plot error: {e}")))?;

                    let n_segs = pts.len().saturating_sub(1).max(1);
                    chart
                        .draw_series(pts.windows(2).enumerate().map(|(i, w)| {
                            let u = (i as f64) / ((n_segs.saturating_sub(1)).max(1) as f64);
                            let c = eval_colormap(spec.colormap, u);
                            PathElement::new(vec![w[0], w[1]], c.stroke_width(stroke_w))
                        }))
                        .map_err(|e| NossdyncError::JsonParseError(format!("plot error: {e}")))?;

                    // Right-hand colorbar showing time progression (in excitation periods or seconds).
                    let y_top: i32 = 130;
                    let y_bot: i32 = (h2 as i32) - 160;
                    let x0: i32 = 24;
                    let x1: i32 = 76;
                    let bar_h = (y_bot - y_top).max(10);
                    let n_strips = 256;
                    for s in 0..n_strips {
                        let u0 = (s as f64) / (n_strips as f64);
                        let u1 = ((s + 1) as f64) / (n_strips as f64);
                        let cy_bot = y_bot - ((u0 * (bar_h as f64)).round() as i32);
                        let cy_top = y_bot - ((u1 * (bar_h as f64)).round() as i32);
                        let c = eval_colormap(spec.colormap, 0.5 * (u0 + u1));
                        cbar_area
                            .draw(&Rectangle::new([(x0, cy_top), (x1, cy_bot)], c.filled()))
                            .map_err(|e| NossdyncError::JsonParseError(format!("plot error: {e}")))?;
                    }
                    cbar_area
                        .draw(&Rectangle::new(
                            [(x0, y_top), (x1, y_bot)],
                            BLACK.stroke_width(2),
                        ))
                        .map_err(|e| NossdyncError::JsonParseError(format!("plot error: {e}")))?;

                    let t_lo = archive.time[indices[0]];
                    let t_hi = archive.time[*indices.last().unwrap()];
                    let (v_lo, v_hi, hdr) = match archive.excitation_freq_hz.filter(|&f| f > 0.0) {
                        Some(f_exc) => (t_lo * f_exc, t_hi * f_exc, "Periods"),
                        None => (t_lo, t_hi, "Time (s)"),
                    };
                    cbar_area
                        .draw(&Text::new(
                            hdr,
                            (x0, y_top - 48),
                            ("sans-serif", 36).into_font().color(&BLACK),
                        ))
                        .map_err(|e| NossdyncError::JsonParseError(format!("plot error: {e}")))?;

                    for k in 0..5 {
                        let u = (k as f64) / 4.0;
                        let ty = y_bot - ((u * (bar_h as f64)).round() as i32);
                        let val = v_lo + u * (v_hi - v_lo);
                        let lbl = if hdr == "Periods" {
                            format!("{val:.1}")
                        } else {
                            format!("{val:.3}")
                        };
                        cbar_area
                            .draw(&PathElement::new(
                                vec![(x1, ty), (x1 + 10, ty)],
                                BLACK.stroke_width(2),
                            ))
                            .map_err(|e| NossdyncError::JsonParseError(format!("plot error: {e}")))?;
                        cbar_area
                            .draw(&Text::new(
                                lbl,
                                (x1 + 18, ty - 14),
                                ("sans-serif", 32).into_font().color(&BLACK),
                            ))
                            .map_err(|e| NossdyncError::JsonParseError(format!("plot error: {e}")))?;
                    }
                }
            }
        }

        root.present()
            .map_err(|e| NossdyncError::JsonParseError(format!("plot present error: {e}")))?;
    }

    // 2x2 box-filter downsample to target PNG resolution for anti-aliased lines and text.
    let out = BitMapBackend::new(&spec.output, (spec.width, spec.height)).into_drawing_area();
    let row_stride = (w2 as usize) * 3;
    for y in 0..spec.height {
        let y2 = (y as usize) * 2;
        for x in 0..spec.width {
            let x2 = (x as usize) * 2;
            let p00 = y2 * row_stride + x2 * 3;
            let p10 = p00 + 3;
            let p01 = (y2 + 1) * row_stride + x2 * 3;
            let p11 = p01 + 3;
            let r = ((hi_res[p00] as u16
                + hi_res[p10] as u16
                + hi_res[p01] as u16
                + hi_res[p11] as u16)
                / 4) as u8;
            let g = ((hi_res[p00 + 1] as u16
                + hi_res[p10 + 1] as u16
                + hi_res[p01 + 1] as u16
                + hi_res[p11 + 1] as u16)
                / 4) as u8;
            let b = ((hi_res[p00 + 2] as u16
                + hi_res[p10 + 2] as u16
                + hi_res[p01 + 2] as u16
                + hi_res[p11 + 2] as u16)
                / 4) as u8;
            out.draw_pixel((x as i32, y as i32), &RGBColor(r, g, b))
                .map_err(|e| NossdyncError::JsonParseError(format!("plot pixel error: {e}")))?;
        }
    }
    out.present()
        .map_err(|e| NossdyncError::JsonParseError(format!("plot present error: {e}")))?;
    Ok(())
}

/// Renders all `PlotSpec` items in `specs`.
pub fn render_plots(archive: &SignalArchive, specs: &[PlotSpec]) -> Result<(), NossdyncError> {
    for spec in specs {
        render_plot(archive, spec)?;
    }
    Ok(())
}
