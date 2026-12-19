# `nossdync` Engineering Report — `cantilever_fbd`

Generated automatically by `nossdync` using MacNeal's massless-boundary Component Mode Synthesis (`CMS_ROM`) and non-smooth leapfrog time integration.

## 1. Model & Simulation Setup

| Parameter | Value |
| :--- | :--- |
| **FE Mesh** | 48093 nodes, 143340 active DOFs |
| **MacNeal ROM** | 15 internal modes + 60 boundary DOFs |
| **1st Free Bending Freq ($f_1$)** | 204.75 Hz |
| **Reduced Max Modal Freq ($f_{\max}$)** | 46040.7 Hz |
| **Damping Model** | Modal ($\zeta = 0.0100$) |
| **Time Step & Steps** | 1.383e-6 s (`auto`, CFL = 0.4), 7064140 steps |
| **Contact Solver** | PJOR (Projected Jacobi Over-Relaxation), relaxation = 2, tol = 1.0e-8 |

### Contact Interfaces

| Group / Set | Normal | Friction ($\mu$) | Initial Gap $g_0$ (mm) | Preload (N) |
| :--- | :--- | :--- | :--- | :--- |
| `Ncontact` | `[0.00, 0.00, 1.00]` | 0.300 | 0.2500 | 0.00 |

### External Excitation

| Target | DOF | Amplitude (N) | Waveform |
| :--- | :--- | :--- | :--- |
| `Nload` | Z (3) | 346.41 | Harmonic @ `auto_f1` (ratio 1) |
| `Nload` | Y (2) | 200.00 | Harmonic @ `auto_f1` (ratio 1) |

## 2. Performance & Contact Summary

| Metric | Value |
| :--- | :--- |
| **FE Import** | 4291.26 ms |
| **CMS_ROM Build** | 17433.88 ms |
| **Leapfrog Integration** | 22858.64 ms (309036 steps/s) |
| **Contact Iterations** | 23446203 total (max 259 / step) |
| **Min Normal Displacement** | -0.2500 mm |
| **Peak Normal / Tangential Force** | 50559.71 N / 9003.77 N |

## 3. Model Geometry & 3D Mesh (CalculiX GraphiX)

### Model Isometric Mesh (Contact = Red, Load = Green)

![Model Isometric Mesh (Contact = Red, Load = Green)](plots/cgx_model_iso.png)

### Model Side View (Contact Interface & Tip Probe)

![Model Side View (Contact Interface & Tip Probe)](plots/cgx_model_side.png)

### 3D Deformed Displacement Contour (.frd)

![3D Deformed Displacement Contour (.frd)](plots/cgx_deformed_iso.png)

## 4. Dynamic Response & Friction Plots

### Cantilever Tip Z Displacement (Full 2000 Periods)

![Cantilever Tip Z Displacement (Full 2000 Periods)](plots/tip_disp_z_full.png)

### Cantilever Tip Z Displacement (Steady-State Zoom)

![Cantilever Tip Z Displacement (Steady-State Zoom)](plots/tip_disp_z_zoom.png)

### Cantilever Tip Y Displacement (Lateral Bending Zoom)

![Cantilever Tip Y Displacement (Lateral Bending Zoom)](plots/tip_disp_y_zoom.png)

### Contact Activity (Periods 1970-2000)

![Contact Activity (Periods 1970-2000)](plots/contact_activity_zoom.png)

### Normal & Tangential Contact Forces (Periods 1970-2000)

![Normal & Tangential Contact Forces (Periods 1970-2000)](plots/contact_forces_zoom.png)

### Cantilever Tip Z Steady-State Phase Portrait (Node 39454)

![Cantilever Tip Z Steady-State Phase Portrait (Node 39454)](plots/tip_phase_z_steady.png)

## 5. Output Artifacts

| Artifact | Size | Description |
| :--- | :--- | :--- |
| [`beam.inp`](beam.inp) | 633 B | CalculiX FE input deck |
| [`results.npz`](results.npz) | 808.4 MB | Binary NumPy signal archive (392453 samples) |
| [`beam_nossdync.frd`](beam_nossdync.frd) | 96.3 MB | 3D CalculiX-GraphiX result file (20 snapshots) |
| [`contact_history.csv`](contact_history.csv) | 19.9 MB | Contact kinematics & reaction CSV summary |
| [`plots/cgx_model_iso.png`](plots/cgx_model_iso.png) | 232.5 KB | CGX 3D geometry/contour screenshot |
| [`plots/cgx_model_side.png`](plots/cgx_model_side.png) | 92.7 KB | CGX 3D geometry/contour screenshot |
| [`plots/cgx_deformed_iso.png`](plots/cgx_deformed_iso.png) | 252.9 KB | CGX 3D geometry/contour screenshot |
| [`plots/tip_disp_z_full.png`](plots/tip_disp_z_full.png) | 182.2 KB | Rendered `plotters` PNG figure |
| [`plots/tip_disp_z_zoom.png`](plots/tip_disp_z_zoom.png) | 275.9 KB | Rendered `plotters` PNG figure |
| [`plots/tip_disp_y_zoom.png`](plots/tip_disp_y_zoom.png) | 247.1 KB | Rendered `plotters` PNG figure |
| [`plots/contact_activity_zoom.png`](plots/contact_activity_zoom.png) | 91.4 KB | Rendered `plotters` PNG figure |
| [`plots/contact_forces_zoom.png`](plots/contact_forces_zoom.png) | 184.4 KB | Rendered `plotters` PNG figure |
| [`plots/tip_phase_z_steady.png`](plots/tip_phase_z_steady.png) | 715.4 KB | Rendered `plotters` PNG figure |
