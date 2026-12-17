use nalgebra::{DMatrix, DVector};

use crate::error::NossdyncError;
use crate::model::ContactElement;

/// Iterative solver algorithm for the 3D Signorini–Coulomb fixed-point equation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContactSolverMethod {
    /// Projected Gauss–Seidel (sequential in-place triplet updates; unconditionally convergent for SPD Delassus matrices).
    ProjectedGaussSeidel,
    /// Projected Jacobi Over-Relaxation (simultaneous sweep across all contacts).
    ProjectedJacobi,
}

/// Configuration for the implicit 3D contact solver.
#[derive(Debug, Clone, Copy)]
pub struct ContactSolverConfig {
    pub method: ContactSolverMethod,
    /// Over-relaxation factor `omega` used in `eps_AL = omega / G_diag`.
    /// Typical values: `1.0` for `ProjectedGaussSeidel`, `0.5` for `ProjectedJacobi`.
    pub relaxation: f64,
    pub abs_tol: f64,
    pub rel_tol: f64,
    pub max_iter: usize,
}

impl Default for ContactSolverConfig {
    fn default() -> Self {
        Self {
            method: ContactSolverMethod::ProjectedGaussSeidel,
            relaxation: 1.0,
            abs_tol: 1e-10,
            rel_tol: 1e-8,
            max_iter: 5000,
        }
    }
}

/// Pre-allocated scratch buffers for zero-allocation contact solves inside the time loop.
#[derive(Debug, Clone)]
pub struct ContactSolverWorkspace {
    lambda_prev: DVector<f64>,
    g_lam: DVector<f64>,
    c_kin: DVector<f64>,
    /// Row-major copy of `G` so PGS row dot products stream contiguously for SIMD.
    g_row_major: Vec<f64>,
    eps_n: Vec<f64>,
    eps_t: Vec<f64>,
}

impl ContactSolverWorkspace {
    /// Allocates scratch buffers and precomputes Augmented Lagrangian parameters `eps_n`, `eps_t`
    /// from the diagonal of the Delassus matrix `G`.
    pub fn new(g_delassus: &DMatrix<f64>, relaxation: f64) -> Self {
        let nb = g_delassus.nrows();
        let nc = nb / 3;
        let mut eps_n = Vec::with_capacity(nc);
        let mut eps_t = Vec::with_capacity(nc);

        for k in 0..nc {
            let idx = 3 * k;
            let gn = g_delassus[(idx, idx)];
            // Use a single isotropic scalar eps_t per contact so the 2D Coulomb disk projection is unbiased.
            let gt_max = g_delassus[(idx + 1, idx + 1)].max(g_delassus[(idx + 2, idx + 2)]);
            eps_n.push(relaxation / gn);
            eps_t.push(relaxation / gt_max);
        }

        let mut g_row_major = vec![0.0; nb * nb];
        for r in 0..nb {
            let row_off = r * nb;
            for c in 0..nb {
                g_row_major[row_off + c] = g_delassus[(r, c)];
            }
        }

        Self {
            lambda_prev: DVector::zeros(nb),
            g_lam: DVector::zeros(nb),
            c_kin: DVector::zeros(nb),
            g_row_major,
            eps_n,
            eps_t,
        }
    }
}

/// Solves the 3D Signorini–Coulomb contact system at time level `m + 1`.
///
/// Kinematics in velocity/rate form:
/// - Normal: `g_n / dt = (G * lambda)_n + (q_b_free_n + g_imp_n) / dt`
/// - Tangential: `gamma_t = (G * lambda)_t + (q_b_free_t - q_b_prev_t) / dt + gamma_imp_t`
///
/// Updates `lambda` in place from its warm-start value and returns `(iterations, residual)`.
#[allow(clippy::too_many_arguments)]
pub fn solve_contact_step(
    step: usize,
    dt: f64,
    g_delassus: &DMatrix<f64>,
    contacts: &[ContactElement],
    q_b_free: &DVector<f64>,
    q_b_prev: &DVector<f64>,
    g_imp: &DVector<f64>,
    gamma_imp: &DVector<f64>,
    lambda: &mut DVector<f64>,
    config: &ContactSolverConfig,
    ws: &mut ContactSolverWorkspace,
) -> Result<(usize, f64), NossdyncError> {
    let nc = contacts.len();
    let inv_dt = 1.0 / dt;

    // Precompute affine kinematic term `c_kin` once per time step.
    for k in 0..nc {
        let idx = 3 * k;
        ws.c_kin[idx] = (q_b_free[idx] + g_imp[idx]) * inv_dt;
        ws.c_kin[idx + 1] = (q_b_free[idx + 1] - q_b_prev[idx + 1]) * inv_dt + gamma_imp[idx + 1];
        ws.c_kin[idx + 2] = (q_b_free[idx + 2] - q_b_prev[idx + 2]) * inv_dt + gamma_imp[idx + 2];
    }

    let nb = 3 * nc;
    let mut final_res = 0.0;

    for iter in 1..=config.max_iter {
        ws.lambda_prev.copy_from(lambda);

        match config.method {
            ContactSolverMethod::ProjectedGaussSeidel => {
                for k in 0..nc {
                    let idx = 3 * k;
                    let lam_slice = lambda.as_slice();
                    let row0 = &ws.g_row_major[idx * nb..(idx + 1) * nb];
                    let row1 = &ws.g_row_major[(idx + 1) * nb..(idx + 2) * nb];
                    let row2 = &ws.g_row_major[(idx + 2) * nb..(idx + 3) * nb];

                    // Contiguous row dot products of G[idx..idx+3, :] * lambda
                    let mut g_lam_0 = ws.c_kin[idx];
                    let mut g_lam_1 = ws.c_kin[idx + 1];
                    let mut g_lam_2 = ws.c_kin[idx + 2];
                    for col in 0..nb {
                        let l_c = lam_slice[col];
                        g_lam_0 += row0[col] * l_c;
                        g_lam_1 += row1[col] * l_c;
                        g_lam_2 += row2[col] * l_c;
                    }

                    let (ln, lt1, lt2) = project_triplet(
                        &contacts[k],
                        lam_slice[idx],
                        lam_slice[idx + 1],
                        lam_slice[idx + 2],
                        g_lam_0,
                        g_lam_1,
                        g_lam_2,
                        ws.eps_n[k],
                        ws.eps_t[k],
                    );

                    lambda[idx] = ln;
                    lambda[idx + 1] = lt1;
                    lambda[idx + 2] = lt2;
                }
            }
            ContactSolverMethod::ProjectedJacobi => {
                // Evaluate G * lambda_prev + c_kin for all contacts at once via dense gemv.
                ws.g_lam.copy_from(&ws.c_kin);
                ws.g_lam.gemv(1.0, g_delassus, &ws.lambda_prev, 1.0);

                let prev_slice = ws.lambda_prev.as_slice();
                let g_lam_slice = ws.g_lam.as_slice();
                let lam_mut = lambda.as_mut_slice();
                for k in 0..nc {
                    let idx = 3 * k;
                    let (ln, lt1, lt2) = project_triplet(
                        &contacts[k],
                        prev_slice[idx],
                        prev_slice[idx + 1],
                        prev_slice[idx + 2],
                        g_lam_slice[idx],
                        g_lam_slice[idx + 1],
                        g_lam_slice[idx + 2],
                        ws.eps_n[k],
                        ws.eps_t[k],
                    );

                    lam_mut[idx] = ln;
                    lam_mut[idx + 1] = lt1;
                    lam_mut[idx + 2] = lt2;
                }
            }
        }

        // Infinity-norm convergence check
        let mut max_diff = 0.0_f64;
        let mut max_norm = 0.0_f64;
        for i in 0..nb {
            let l_new = lambda[i];
            let diff = (l_new - ws.lambda_prev[i]).abs();
            if diff > max_diff {
                max_diff = diff;
            }
            let a = l_new.abs();
            if a > max_norm {
                max_norm = a;
            }
        }
        final_res = max_diff;

        if max_diff <= config.abs_tol + config.rel_tol * max_norm {
            return Ok((iter, final_res));
        }
    }

    Err(NossdyncError::ContactSolverNotConverged {
        step,
        residual: final_res,
        max_iter: config.max_iter,
    })
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn project_triplet(
    contact: &ContactElement,
    lambda_n: f64,
    lambda_t1: f64,
    lambda_t2: f64,
    g_rate_n: f64,
    gamma_t1: f64,
    gamma_t2: f64,
    eps_n: f64,
    eps_t: f64,
) -> (f64, f64, f64) {
    // Signorini normal projection on total force Lambda_n = lambda_n + preload_normal >= 0.
    let total_n = (lambda_n + contact.preload_normal - eps_n * g_rate_n).max(0.0);
    let new_lambda_n = total_n - contact.preload_normal;

    // Coulomb disk projection of radius mu * total_n.
    let radius = contact.friction_coeff * total_n;
    if radius <= 0.0 {
        return (new_lambda_n, 0.0, 0.0);
    }

    let trial_t1 = lambda_t1 - eps_t * gamma_t1;
    let trial_t2 = lambda_t2 - eps_t * gamma_t2;
    let norm_t = trial_t1.hypot(trial_t2);

    if norm_t <= radius {
        (new_lambda_n, trial_t1, trial_t2)
    } else {
        let scale = radius / norm_t;
        (new_lambda_n, trial_t1 * scale, trial_t2 * scale)
    }
}
