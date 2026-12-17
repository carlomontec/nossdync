use rayon::prelude::*;

use crate::error::NossdyncError;

/// Executes a parameter or frequency sweep in parallel across available CPU cores via `rayon`.
///
/// Results are returned in the exact order of `params`.
pub fn run_parallel_sweep<P, R, F>(params: &[P], f: F) -> Vec<Result<R, NossdyncError>>
where
    P: Sync,
    R: Send,
    F: Fn(&P) -> Result<R, NossdyncError> + Sync + Send,
{
    params.par_iter().map(f).collect()
}
