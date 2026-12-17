use thiserror::Error;

/// Errors returned by model validation, factorization, and time-step integration.
#[derive(Debug, Error)]
pub enum NossdyncError {
    #[error("dimension mismatch: {0}")]
    DimensionMismatch(String),

    #[error("invalid contact count: {boundary_dofs} boundary DOFs cannot represent {contacts} 3D contacts (expected 3 * contacts)")]
    InvalidContactCount { boundary_dofs: usize, contacts: usize },

    #[error("invalid contact parameter at index {index}: {reason}")]
    InvalidContactParameter { index: usize, reason: &'static str },

    #[error("matrix '{0}' is not symmetric positive definite")]
    NotPositiveDefinite(&'static str),

    #[error("matrix '{0}' is singular")]
    SingularMatrix(&'static str),

    #[error("invalid time step dt = {0} (must be finite and > 0)")]
    InvalidTimeStep(f64),

    #[error("invalid sample stride {0} (must be >= 1)")]
    InvalidSampleStride(usize),

    #[error("contact solver did not converge at step {step} after {max_iter} iterations (residual = {residual:.3e})")]
    ContactSolverNotConverged {
        step: usize,
        residual: f64,
        max_iter: usize,
    },

    #[error("Newton solver did not converge at step {step} after {max_iter} iterations (residual = {residual:.3e})")]
    NewtonNotConverged {
        step: usize,
        residual: f64,
        max_iter: usize,
    },

    #[error("invalid parameter: {0}")]
    InvalidParameter(&'static str),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("parse error in {file} at line {line}: {message}")]
    ParseError {
        file: String,
        line: usize,
        message: String,
    },

    #[error("JSON parse error: {0}")]
    JsonParseError(String),

    #[error("missing entity: {0}")]
    MissingEntity(String),

    #[error("eigensolver did not converge: {converged}/{requested} modes after {max_iter} iterations")]
    EigensolverNotConverged {
        converged: usize,
        requested: usize,
        max_iter: usize,
    },

    #[error("unsupported element type: {0}")]
    UnsupportedElementType(String),
}
