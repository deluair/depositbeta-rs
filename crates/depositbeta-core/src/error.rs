//! Error types and result alias for `depositbeta-core`.
//!
//! All public fallible operations return [`Result<T>`] backed by [`DepositbetaError`],
//! avoiding panics, `unwrap()`, and `expect()` throughout library code.

use std::fmt;
use std::io;

/// Convenient result type for all `depositbeta-core` operations.
pub type Result<T> = std::result::Result<T, DepositbetaError>;

/// Structured error enumeration covering validation, numerical, econometric,
/// balance-sheet, parsing, and I/O failures.
#[derive(Debug)]
pub enum DepositbetaError {
    /// Input dataset, slice, or vector is empty where at least one element is required.
    EmptyInput {
        /// Contextual description of the empty input.
        context: &'static str,
    },
    /// Matrix, vector, or panel dimensions do not match required algebraic conformability.
    DimensionMismatch {
        /// Expected dimension length.
        expected: usize,
        /// Observed dimension length.
        actual: usize,
        /// Contextual operation name.
        context: &'static str,
    },
    /// A configuration parameter or model input violates domain bounds.
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Human-readable validation explanation.
        message: String,
    },
    /// Encountered `NaN`, `+inf`, or `-inf` in a numeric field.
    NonFiniteValue {
        /// Field or column name.
        field: &'static str,
        /// Zero-based row or element index.
        index: usize,
    },
    /// Design matrix or hypothesis restriction matrix is rank-deficient or collinear.
    RankDeficient {
        /// Detected numerical rank.
        rank: usize,
        /// Number of columns (or rows for restriction matrices).
        expected_rank: usize,
        /// Contextual operation name.
        context: &'static str,
    },
    /// Insufficient residual or cluster degrees of freedom for valid estimation or inference.
    InsufficientDegreesOfFreedom {
        /// Number of post-pruning observations.
        n_obs: usize,
        /// Number of slope parameters.
        n_params: usize,
        /// Absorbed fixed-effect degrees of freedom.
        n_fe: usize,
        /// Additional detail (e.g., cluster count <= 1).
        detail: String,
    },
    /// Iterative numerical solver (alternating projections, CG-MAP, Brent/Newton, Jacobi)
    /// failed to reach convergence tolerance within the iteration cap.
    ConvergenceFailure {
        /// Name of the iterative algorithm.
        algorithm: &'static str,
        /// Iterations executed.
        iterations: usize,
        /// Final achieved residual norm.
        residual: f64,
        /// Target convergence tolerance.
        tolerance: f64,
    },
    /// Numerical breakdown (e.g., singular pivot, non-positive variance, bracket failure).
    NumericalInstability {
        /// Contextual operation name.
        context: &'static str,
        /// Diagnostic detail.
        detail: String,
    },
    /// CSV or data parsing error.
    ParseError {
        /// One-based line number in the source stream.
        line: usize,
        /// Column name or index involved.
        column: String,
        /// Human-readable parse failure message.
        detail: String,
    },
    /// Underlying operating system I/O error.
    IoError(io::Error),
    /// Placeholder error for staged routines awaiting Stage 2 implementation.
    NotImplemented {
        /// Fully qualified routine name.
        routine: &'static str,
    },
}

impl fmt::Display for DepositbetaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput { context } => {
                write!(f, "empty input in {context}")
            }
            Self::DimensionMismatch {
                expected,
                actual,
                context,
            } => {
                write!(
                    f,
                    "dimension mismatch in {context}: expected {expected}, got {actual}"
                )
            }
            Self::InvalidParameter { name, message } => {
                write!(f, "invalid parameter `{name}`: {message}")
            }
            Self::NonFiniteValue { field, index } => {
                write!(f, "non-finite f64 value in `{field}` at index {index}")
            }
            Self::RankDeficient {
                rank,
                expected_rank,
                context,
            } => {
                write!(
                    f,
                    "rank-deficient matrix in {context}: numerical rank {rank} < expected {expected_rank}"
                )
            }
            Self::InsufficientDegreesOfFreedom {
                n_obs,
                n_params,
                n_fe,
                detail,
            } => {
                write!(
                    f,
                    "insufficient degrees of freedom (N={n_obs}, K={n_params}, K_FE={n_fe}): {detail}"
                )
            }
            Self::ConvergenceFailure {
                algorithm,
                iterations,
                residual,
                tolerance,
            } => {
                write!(
                    f,
                    "{algorithm} failed to converge after {iterations} iterations (residual={residual:.3e}, tol={tolerance:.3e})"
                )
            }
            Self::NumericalInstability { context, detail } => {
                write!(f, "numerical instability in {context}: {detail}")
            }
            Self::ParseError {
                line,
                column,
                detail,
            } => {
                write!(f, "parse error at line {line}, column `{column}`: {detail}")
            }
            Self::IoError(err) => write!(f, "I/O error: {err}"),
            Self::NotImplemented { routine } => {
                write!(f, "routine `{routine}` is not yet implemented")
            }
        }
    }
}

impl std::error::Error for DepositbetaError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::IoError(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for DepositbetaError {
    fn from(err: io::Error) -> Self {
        Self::IoError(err)
    }
}
