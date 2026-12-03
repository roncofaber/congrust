#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    #[error("shape mismatch: expected {expected} atoms, found {found}")]
    ShapeMismatch { expected: usize, found: usize },
    #[error("invalid groups: {0}")]
    InvalidGroups(String),
    #[error("empty structure")]
    Empty,
    #[error("coordinates contain NaN or infinity")]
    NonFinite,
    #[error("coordinates are too large in magnitude")]
    OutOfRange,
    #[error("cannot allocate {bytes} bytes")]
    OutOfMemory { bytes: usize },
    #[error("invalid cost: {0}")]
    InvalidCost(String),
    #[error("invalid parameter: {0}")]
    InvalidParameter(String),
    #[error("degenerate input: {0}")]
    Degenerate(String),
    #[error("incomplete search: {0}")]
    Incomplete(String),
    #[error("could not build thread pool: {0}")]
    ThreadPool(String),
    #[error("structure {index}: {error}")]
    Structure { index: usize, error: Box<Error> },
    #[error("others[{index}]: {error}")]
    Other { index: usize, error: Box<Error> },
}

impl From<std::convert::Infallible> for Error {
    fn from(never: std::convert::Infallible) -> Self {
        match never {}
    }
}

pub type Result<T> = std::result::Result<T, Error>;
