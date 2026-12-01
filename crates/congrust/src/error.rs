#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum Error {
    #[error("shape mismatch: expected {expected} atoms, found {found}")]
    ShapeMismatch { expected: usize, found: usize },
    #[error("invalid groups: {0}")]
    InvalidGroups(String),
    #[error("empty structure")]
    Empty,
    #[error("coordinates contain NaN or infinity")]
    NonFinite,
    #[error("invalid cost: {0}")]
    InvalidCost(String),
    #[error("could not build thread pool: {0}")]
    ThreadPool(String),
}

pub type Result<T> = std::result::Result<T, Error>;
