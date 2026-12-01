pub mod alignment;
pub mod error;
pub mod geometry;
pub mod kabsch;

pub use alignment::{Alignment, Permutation};
pub use error::{Error, Result};

pub type Point = [f64; 3];
