pub mod alignment;
pub mod error;
pub mod geometry;

pub use alignment::{Alignment, Permutation};
pub use error::{Error, Result};

pub type Point = [f64; 3];
