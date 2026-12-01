pub mod alignment;
pub mod assignment;
pub mod error;
pub mod geometry;
pub mod groups;
pub mod kabsch;

pub use alignment::{Alignment, Permutation};
pub use error::{Error, Result};

pub type Point = [f64; 3];
