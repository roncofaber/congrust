pub mod aligner;
pub mod alignment;
pub mod batch;
pub mod blocks;
pub mod common_match;
pub mod error;
pub mod methods;
pub mod motif_match;
pub mod structure;

#[cfg(test)]
mod tests;

pub use aligner::Aligner;
pub use alignment::{Alignment, Permutation, Source};
pub use batch::{Alignments, AlignmentsParts, BatchOptions};
pub use blocks::cell::Cell;
pub use common_match::{CommonMatch, Side};
pub use error::{Error, Result};
pub use methods::{
    AnyAligner, BestOf, BranchBoundAlign, CommonMethod, CommonSearch, FrameAlign, IterativeAlign,
    MotifSearch, PeriodicAlign, PeriodicMethod, SphericalAlign,
};
pub use motif_match::MotifMatch;
pub use structure::{Label, Structure};

pub type Point = [f64; 3];
