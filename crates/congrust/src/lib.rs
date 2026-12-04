mod aligner;
mod alignment;
mod batch;
mod blocks;
mod common_match;
mod error;
mod methods;
mod motif_match;
pub mod rotation;
mod structure;

#[cfg(test)]
mod test_util;
#[cfg(test)]
mod tests;

pub use aligner::Aligner;
pub use alignment::{Alignment, Permutation, Source};
pub use batch::{Alignments, AlignmentsParts, BatchOptions};
pub use blocks::assignment::solve as linear_assignment;
pub use blocks::cell::Cell;
pub use blocks::kabsch::fit as kabsch;
pub use common_match::{CommonMatch, Side};
pub use error::{Error, Result};
pub use methods::{
    AnyAligner, BestOf, BranchBoundAlign, CommonMethod, CommonSearch, FrameAlign, IterativeAlign,
    MotifSearch, PeriodicAlign, PeriodicMethod, Seed, SphericalAlign,
};
pub use motif_match::MotifMatch;
pub use structure::{Label, Structure};

pub type Point = [f64; 3];
