//! Alignment of atomic structures: the translation, rotation, optional inversion and atom permutation that bring one structure onto another.
//!
//! Every method implements [`Aligner`] (`align`, `align_many`, `pairwise`) on [`Structure`] values that borrow their positions:
//!
//! ```
//! use congrust::{Aligner, IterativeAlign, Structure};
//!
//! fn main() -> congrust::Result<()> {
//!     let reference = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.5, 0.0], [0.0, 0.0, 2.0]];
//!     let labels = ["O", "H", "H", "H"];
//!     // The target is the reference rotated by 90 degrees about z, with its atoms listed in another order.
//!     let target = [[-1.5, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0], [0.0, 0.0, 0.0]];
//!     let target_labels = ["H", "H", "H", "O"];
//!
//!     let reference = Structure::new(&reference).with_labels(&labels)?;
//!     let target_structure = Structure::new(&target).with_labels(&target_labels)?;
//!
//!     let aligner = IterativeAlign::new().with_max_iter(100)?;
//!     let alignment = aligner.align(&reference, &target_structure)?;
//!     println!("distance {:.3e}, rmsd {:.3e}", alignment.distance(), alignment.rmsd());
//!
//!     let moved = alignment.apply(&target)?;
//!     println!("first atom moved to {:?}", moved[0]);
//!     Ok(())
//! }
//! ```
//!
//! Aligners: [`IterativeAlign`], [`SphericalAlign`], [`FrameAlign`], [`BranchBoundAlign`], [`BestOf`] and [`PeriodicAlign`]. [`MotifSearch`] finds a smaller structure inside a larger one and [`CommonSearch`] the largest common part of two structures. [`rotation`] gives Wigner D matrices. Conventions are in the [documentation](https://github.com/roncofaber/congrust/blob/main/docs/README.md) and the papers each method builds on in the [README](https://github.com/roncofaber/congrust#references).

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
