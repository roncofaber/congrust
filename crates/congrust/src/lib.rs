pub mod aligner;
pub mod alignment;
pub mod batch;
pub mod blocks;
pub mod common_alignment;
pub mod error;
pub mod methods;
pub mod structure;
pub mod sub_alignment;

pub use aligner::Aligner;
pub use alignment::{Alignment, Permutation, Source};
pub use batch::{Alignments, BatchOptions};
pub use common_alignment::{CommonAlignment, Side};
pub use error::{Error, Result};
pub use methods::{
    AnyAligner, BestOf, BranchBoundAlign, CommonMethod, CommonSearch, CommonSearchWorkspace,
    FrameAlign, IterativeAlign, MotifSearch, MotifWorkspace, PeriodicAlign, PeriodicMethod,
    SphericalAlign,
};
pub use structure::{Label, Structure};
pub use sub_alignment::SubAlignment;

pub type Point = [f64; 3];
