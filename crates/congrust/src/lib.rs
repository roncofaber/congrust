pub mod aligner;
pub mod alignment;
pub mod batch;
pub mod blocks;
pub mod common_alignment;
pub mod error;
pub mod methods;
pub mod sub_alignment;

pub use aligner::Aligner;
pub use alignment::{Alignment, Permutation, Source};
pub use blocks::groups::Groups;
pub use common_alignment::{CommonAlignment, Side};
pub use error::{Error, Result};
pub use methods::{
    BestOf, BranchBoundAlign, CommonMethod, CommonSearch, CommonSearchWorkspace, FrameAlign,
    HarmonicAlign, IterativeAlign, MotifSearch, MotifWorkspace, PeriodicAlign, PeriodicMethod,
    SphericalAlign,
};
pub use sub_alignment::SubAlignment;

pub type Point = [f64; 3];
