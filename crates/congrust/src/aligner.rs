use crate::blocks::cell::Cell;
use crate::blocks::groups::Groups;
use crate::{Alignment, Point, Result};

pub trait Aligner: Sync {
    type Prepared: Send + Sync;
    type Workspace: Send;

    fn groups(&self) -> &Groups;

    /// Whether aligning `B` onto `A` gives the transpose of aligning `A` onto `B`; batch `all_pairs` aligns each pair once only for symmetric methods and takes the better direction otherwise.
    fn symmetric(&self) -> bool {
        true
    }

    /// Whether the alignments follow the periodic convention, whose results store their cell.
    fn periodic(&self) -> bool {
        self.periodic_cell().is_some()
    }

    /// The cell of a periodic method.
    fn periodic_cell(&self) -> Option<&Cell> {
        None
    }
    fn prepare(&self, structure: &[Point]) -> Result<Self::Prepared>;
    fn workspace(&self) -> Self::Workspace;
    fn align_prepared(
        &self,
        reference: &Self::Prepared,
        target: &Self::Prepared,
        ws: &mut Self::Workspace,
    ) -> Result<Alignment>;

    fn align(&self, reference: &[Point], target: &[Point]) -> Result<Alignment> {
        let reference = self.prepare(reference)?;
        let target = self.prepare(target)?;
        let mut ws = self.workspace();
        self.align_prepared(&reference, &target, &mut ws)
    }

    /// Turns the result of aligning `B` onto `A` into the result of aligning `A` onto `B`.
    fn transposed(&self, forward: &Alignment) -> Result<Alignment> {
        forward.inverse()
    }
}
