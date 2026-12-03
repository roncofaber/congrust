use crate::alignment::periodic_transposed;
use crate::blocks::cell::Cell;
use crate::blocks::geometry::centroid;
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

    /// Whether the alignments follow the periodic convention, where the translation is not a centroid and the diagonal of `all_pairs` has translation zero.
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

    /// Turns the result of aligning `B` onto `A` into the result of aligning `A` onto `B`;
    /// `reference` is the raw coordinates of `B`, the reference of the returned alignment.
    fn transposed(&self, forward: &Alignment, reference: &[Point]) -> Result<Alignment> {
        if let Some(cell) = self.periodic_cell() {
            return periodic_transposed(forward, cell);
        }
        let r = &forward.rotation;
        let rotation = std::array::from_fn(|i| std::array::from_fn(|j| r[j][i]));
        let mut transposed = Alignment::new(
            forward.distance,
            rotation,
            centroid(reference),
            forward.inverted,
            forward.permutation.inverse()?,
        )
        .with_source(forward.source);
        transposed.lower_bound = forward.lower_bound;
        transposed.certified = forward.certified;
        Ok(transposed)
    }
}
