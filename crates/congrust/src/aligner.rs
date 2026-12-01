use crate::groups::Groups;
use crate::{Alignment, Point, Result};

pub trait Aligner: Sync {
    type Prepared: Send + Sync;
    type Workspace: Send;

    fn groups(&self) -> &Groups;
    fn prepare(&self, structure: &[Point]) -> Result<Self::Prepared>;
    fn workspace(&self) -> Self::Workspace;
    fn align_prepared(
        &self,
        reference: &Self::Prepared,
        target: &Self::Prepared,
        ws: &mut Self::Workspace,
    ) -> Alignment;

    fn align(&self, reference: &[Point], target: &[Point]) -> Result<Alignment> {
        let reference = self.prepare(reference)?;
        let target = self.prepare(target)?;
        let mut ws = self.workspace();
        Ok(self.align_prepared(&reference, &target, &mut ws))
    }
}
