use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use crate::blocks::cell::Cell;
use crate::blocks::groups::Groups;
use crate::structure::Canonical;
use crate::{Alignment, Error, Point, Result, Structure};

/// Aligns one structure onto another; atoms pair only within equal labels.
pub trait Aligner: Sync {
    fn align(&self, reference: &Structure, target: &Structure) -> Result<Alignment>;
}

/// The group-parameterised kernels that the batch functions drive; the public aligners wrap them.
#[doc(hidden)]
pub trait GroupAligner: Sync {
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

/// A kernel that can be rebuilt for another composition of the atoms.
#[doc(hidden)]
pub trait Recompose: Clone + Send + Sync {
    /// The same settings over `groups`, and over `cell` for periodic kernels.
    fn recompose(&self, groups: Groups, cell: Option<&Cell>) -> Result<Self>;
}

/// Builder methods of a public aligner that rebuild the kernel template; `plain` ones cannot fail, `checked` ones return the kernel's validation error.
macro_rules! builders {
    ($aligner:ty; plain { $($plain:ident($pa:ident: $pt:ty)),* $(,)? } checked { $($checked:ident($ca:ident: $ct:ty)),* $(,)? }) => {
        impl $aligner {
            $(pub fn $plain(self, $pa: $pt) -> Self {
                self.map(|kernel| kernel.$plain($pa))
            })*
            $(pub fn $checked(self, $ca: $ct) -> Result<Self> {
                self.try_map(|kernel| kernel.$checked($ca))
            })*
        }
    };
}
pub(crate) use builders;

type Key = (Vec<u32>, Option<[u64; 9]>);

const CACHE_LIMIT: usize = 256;

/// An aligner over labelled structures: a kernel template whose group-parameterised copies are cached per composition, so repeated calls with the same label counts do not rebuild tables.
#[doc(hidden)]
pub struct Labelled<K: Recompose + GroupAligner> {
    template: K,
    cache: Mutex<HashMap<Key, Arc<K>>>,
}

impl<K: Recompose + GroupAligner> Clone for Labelled<K> {
    fn clone(&self) -> Self {
        Labelled::from_kernel(self.template.clone())
    }
}

impl<K: Recompose + GroupAligner + std::fmt::Debug> std::fmt::Debug for Labelled<K> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Labelled")
            .field("template", &self.template)
            .finish_non_exhaustive()
    }
}

impl<K: Recompose + GroupAligner> Labelled<K> {
    /// Wraps `template`, whose own groups are ignored.
    #[doc(hidden)]
    pub fn from_kernel(template: K) -> Self {
        Labelled {
            template,
            cache: Mutex::new(HashMap::new()),
        }
    }

    pub(crate) fn template(&self) -> &K {
        &self.template
    }

    pub(crate) fn map(self, f: impl FnOnce(K) -> K) -> Self {
        Labelled::from_kernel(f(self.template))
    }

    pub(crate) fn try_map(self, f: impl FnOnce(K) -> Result<K>) -> Result<Self> {
        Ok(Labelled::from_kernel(f(self.template)?))
    }

    fn kernel(&self, canonical: &Canonical) -> Result<Arc<K>> {
        let cell_bits = canonical.cell.as_ref().map(|cell| {
            let mut bits = [0u64; 9];
            for (slot, x) in bits.iter_mut().zip(cell.lattice().iter().flatten()) {
                *slot = x.to_bits();
            }
            bits
        });
        let key = (canonical.ids.clone(), cell_bits);
        if let Some(found) = self
            .cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
        {
            return Ok(Arc::clone(found));
        }
        let built = Arc::new(
            self.template
                .recompose(canonical.groups(), canonical.cell.as_ref())?,
        );
        let mut cache = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
        if cache.len() >= CACHE_LIMIT {
            cache.clear();
        }
        cache.insert(key, Arc::clone(&built));
        Ok(built)
    }
}

impl<K: Recompose + GroupAligner> Aligner for Labelled<K> {
    fn align(&self, reference: &Structure, target: &Structure) -> Result<Alignment> {
        let canonical = Canonical::new(reference, target)?;
        match (
            GroupAligner::periodic(&self.template),
            canonical.cell.is_some(),
        ) {
            (true, false) => {
                return Err(Error::InvalidParameter(
                    "a periodic method needs a cell on both structures".into(),
                ))
            }
            (false, true) => return Err(Error::InvalidParameter(
                "this method does not use a cell; use a periodic method for structures with one"
                    .into(),
            )),
            _ => {}
        }
        let kernel = self.kernel(&canonical)?;
        let found = kernel.align(canonical.reference, &canonical.target)?;
        Ok(canonical.restore(found))
    }
}
