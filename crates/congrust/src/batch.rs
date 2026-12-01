use rayon::prelude::*;

use crate::geometry::centroid;
use crate::{Aligner, Alignment, Error, Point, Result};

#[derive(Debug, Clone, Copy)]
pub struct StructureSet<'a> {
    pub coords: &'a [Point],
    pub n_atoms: usize,
}

impl<'a> StructureSet<'a> {
    pub fn new(coords: &'a [Point], n_atoms: usize) -> Result<Self> {
        if n_atoms == 0 {
            return Err(Error::Empty);
        }
        if !coords.len().is_multiple_of(n_atoms) {
            return Err(Error::ShapeMismatch {
                expected: n_atoms,
                found: coords.len() % n_atoms,
            });
        }
        Ok(StructureSet { coords, n_atoms })
    }

    pub fn len(&self) -> usize {
        self.coords.len() / self.n_atoms
    }

    pub fn is_empty(&self) -> bool {
        self.coords.is_empty()
    }

    pub fn get(&self, i: usize) -> &'a [Point] {
        &self.coords[i * self.n_atoms..(i + 1) * self.n_atoms]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Output {
    Full,
    DistancesOnly,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BatchResult {
    pub shape: (usize, usize),
    pub n_atoms: usize,
    pub distance: Vec<f64>,
    pub rotation: Vec<[[f64; 3]; 3]>,
    pub translation: Vec<Point>,
    pub inverted: Vec<bool>,
    pub permutation: Vec<u32>,
}

impl BatchResult {
    fn new(shape: (usize, usize), n_atoms: usize, out: Output) -> Self {
        let cells = shape.0 * shape.1;
        let full = out == Output::Full;
        BatchResult {
            shape,
            n_atoms,
            distance: vec![0.0; cells],
            rotation: if full {
                vec![[[0.0; 3]; 3]; cells]
            } else {
                Vec::new()
            },
            translation: if full {
                vec![[0.0; 3]; cells]
            } else {
                Vec::new()
            },
            inverted: if full { vec![false; cells] } else { Vec::new() },
            permutation: if full {
                vec![0; cells * n_atoms]
            } else {
                Vec::new()
            },
        }
    }
}

type FullSlot<'a> = (
    &'a mut [[f64; 3]; 3],
    &'a mut Point,
    &'a mut bool,
    &'a mut [u32],
);

struct Slot<'a> {
    distance: &'a mut f64,
    full: Option<FullSlot<'a>>,
}

impl Slot<'_> {
    fn write(self, a: &Alignment) {
        *self.distance = a.distance;
        if let Some((rotation, translation, inverted, permutation)) = self.full {
            *rotation = a.rotation;
            *translation = a.translation;
            *inverted = a.inverted;
            permutation.copy_from_slice(&a.permutation.0);
        }
    }

    fn write_identity(self, centre: Point) {
        *self.distance = 0.0;
        if let Some((rotation, translation, inverted, permutation)) = self.full {
            *rotation = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            *translation = centre;
            *inverted = false;
            for (k, p) in permutation.iter_mut().enumerate() {
                *p = k as u32;
            }
        }
    }

    fn write_copy(self, source: &BatchResult, k: usize) {
        *self.distance = source.distance[k];
        if let Some((rotation, translation, inverted, permutation)) = self.full {
            *rotation = source.rotation[k];
            *translation = source.translation[k];
            *inverted = source.inverted[k];
            let n = source.n_atoms;
            permutation.copy_from_slice(&source.permutation[k * n..(k + 1) * n]);
        }
    }

    fn write_transposed(self, source: &BatchResult, k: usize, centre: Point) {
        *self.distance = source.distance[k];
        if let Some((rotation, translation, inverted, permutation)) = self.full {
            let r = &source.rotation[k];
            for (i, row) in rotation.iter_mut().enumerate() {
                for (j, x) in row.iter_mut().enumerate() {
                    *x = r[j][i];
                }
            }
            *translation = centre;
            *inverted = source.inverted[k];
            let n = source.n_atoms;
            for (a, &p) in source.permutation[k * n..(k + 1) * n].iter().enumerate() {
                permutation[p as usize] = a as u32;
            }
        }
    }
}

fn fill<W: Send>(
    result: &mut BatchResult,
    init: impl Fn() -> W + Sync + Send,
    f: impl Fn(usize, &mut W, Slot) + Sync + Send,
) {
    let n = result.n_atoms;
    let BatchResult {
        distance,
        rotation,
        translation,
        inverted,
        permutation,
        ..
    } = result;
    if rotation.is_empty() {
        distance
            .par_iter_mut()
            .enumerate()
            .for_each_init(init, |w, (cell, d)| {
                f(
                    cell,
                    w,
                    Slot {
                        distance: d,
                        full: None,
                    },
                )
            });
    } else {
        distance
            .par_iter_mut()
            .zip(rotation.par_iter_mut())
            .zip(translation.par_iter_mut())
            .zip(inverted.par_iter_mut())
            .zip(permutation.par_chunks_mut(n))
            .enumerate()
            .for_each_init(init, |w, (cell, ((((d, r), t), i), p))| {
                f(
                    cell,
                    w,
                    Slot {
                        distance: d,
                        full: Some((r, t, i, p)),
                    },
                )
            });
    }
}

fn in_pool<T: Send>(threads: Option<usize>, f: impl FnOnce() -> T + Send) -> Result<T> {
    match threads {
        None => Ok(f()),
        Some(n) => {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .map_err(|e| Error::ThreadPool(e.to_string()))?;
            Ok(pool.install(f))
        }
    }
}

fn check_set<A: Aligner>(m: &A, set: &StructureSet) -> Result<()> {
    let expected = m.groups().n_atoms();
    if set.n_atoms != expected {
        return Err(Error::ShapeMismatch {
            expected,
            found: set.n_atoms,
        });
    }
    Ok(())
}

fn prepare_all<A: Aligner>(m: &A, set: &StructureSet) -> Result<Vec<A::Prepared>> {
    (0..set.len())
        .into_par_iter()
        .map(|i| m.prepare(set.get(i)))
        .collect()
}

fn run_grid<A: Aligner>(
    m: &A,
    references: &[A::Prepared],
    targets: &[A::Prepared],
    out: Output,
) -> BatchResult {
    let n_cols = targets.len();
    let mut result = BatchResult::new((references.len(), n_cols), m.groups().n_atoms(), out);
    fill(
        &mut result,
        || m.workspace(),
        |cell, ws, slot| {
            let (i, j) = (cell / n_cols, cell % n_cols);
            slot.write(&m.align_prepared(&references[i], &targets[j], ws));
        },
    );
    result
}

pub fn one_to_many<A: Aligner>(
    m: &A,
    reference: &[Point],
    targets: &StructureSet,
    out: Output,
    threads: Option<usize>,
) -> Result<BatchResult> {
    check_set(m, targets)?;
    let reference = m.prepare(reference)?;
    in_pool(threads, || {
        let targets = prepare_all(m, targets)?;
        Ok(run_grid(m, std::slice::from_ref(&reference), &targets, out))
    })?
}

pub fn many_to_many<A: Aligner>(
    m: &A,
    references: &StructureSet,
    targets: &StructureSet,
    out: Output,
    threads: Option<usize>,
) -> Result<BatchResult> {
    check_set(m, references)?;
    check_set(m, targets)?;
    in_pool(threads, || {
        let references = prepare_all(m, references)?;
        let targets = prepare_all(m, targets)?;
        Ok(run_grid(m, &references, &targets, out))
    })?
}

pub fn all_pairs<A: Aligner>(
    m: &A,
    set: &StructureSet,
    out: Output,
    threads: Option<usize>,
) -> Result<BatchResult> {
    check_set(m, set)?;
    in_pool(threads, || {
        let prepared = prepare_all(m, set)?;
        let n = prepared.len();
        let n_atoms = m.groups().n_atoms();
        let starts: Vec<usize> = (0..=n).map(|i| i * n - i * (i + 1) / 2).collect();
        let tri_index = |i: usize, j: usize| starts[i] + (j - i - 1);
        let mut triangle = BatchResult::new((1, starts[n]), n_atoms, out);
        fill(
            &mut triangle,
            || m.workspace(),
            |k, ws, slot| {
                let i = starts.partition_point(|&s| s <= k) - 1;
                let j = i + 1 + (k - starts[i]);
                slot.write(&m.align_prepared(&prepared[i], &prepared[j], ws));
            },
        );
        let mut result = BatchResult::new((n, n), n_atoms, out);
        fill(
            &mut result,
            || (),
            |cell, _, slot| {
                let (i, j) = (cell / n, cell % n);
                match i.cmp(&j) {
                    std::cmp::Ordering::Equal => slot.write_identity(centroid(set.get(i))),
                    std::cmp::Ordering::Less => slot.write_copy(&triangle, tri_index(i, j)),
                    std::cmp::Ordering::Greater => {
                        slot.write_transposed(&triangle, tri_index(j, i), centroid(set.get(i)))
                    }
                }
            },
        );
        Ok(result)
    })?
}
