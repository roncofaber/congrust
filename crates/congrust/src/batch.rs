use rayon::prelude::*;

use crate::geometry::centroid;
use crate::{Aligner, Alignment, Error, Permutation, Point, Result};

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
        if coords.len() % n_atoms != 0 {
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
            rotation: if full { vec![[[0.0; 3]; 3]; cells] } else { Vec::new() },
            translation: if full { vec![[0.0; 3]; cells] } else { Vec::new() },
            inverted: if full { vec![false; cells] } else { Vec::new() },
            permutation: if full { vec![0; cells * n_atoms] } else { Vec::new() },
        }
    }

    fn set(&mut self, cell: usize, a: &Alignment) {
        self.distance[cell] = a.distance;
        if self.rotation.is_empty() {
            return;
        }
        let n = self.n_atoms;
        self.rotation[cell] = a.rotation;
        self.translation[cell] = a.translation;
        self.inverted[cell] = a.inverted;
        self.permutation[cell * n..(cell + 1) * n].copy_from_slice(&a.permutation.0);
    }

    fn set_transposed(&mut self, cell: usize, a: &Alignment, centre: Point) {
        self.distance[cell] = a.distance;
        if self.rotation.is_empty() {
            return;
        }
        let n = self.n_atoms;
        let r = &a.rotation;
        let mut rt = [[0.0; 3]; 3];
        for (i, row) in rt.iter_mut().enumerate() {
            for (j, x) in row.iter_mut().enumerate() {
                *x = r[j][i];
            }
        }
        self.rotation[cell] = rt;
        self.translation[cell] = centre;
        self.inverted[cell] = a.inverted;
        self.permutation[cell * n..(cell + 1) * n].copy_from_slice(&a.permutation.inverse().0);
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

fn align_pairs<A: Aligner>(
    m: &A,
    references: &[A::Prepared],
    targets: &[A::Prepared],
    pairs: &[(usize, usize)],
) -> Vec<Alignment> {
    pairs
        .par_iter()
        .map_init(
            || m.workspace(),
            |ws, &(i, j)| m.align_prepared(&references[i], &targets[j], ws),
        )
        .collect()
}

fn grid(n_rows: usize, n_cols: usize) -> Vec<(usize, usize)> {
    (0..n_rows)
        .flat_map(|i| (0..n_cols).map(move |j| (i, j)))
        .collect()
}

fn run_grid<A: Aligner>(
    m: &A,
    references: &[A::Prepared],
    targets: &[A::Prepared],
    out: Output,
) -> BatchResult {
    let pairs = grid(references.len(), targets.len());
    let alignments = align_pairs(m, references, targets, &pairs);
    let mut result = BatchResult::new(
        (references.len(), targets.len()),
        m.groups().n_atoms(),
        out,
    );
    for (cell, a) in alignments.iter().enumerate() {
        result.set(cell, a);
    }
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
        let pairs: Vec<(usize, usize)> = (0..n)
            .flat_map(|i| ((i + 1)..n).map(move |j| (i, j)))
            .collect();
        let alignments = align_pairs(m, &prepared, &prepared, &pairs);
        let mut result = BatchResult::new((n, n), m.groups().n_atoms(), out);
        let identity = Alignment {
            distance: 0.0,
            rotation: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            translation: [0.0; 3],
            inverted: false,
            permutation: Permutation::identity(m.groups().n_atoms()),
        };
        for i in 0..n {
            let diagonal = Alignment {
                translation: centroid(set.get(i)),
                ..identity.clone()
            };
            result.set(i * n + i, &diagonal);
        }
        for (&(i, j), a) in pairs.iter().zip(&alignments) {
            result.set(i * n + j, a);
            result.set_transposed(j * n + i, a, centroid(set.get(j)));
        }
        Ok(result)
    })?
}
