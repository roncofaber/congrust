use crate::blocks::cell::Cell;
use crate::blocks::geometry::centered;
use crate::{Error, Point, Result};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Permutation(pub Vec<u32>);

impl Permutation {
    pub const UNMATCHED: u32 = u32::MAX;

    pub fn identity(n: usize) -> Self {
        Permutation((0..n as u32).collect())
    }

    pub fn inverse(&self) -> Result<Permutation> {
        let n = self.0.len();
        let mut inv = vec![Self::UNMATCHED; n];
        for (i, &p) in self.0.iter().enumerate() {
            match inv.get_mut(p as usize) {
                Some(slot) if *slot == Self::UNMATCHED => *slot = i as u32,
                _ => {
                    return Err(Error::InvalidParameter(format!(
                        "permutation is not a bijection on 0..{n}: entry {i} is {p}"
                    )))
                }
            }
        }
        Ok(Permutation(inv))
    }
}

/// Where the winning start of an alignment came from.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    PrincipalAxes,
    Identity,
    GridPeak { rank: u32, refined: bool },
    Frame { rank: u32 },
    Fallback,
    Direct,
    Clique { rank: u32 },
    BranchBound,
    TranslationPeak { rank: u32 },
}

impl Source {
    /// Stable code used in batch results: 0 principal axes, 1 identity, 2 grid peak, 3 refined grid peak, 4 frame, 5 fallback, 6 direct fit of atoms already in matching order, 7 clique of the exact common part search, 8 branch and bound search, 9 translation peak of a periodic Fourier search.
    pub fn code(&self) -> u8 {
        match self {
            Source::PrincipalAxes => 0,
            Source::Identity => 1,
            Source::GridPeak { refined: false, .. } => 2,
            Source::GridPeak { refined: true, .. } => 3,
            Source::Frame { .. } => 4,
            Source::Fallback => 5,
            Source::Direct => 6,
            Source::Clique { .. } => 7,
            Source::BranchBound => 8,
            Source::TranslationPeak { .. } => 9,
        }
    }

    pub fn rank(&self) -> Option<u32> {
        match self {
            Source::GridPeak { rank, .. }
            | Source::Frame { rank }
            | Source::Clique { rank }
            | Source::TranslationPeak { rank } => Some(*rank),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Alignment {
    pub distance: f64,
    pub rotation: [[f64; 3]; 3],
    pub translation: Point,
    pub inverted: bool,
    pub permutation: Permutation,
    pub source: Source,
    /// A proven lower bound on the distance of the best alignment, when the method computes one.
    pub lower_bound: Option<f64>,
    /// Whether `lower_bound` is within the method's tolerance of `distance`, so `distance` is the global minimum up to that tolerance.
    pub certified: bool,
    /// Whether the alignment follows the periodic convention `wrap(s R target + t)[perm]` compared by minimum image, applied with `PeriodicAlign::apply` because it needs the cell.
    pub periodic: bool,
}

impl Alignment {
    pub fn new(
        distance: f64,
        rotation: [[f64; 3]; 3],
        translation: Point,
        inverted: bool,
        permutation: Permutation,
    ) -> Self {
        Alignment {
            distance,
            rotation,
            translation,
            inverted,
            permutation,
            source: Source::Identity,
            lower_bound: None,
            certified: false,
            periodic: false,
        }
    }

    pub fn with_periodic(mut self, periodic: bool) -> Self {
        self.periodic = periodic;
        self
    }

    pub fn with_certificate(mut self, lower_bound: f64, certified: bool) -> Self {
        self.lower_bound = Some(lower_bound);
        self.certified = certified;
        self
    }

    pub fn with_source(mut self, source: Source) -> Self {
        self.source = source;
        self
    }

    pub fn apply(&self, target: &[Point]) -> Result<Vec<Point>> {
        if self.periodic {
            return Err(Error::InvalidParameter(
                "a periodic alignment needs the cell; use PeriodicAlign::apply".into(),
            ));
        }
        if target.len() != self.permutation.0.len() {
            return Err(Error::ShapeMismatch {
                expected: self.permutation.0.len(),
                found: target.len(),
            });
        }
        let (centred, _) = centered(target);
        let s = if self.inverted { -1.0 } else { 1.0 };
        let r = &self.rotation;
        self.permutation
            .0
            .iter()
            .map(|&j| {
                let Some(p) = centred.get(j as usize) else {
                    return Err(Error::InvalidParameter(format!(
                        "permutation index {j} is outside the {} target atoms",
                        target.len()
                    )));
                };
                let mut out = [0.0; 3];
                for (k, o) in out.iter_mut().enumerate() {
                    *o = s * (r[k][0] * p[0] + r[k][1] * p[1] + r[k][2] * p[2])
                        + self.translation[k];
                }
                Ok(out)
            })
            .collect()
    }

    pub fn rmsd(&self, n_atoms: usize) -> f64 {
        self.distance / (n_atoms as f64).sqrt()
    }
}

/// The alignment of the reference onto the target that undoes `forward`: `R^T`, `s`, `t' = -s R^T t` wrapped to [-L/2, L/2) in `cell`, and the inverse permutation.
pub(crate) fn periodic_transposed(forward: &Alignment, cell: &Cell) -> Result<Alignment> {
    let r = &forward.rotation;
    let rotation = std::array::from_fn(|i| std::array::from_fn(|j| r[j][i]));
    let s = if forward.inverted { -1.0 } else { 1.0 };
    let t = forward.translation;
    let translation = cell.wrap_centered(std::array::from_fn(|i| {
        -s * (r[0][i] * t[0] + r[1][i] * t[1] + r[2][i] * t[2])
    }));
    let mut transposed = Alignment::new(
        forward.distance,
        rotation,
        translation,
        forward.inverted,
        forward.permutation.inverse()?,
    )
    .with_source(forward.source)
    .with_periodic(true);
    transposed.lower_bound = forward.lower_bound;
    transposed.certified = forward.certified;
    Ok(transposed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::geometry::centroid;
    use approx::assert_abs_diff_eq;
    use rand::seq::SliceRandom;
    use rand::SeedableRng;

    const REFERENCE: [Point; 4] = [
        [2.0, 1.0, -1.0],
        [1.0, 3.0, -1.0],
        [1.0, 1.0, 2.0],
        [0.0, -1.0, -4.0],
    ];
    const RZ: [[f64; 3]; 3] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];

    fn check_roundtrip(inverted: bool) {
        let s = if inverted { -1.0 } else { 1.0 };
        let perm = Permutation(vec![1, 2, 0, 3]);
        let c_ref = centroid(&REFERENCE);
        let offset = [5.0, 5.0, 5.0];
        let mut target = vec![[0.0; 3]; 4];
        for (i, p) in REFERENCE.iter().enumerate() {
            let d = [p[0] - c_ref[0], p[1] - c_ref[1], p[2] - c_ref[2]];
            let mut t = [0.0; 3];
            for (k, tk) in t.iter_mut().enumerate() {
                *tk = s * (RZ[0][k] * d[0] + RZ[1][k] * d[1] + RZ[2][k] * d[2]) + offset[k];
            }
            target[perm.0[i] as usize] = t;
        }
        let alignment = Alignment {
            distance: 0.0,
            rotation: RZ,
            translation: c_ref,
            inverted,
            permutation: perm,
            source: Source::Identity,
            lower_bound: None,
            certified: false,
            periodic: false,
        };
        let aligned = alignment.apply(&target).unwrap();
        for (a, r) in aligned.iter().zip(REFERENCE.iter()) {
            for k in 0..3 {
                assert_abs_diff_eq!(a[k], r[k], epsilon = 1e-12);
            }
        }
    }

    #[test]
    fn apply_follows_convention() {
        check_roundtrip(false);
    }

    #[test]
    fn apply_with_inversion_negates_before_rotation() {
        check_roundtrip(true);
    }

    #[test]
    fn source_codes_and_ranks() {
        let sources = [
            (Source::PrincipalAxes, 0, None),
            (Source::Identity, 1, None),
            (
                Source::GridPeak {
                    rank: 4,
                    refined: false,
                },
                2,
                Some(4),
            ),
            (
                Source::GridPeak {
                    rank: 0,
                    refined: true,
                },
                3,
                Some(0),
            ),
            (Source::Frame { rank: 2 }, 4, Some(2)),
            (Source::Fallback, 5, None),
            (Source::Direct, 6, None),
            (Source::Clique { rank: 3 }, 7, Some(3)),
            (Source::BranchBound, 8, None),
            (Source::TranslationPeak { rank: 5 }, 9, Some(5)),
        ];
        for (source, code, rank) in sources {
            assert_eq!(source.code(), code);
            assert_eq!(source.rank(), rank);
        }
    }

    #[test]
    fn apply_and_inverse_reject_invalid_permutations() {
        let alignment =
            |perm: Vec<u32>| Alignment::new(0.0, RZ, [0.0; 3], false, Permutation(perm));
        let short = alignment(vec![0, 1, 2, 3]).apply(&REFERENCE[..3]);
        assert!(matches!(short, Err(Error::ShapeMismatch { .. })));
        let unmatched = alignment(vec![0, 1, 2, Permutation::UNMATCHED]);
        assert!(matches!(
            unmatched.apply(&REFERENCE),
            Err(Error::InvalidParameter(_))
        ));
        assert!(matches!(
            unmatched.permutation.inverse(),
            Err(Error::InvalidParameter(_))
        ));
        assert!(matches!(
            Permutation(vec![0, 1, 1, 3]).inverse(),
            Err(Error::InvalidParameter(_))
        ));
    }

    #[test]
    fn apply_rejects_periodic_alignments() {
        let periodic =
            Alignment::new(0.0, RZ, [0.0; 3], false, Permutation::identity(4)).with_periodic(true);
        assert!(matches!(
            periodic.apply(&REFERENCE),
            Err(Error::InvalidParameter(_))
        ));
    }

    #[test]
    fn permutation_inverse_roundtrip() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(7);
        let mut v: Vec<u32> = (0..10).collect();
        v.shuffle(&mut rng);
        let p = Permutation(v);
        let inv = p.inverse().unwrap();
        assert_eq!(inv.inverse().unwrap(), p);
        assert_ne!(inv, p);
        for i in 0..10 {
            assert_eq!(p.0[inv.0[i] as usize], i as u32);
        }
    }
}
