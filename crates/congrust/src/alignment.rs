use crate::blocks::cell::Cell;
use crate::blocks::geometry::{check_finite, rotate_point};
use crate::{Error, Point, Result};

#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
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
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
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

/// The result of aligning a target onto a reference.
///
/// `aligned[i] = s * R @ target[permutation[i]] + translation` with `s = -1` when `inverted`; a periodic result also wraps each aligned atom into its cell. `distance` is the weighted Euclidean norm of the deviations, `sqrt(sum w d^2)` with `w = 1` without weights, `rmsd` is `sqrt(sum w d^2 / sum w)` (`distance / sqrt(n)` without weights) and `max_deviation` is the largest single-atom deviation (minimum image for periodic results).
#[derive(Debug, Clone)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "raw::AlignmentData"))]
pub struct Alignment {
    pub(crate) distance: f64,
    pub(crate) rmsd: f64,
    #[cfg_attr(feature = "serde", serde(with = "nan_scalar"))]
    pub(crate) max_deviation: f64,
    pub(crate) rotation: [[f64; 3]; 3],
    pub(crate) translation: Point,
    pub(crate) inverted: bool,
    pub(crate) permutation: Permutation,
    pub(crate) source: Source,
    pub(crate) lower_bound: Option<f64>,
    pub(crate) certified: bool,
    pub(crate) cell: Option<Cell>,
    pub(crate) method: Method,
}

/// The public method that produced a result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) enum Method {
    #[default]
    Unknown,
    IterativeAlign,
    SphericalAlign,
    FrameAlign,
    BranchBoundAlign,
    PeriodicAlign,
    HarmonicAlign,
}

impl Method {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Method::Unknown => "",
            Method::IterativeAlign => "IterativeAlign",
            Method::SphericalAlign => "SphericalAlign",
            Method::FrameAlign => "FrameAlign",
            Method::BranchBoundAlign => "BranchBoundAlign",
            Method::PeriodicAlign => "PeriodicAlign",
            Method::HarmonicAlign => "HarmonicAlign",
        }
    }
}

#[cfg(feature = "serde")]
mod raw {
    use super::{Alignment, Method, Permutation, Source};
    use crate::blocks::cell::Cell;
    use crate::Point;

    #[derive(serde::Deserialize)]
    pub(super) struct AlignmentData {
        distance: f64,
        rmsd: f64,
        #[serde(with = "super::nan_scalar")]
        max_deviation: f64,
        rotation: [[f64; 3]; 3],
        translation: Point,
        inverted: bool,
        permutation: Permutation,
        source: Source,
        lower_bound: Option<f64>,
        certified: bool,
        cell: Option<Cell>,
        method: Method,
    }

    impl TryFrom<AlignmentData> for Alignment {
        type Error = String;

        fn try_from(d: AlignmentData) -> Result<Self, String> {
            crate::blocks::geometry::check_proper_rotation(&d.rotation)
                .map_err(|e| e.to_string())?;
            let n = d.permutation.0.len();
            if let Some(&p) = d
                .permutation
                .0
                .iter()
                .find(|&&p| p as usize >= n && p != Permutation::UNMATCHED)
            {
                return Err(format!(
                    "permutation index {p} is out of range for {n} atoms"
                ));
            }
            Ok(Alignment {
                distance: d.distance,
                rmsd: d.rmsd,
                max_deviation: d.max_deviation,
                rotation: d.rotation,
                translation: d.translation,
                inverted: d.inverted,
                permutation: d.permutation,
                source: d.source,
                lower_bound: d.lower_bound,
                certified: d.certified,
                cell: d.cell,
                method: d.method,
            })
        }
    }
}

/// Whether `matched` and `unmatched` together hold every index of `0..len` exactly once, with `len` their combined length.
#[cfg(feature = "serde")]
pub(crate) fn splits_range(matched: &[u32], unmatched: &[u32]) -> bool {
    let len = matched.len() + unmatched.len();
    let mut seen = vec![false; len];
    matched.iter().chain(unmatched).all(|&i| {
        seen.get_mut(i as usize)
            .is_some_and(|s| !std::mem::replace(s, true))
    })
}

#[cfg(feature = "serde")]
pub(crate) mod nan_as_none {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(values: &[f64], s: S) -> Result<S::Ok, S::Error> {
        let options: Vec<Option<f64>> =
            values.iter().map(|&x| (!x.is_nan()).then_some(x)).collect();
        options.serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<f64>, D::Error> {
        Ok(Vec::<Option<f64>>::deserialize(d)?
            .into_iter()
            .map(|x| x.unwrap_or(f64::NAN))
            .collect())
    }
}

#[cfg(feature = "serde")]
pub(crate) mod nan_scalar {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(value: &f64, s: S) -> Result<S::Ok, S::Error> {
        (!value.is_nan()).then_some(*value).serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
        Ok(Option::<f64>::deserialize(d)?.unwrap_or(f64::NAN))
    }
}

impl PartialEq for Alignment {
    fn eq(&self, other: &Self) -> bool {
        self.distance == other.distance
            && self.rmsd == other.rmsd
            && self.max_deviation.to_bits() == other.max_deviation.to_bits()
            && self.rotation == other.rotation
            && self.translation == other.translation
            && self.inverted == other.inverted
            && self.permutation == other.permutation
            && self.source == other.source
            && self.lower_bound.map(f64::to_bits) == other.lower_bound.map(f64::to_bits)
            && self.certified == other.certified
            && self.cell == other.cell
            && self.method == other.method
    }
}

fn rms(distance: f64, n: usize) -> f64 {
    if n == 0 {
        0.0
    } else {
        distance / (n as f64).sqrt()
    }
}

impl Alignment {
    /// `max_deviation` is NaN, and serialised as null, until the producer records it.
    pub fn new(
        distance: f64,
        rotation: [[f64; 3]; 3],
        translation: Point,
        inverted: bool,
        permutation: Permutation,
    ) -> Self {
        Alignment {
            distance,
            rmsd: rms(distance, permutation.0.len()),
            max_deviation: f64::NAN,
            rotation,
            translation,
            inverted,
            permutation,
            source: Source::Identity,
            lower_bound: None,
            certified: false,
            cell: None,
            method: Method::Unknown,
        }
    }

    pub fn distance(&self) -> f64 {
        self.distance
    }

    pub fn rmsd(&self) -> f64 {
        self.rmsd
    }

    pub fn max_deviation(&self) -> f64 {
        self.max_deviation
    }

    pub fn rotation(&self) -> &[[f64; 3]; 3] {
        &self.rotation
    }

    pub fn translation(&self) -> Point {
        self.translation
    }

    pub fn inverted(&self) -> bool {
        self.inverted
    }

    pub fn permutation(&self) -> &Permutation {
        &self.permutation
    }

    pub fn source(&self) -> Source {
        self.source
    }

    /// The class name of the method that produced this result, such as `"FrameAlign"`; for a `BestOf` it is the member that won, and it is empty for a result built by hand.
    pub fn method(&self) -> &'static str {
        self.method.name()
    }

    /// A proven lower bound on the distance of the best alignment, when the method computes one.
    pub fn lower_bound(&self) -> Option<f64> {
        self.lower_bound
    }

    /// Whether `lower_bound` is within the method's tolerance of `distance`, so `distance` is the global minimum up to that tolerance.
    pub fn certified(&self) -> bool {
        self.certified
    }

    /// The cell of a periodic result.
    pub fn cell(&self) -> Option<&Cell> {
        self.cell.as_ref()
    }

    pub fn with_cell(mut self, cell: Cell) -> Self {
        self.cell = Some(cell);
        self
    }

    pub fn with_certificate(mut self, lower_bound: f64, certified: bool) -> Self {
        self.lower_bound = Some(lower_bound);
        self.certified = certified;
        self
    }

    pub(crate) fn named(mut self, method: Method) -> Self {
        self.method = method;
        self
    }

    pub fn with_source(mut self, source: Source) -> Self {
        self.source = source;
        self
    }

    /// Converts a result found on centred structures, where `aligned = s R (target - c_t) + c_r`, to the absolute convention and records the largest deviation. `reference` and `target` are the centred coordinates.
    pub(crate) fn finish_centred(
        mut self,
        reference: &[Point],
        target: &[Point],
        reference_centroid: Point,
        target_centroid: Point,
    ) -> Self {
        let s = if self.inverted { -1.0 } else { 1.0 };
        let shift = rotate_point(&self.rotation, s, target_centroid);
        self.translation = std::array::from_fn(|k| reference_centroid[k] - shift[k]);
        let mut worst = 0.0f64;
        for (r, &j) in reference.iter().zip(&self.permutation.0) {
            let m = rotate_point(&self.rotation, s, target[j as usize]);
            let d = (0..3).map(|k| (m[k] - r[k]).powi(2)).sum::<f64>().sqrt();
            worst = worst.max(d);
        }
        self.max_deviation = worst;
        self
    }

    /// Recomputes the metrics of this transform under per-atom `weights` in the reference's order: `distance = sqrt(sum w d^2)`, `rmsd = sqrt(sum w d^2 / sum w)`, and the unweighted `max_deviation`. A result with a cell uses minimum-image deviations. Any certificate is dropped, since bounds are for the unweighted objective.
    pub(crate) fn weighted(
        mut self,
        reference: &[Point],
        target: &[Point],
        weights: &[f64],
    ) -> Self {
        let s = if self.inverted { -1.0 } else { 1.0 };
        let (mut total, mut mass, mut worst) = (0.0f64, 0.0f64, 0.0f64);
        for ((r, &j), &w) in reference.iter().zip(&self.permutation.0).zip(weights) {
            let m = rotate_point(&self.rotation, s, target[j as usize]);
            let mut d: Point = std::array::from_fn(|k| m[k] + self.translation[k] - r[k]);
            if let Some(cell) = &self.cell {
                d = cell.min_image(d).0;
            }
            let squared = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            total += w * squared;
            mass += w;
            worst = worst.max(squared.sqrt());
        }
        self.distance = total.sqrt();
        self.rmsd = if mass > 0.0 {
            (total / mass).sqrt()
        } else {
            0.0
        };
        self.max_deviation = worst;
        self.lower_bound = None;
        self.certified = false;
        self
    }

    /// Stores the cell, wraps the translation into it and records the largest minimum-image deviation. `reference` and `target` are the raw coordinates.
    pub(crate) fn finish_periodic(
        mut self,
        cell: &Cell,
        reference: &[Point],
        target: &[Point],
    ) -> Self {
        self.translation = cell.wrap_centered(self.translation);
        let s = if self.inverted { -1.0 } else { 1.0 };
        let mut worst = 0.0f64;
        for (r, &j) in reference.iter().zip(&self.permutation.0) {
            let m = rotate_point(&self.rotation, s, target[j as usize]);
            let d: Point = std::array::from_fn(|k| m[k] + self.translation[k] - r[k]);
            let (d, _) = cell.min_image(d);
            worst = worst.max((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt());
        }
        self.max_deviation = worst;
        self.cell = Some(cell.clone());
        self
    }

    /// Moves `target` onto the reference frame; periodic results wrap the atoms into their cell.
    pub fn apply(&self, target: &[Point]) -> Result<Vec<Point>> {
        if target.len() != self.permutation.0.len() {
            return Err(Error::ShapeMismatch {
                expected: self.permutation.0.len(),
                found: target.len(),
            });
        }
        if self.cell.is_some() {
            check_finite(target)?;
        }
        let s = if self.inverted { -1.0 } else { 1.0 };
        self.permutation
            .0
            .iter()
            .map(|&j| {
                let Some(&p) = target.get(j as usize) else {
                    return Err(Error::InvalidParameter(format!(
                        "permutation index {j} is outside the {} target atoms",
                        target.len()
                    )));
                };
                let m = rotate_point(&self.rotation, s, p);
                let moved = std::array::from_fn(|k| m[k] + self.translation[k]);
                Ok(match &self.cell {
                    Some(cell) => cell.wrap(moved),
                    None => moved,
                })
            })
            .collect()
    }

    /// The alignment of the reference onto the target that undoes this one: `R^T`, the same inversion, `t' = -s R^T t` (wrapped along each cell vector for a periodic result) and the inverse permutation.
    pub fn inverse(&self) -> Result<Alignment> {
        let r = &self.rotation;
        let rotation = std::array::from_fn(|i| std::array::from_fn(|j| r[j][i]));
        let s = if self.inverted { -1.0 } else { 1.0 };
        let t = self.translation;
        let mut translation: Point =
            std::array::from_fn(|i| -s * (r[0][i] * t[0] + r[1][i] * t[1] + r[2][i] * t[2]));
        if let Some(cell) = &self.cell {
            translation = cell.wrap_centered(translation);
        }
        Ok(Alignment {
            rotation,
            translation,
            permutation: self.permutation.inverse()?,
            ..self.clone()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
        let offset = [5.0, -2.0, 1.0];
        let mut target = vec![[0.0; 3]; 4];
        for (i, p) in REFERENCE.iter().enumerate() {
            let d = [p[0] - offset[0], p[1] - offset[1], p[2] - offset[2]];
            for k in 0..3 {
                target[perm.0[i] as usize][k] =
                    s * (RZ[0][k] * d[0] + RZ[1][k] * d[1] + RZ[2][k] * d[2]);
            }
        }
        let alignment = Alignment::new(0.0, RZ, offset, inverted, perm);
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
    fn a_result_without_max_deviation_equals_its_clone() {
        let a = Alignment::new(1.0, RZ, [0.0; 3], false, Permutation::identity(4));
        assert!(a.max_deviation().is_nan());
        assert_eq!(a, a.clone());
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
    fn periodic_apply_wraps_into_the_cell() {
        let cell = Cell::new([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]).unwrap();
        let periodic = Alignment::new(0.0, RZ, [9.0, 0.0, 0.0], false, Permutation::identity(4))
            .with_cell(cell);
        let moved = periodic.apply(&REFERENCE).unwrap();
        assert!(moved.iter().flatten().all(|&x| (0.0..10.0).contains(&x)));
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
