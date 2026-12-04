use crate::blocks::cell::Cell;
use crate::blocks::geometry::{norm, sub};
use crate::{Error, Point, Result, Source};

/// One of the two structures of a common-part search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Side {
    A,
    B,
}

/// Largest-common-part result: matched atom pairs of structures A and B, with the rigid motion that brings the B atoms onto the A atoms. `matched_centroid` is the centroid of the matched B atoms (unwrapped), kept for reference.
///
/// With `a_u` and `b_u` the atoms of A and B, those of the periodic side (`periodic`) unwrapped by `images` as `unwrapped[pairs[k]] = original[pairs[k]] + images[k] @ lattice` and the other side unchanged, `aligned_b[k] = s * R @ b_u[pairs_b[k]] + translation` lies within `tolerance` of `a_u[pairs_a[k]]`, with `s = -1` when `inverted`. Only the periodic side needs unwrapping: the other side is a cluster.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "raw::CommonMatchData"))]
pub struct CommonMatch {
    pub(crate) distance: f64,
    pub(crate) max_deviation: f64,
    pub(crate) rotation: [[f64; 3]; 3],
    pub(crate) inverted: bool,
    pub(crate) translation: Point,
    pub(crate) matched_centroid: Point,
    pub(crate) pairs_a: Vec<u32>,
    pub(crate) pairs_b: Vec<u32>,
    pub(crate) unmatched_a: Vec<u32>,
    pub(crate) unmatched_b: Vec<u32>,
    pub(crate) images: Option<Vec<[i32; 3]>>,
    /// The structure `images` belong to, `None` for a cluster match.
    pub(crate) periodic: Option<Side>,
    pub(crate) tolerance: f64,
    pub(crate) source: Source,
    pub(crate) upper_bound: Option<usize>,
    pub(crate) exact_completed: bool,
    /// False when the frames search stopped at `max_work` and refined the best candidates found so far; the result may then be smaller than the best common part.
    pub(crate) search_complete: bool,
}

#[cfg(feature = "serde")]
mod raw {
    use super::{CommonMatch, Side};
    use crate::{Point, Source};

    #[derive(serde::Deserialize)]
    pub(super) struct CommonMatchData {
        distance: f64,
        max_deviation: f64,
        rotation: [[f64; 3]; 3],
        inverted: bool,
        translation: Point,
        matched_centroid: Point,
        pairs_a: Vec<u32>,
        pairs_b: Vec<u32>,
        unmatched_a: Vec<u32>,
        unmatched_b: Vec<u32>,
        images: Option<Vec<[i32; 3]>>,
        periodic: Option<Side>,
        tolerance: f64,
        source: Source,
        upper_bound: Option<usize>,
        exact_completed: bool,
        search_complete: bool,
    }

    impl TryFrom<CommonMatchData> for CommonMatch {
        type Error = String;

        fn try_from(d: CommonMatchData) -> Result<Self, String> {
            if d.pairs_a.is_empty() || d.pairs_a.len() != d.pairs_b.len() {
                return Err("pairs_a and pairs_b must be non-empty and of equal length".into());
            }
            let split = |p, u| crate::alignment::splits_range(p, u);
            if !split(&d.pairs_a, &d.unmatched_a) || !split(&d.pairs_b, &d.unmatched_b) {
                return Err("pairs and unmatched indices must partition each structure".into());
            }
            if d.images
                .as_ref()
                .is_some_and(|i| i.len() != d.pairs_a.len())
            {
                return Err("images and pairs have different lengths".into());
            }
            Ok(CommonMatch {
                distance: d.distance,
                max_deviation: d.max_deviation,
                rotation: d.rotation,
                inverted: d.inverted,
                translation: d.translation,
                matched_centroid: d.matched_centroid,
                pairs_a: d.pairs_a,
                pairs_b: d.pairs_b,
                unmatched_a: d.unmatched_a,
                unmatched_b: d.unmatched_b,
                images: d.images,
                periodic: d.periodic,
                tolerance: d.tolerance,
                source: d.source,
                upper_bound: d.upper_bound,
                exact_completed: d.exact_completed,
                search_complete: d.search_complete,
            })
        }
    }
}

impl CommonMatch {
    pub fn distance(&self) -> f64 {
        self.distance
    }

    /// The largest distance between a matched atom of A and its aligned partner of B, over the matched pairs.
    pub fn max_deviation(&self) -> f64 {
        self.max_deviation
    }

    pub fn rotation(&self) -> &[[f64; 3]; 3] {
        &self.rotation
    }

    pub fn inverted(&self) -> bool {
        self.inverted
    }

    pub fn translation(&self) -> Point {
        self.translation
    }

    pub fn matched_centroid(&self) -> Point {
        self.matched_centroid
    }

    pub fn pairs_a(&self) -> &[u32] {
        &self.pairs_a
    }

    pub fn pairs_b(&self) -> &[u32] {
        &self.pairs_b
    }

    pub fn unmatched_a(&self) -> &[u32] {
        &self.unmatched_a
    }

    pub fn unmatched_b(&self) -> &[u32] {
        &self.unmatched_b
    }

    pub fn images(&self) -> Option<&[[i32; 3]]> {
        self.images.as_deref()
    }

    /// The structure `images` belong to, `None` for a cluster match.
    pub fn periodic(&self) -> Option<Side> {
        self.periodic
    }

    pub fn tolerance(&self) -> f64 {
        self.tolerance
    }

    pub fn source(&self) -> Source {
        self.source
    }

    pub fn upper_bound(&self) -> Option<usize> {
        self.upper_bound
    }

    pub fn exact_completed(&self) -> bool {
        self.exact_completed
    }

    pub fn search_complete(&self) -> bool {
        self.search_complete
    }

    pub fn n_matched(&self) -> usize {
        self.pairs_a.len()
    }

    pub fn rmsd(&self) -> f64 {
        self.distance / (self.n_matched() as f64).sqrt()
    }

    /// Whether the match reaches the proven upper bound on the common part.
    pub fn certified(&self) -> bool {
        self.upper_bound == Some(self.n_matched())
    }

    /// The largest deviation of the aligned matched B atoms from their A partners, with the periodic side unwrapped by `images`.
    pub(crate) fn deviation_from(&self, a: &[Point], b: &[Point], cell: Option<&Cell>) -> f64 {
        let shift = |k: usize, p: Point| -> Point {
            match (&self.images, cell) {
                (Some(images), Some(cell)) => {
                    let lattice = cell.lattice();
                    std::array::from_fn(|c| {
                        p[c] + (0..3)
                            .map(|v| f64::from(images[k][v]) * lattice[v][c])
                            .sum::<f64>()
                    })
                }
                _ => p,
            }
        };
        let s = if self.inverted { -1.0 } else { 1.0 };
        let r = &self.rotation;
        let mut worst = 0.0f64;
        for (k, (&i, &j)) in self.pairs_a.iter().zip(&self.pairs_b).enumerate() {
            let (mut pa, mut pb) = (a[i as usize], b[j as usize]);
            match self.periodic {
                Some(Side::A) => pa = shift(k, pa),
                Some(Side::B) => pb = shift(k, pb),
                None => {}
            }
            let moved: Point = std::array::from_fn(|c| {
                s * (r[c][0] * pb[0] + r[c][1] * pb[1] + r[c][2] * pb[2]) + self.translation[c]
            });
            worst = worst.max(norm(sub(moved, pa)));
        }
        worst
    }

    /// Moves every B atom with the rigid transform; not defined when B is the periodic side, whose atoms need unwrapping first.
    pub fn apply(&self, b: &[Point]) -> Result<Vec<Point>> {
        if self.periodic == Some(Side::B) {
            return Err(Error::InvalidParameter(
                "apply is not defined when b is the periodic structure".into(),
            ));
        }
        let s = if self.inverted { -1.0 } else { 1.0 };
        let r = &self.rotation;
        Ok(b.iter()
            .map(|p| {
                let mut out = [0.0; 3];
                for (k, o) in out.iter_mut().enumerate() {
                    *o = s * (r[k][0] * p[0] + r[k][1] * p[1] + r[k][2] * p[2])
                        + self.translation[k];
                }
                out
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::geometry::centroid;
    use approx::assert_abs_diff_eq;

    const A: [Point; 4] = [
        [2.0, 1.0, -1.0],
        [1.0, 3.0, -1.0],
        [1.0, 1.0, 2.0],
        [7.0, 7.0, 7.0],
    ];
    const RZ: [[f64; 3]; 3] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];

    #[test]
    fn common_match_apply_matches_convention() {
        for inverted in [false, true] {
            let s = if inverted { -1.0 } else { 1.0 };
            let pairs_a = vec![0u32, 1, 2];
            let pairs_b = vec![4u32, 1, 3];
            let matched_a: Vec<Point> = pairs_a.iter().map(|&i| A[i as usize]).collect();
            let c_a = centroid(&matched_a);
            let mut b = vec![[0.0; 3]; 5];
            for (k, p) in matched_a.iter().enumerate() {
                let d = [p[0] - c_a[0], p[1] - c_a[1], p[2] - c_a[2]];
                for c in 0..3 {
                    b[pairs_b[k] as usize][c] =
                        s * (RZ[0][c] * d[0] + RZ[1][c] * d[1] + RZ[2][c] * d[2]) + 5.0;
                }
            }
            b[0] = [9.0, -3.0, 0.5];
            b[2] = [-4.0, 7.0, 2.0];
            let matched_b: Vec<Point> = pairs_b.iter().map(|&j| b[j as usize]).collect();
            let mc = centroid(&matched_b);
            let mut common = CommonMatch {
                distance: 0.0,
                max_deviation: 0.0,
                rotation: RZ,
                inverted,
                translation: std::array::from_fn(|k| {
                    c_a[k] - s * (RZ[k][0] * mc[0] + RZ[k][1] * mc[1] + RZ[k][2] * mc[2])
                }),
                matched_centroid: mc,
                pairs_a: pairs_a.clone(),
                pairs_b: pairs_b.clone(),
                unmatched_a: vec![3],
                unmatched_b: vec![0, 2],
                images: None,
                periodic: None,
                tolerance: 0.1,
                source: Source::Direct,
                upper_bound: Some(3),
                exact_completed: true,
                search_complete: true,
            };
            let moved = common.apply(&b).unwrap();
            assert_eq!(moved.len(), b.len());
            for (k, &j) in pairs_b.iter().enumerate() {
                for c in 0..3 {
                    assert_abs_diff_eq!(
                        moved[j as usize][c],
                        A[pairs_a[k] as usize][c],
                        epsilon = 1e-12
                    );
                }
            }
            assert_eq!(common.n_matched(), 3);
            assert!(common.certified());
            common.upper_bound = None;
            assert!(!common.certified());
            common.images = Some(vec![[0; 3]; 3]);
            common.periodic = Some(Side::A);
            assert!(common.apply(&b).is_ok());
            common.periodic = Some(Side::B);
            assert!(matches!(common.apply(&b), Err(Error::InvalidParameter(_))));
        }
    }
}
