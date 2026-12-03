use crate::{Error, Point, Result, Source};

/// One of the two structures of a common-part search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    A,
    B,
}

/// Largest-common-part result: matched atom pairs of structures A and B, with the rigid motion that brings the B atoms onto the A atoms.
///
/// With `a_u` and `b_u` the atoms of A and B, those of the periodic side (`periodic`) unwrapped by `images` as `unwrapped[pairs[k]] = original[pairs[k]] + images[k] @ lattice` and the other side unchanged, `aligned_b[k] = s * R @ (b_u[pairs_b[k]] - matched_centroid) + translation` lies within `tolerance` of `a_u[pairs_a[k]]`, with `s = -1` when `inverted`. Only the periodic side needs unwrapping: the other side is a cluster.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct CommonAlignment {
    pub distance: f64,
    pub rotation: [[f64; 3]; 3],
    pub inverted: bool,
    pub translation: Point,
    pub matched_centroid: Point,
    pub pairs_a: Vec<u32>,
    pub pairs_b: Vec<u32>,
    pub unmatched_a: Vec<u32>,
    pub unmatched_b: Vec<u32>,
    pub images: Option<Vec<[i32; 3]>>,
    /// The structure `images` belong to, `None` for a cluster match.
    pub periodic: Option<Side>,
    pub tolerance: f64,
    pub source: Source,
    pub upper_bound: Option<usize>,
    pub exact_completed: bool,
    /// False when the frames search stopped at `max_work` and refined the best candidates found so far; the result may then be smaller than the best common part.
    pub search_complete: bool,
}

impl CommonAlignment {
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
                let d = [
                    p[0] - self.matched_centroid[0],
                    p[1] - self.matched_centroid[1],
                    p[2] - self.matched_centroid[2],
                ];
                let mut out = [0.0; 3];
                for (k, o) in out.iter_mut().enumerate() {
                    *o = s * (r[k][0] * d[0] + r[k][1] * d[1] + r[k][2] * d[2])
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
    fn common_alignment_apply_matches_convention() {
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
            let mut common = CommonAlignment {
                distance: 0.0,
                rotation: RZ,
                inverted,
                translation: c_a,
                matched_centroid: centroid(&matched_b),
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
