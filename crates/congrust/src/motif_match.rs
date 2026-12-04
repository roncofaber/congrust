use crate::blocks::cell::Cell;
use crate::{Error, Point, Result, Side, Source};

/// Result of matching a smaller structure (the reference) inside a larger one (the target).
///
/// `aligned[i] = s * R @ target_u[permutation[i]] + translation`, where `target_u` are the target positions unwrapped around the winning centre; `matched_centroid` is the centroid of the matched target atoms, kept for reference.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "raw::MotifMatchData"))]
pub struct MotifMatch {
    pub(crate) distance: f64,
    pub(crate) rmsd: f64,
    pub(crate) max_deviation: f64,
    pub(crate) rotation: [[f64; 3]; 3],
    pub(crate) inverted: bool,
    pub(crate) translation: Point,
    pub(crate) matched_centroid: Point,
    pub(crate) permutation: Vec<u32>,
    pub(crate) unmatched: Vec<u32>,
    pub(crate) images: Option<Vec<[i32; 3]>>,
    pub(crate) swapped: bool,
    pub(crate) periodic: Option<Side>,
    pub(crate) source: Source,
}

#[cfg(feature = "serde")]
mod raw {
    use super::MotifMatch;
    use crate::{Point, Side, Source};

    #[derive(serde::Deserialize)]
    pub(super) struct MotifMatchData {
        distance: f64,
        rmsd: f64,
        max_deviation: f64,
        rotation: [[f64; 3]; 3],
        inverted: bool,
        translation: Point,
        matched_centroid: Point,
        permutation: Vec<u32>,
        unmatched: Vec<u32>,
        images: Option<Vec<[i32; 3]>>,
        swapped: bool,
        periodic: Option<Side>,
        source: Source,
    }

    impl TryFrom<MotifMatchData> for MotifMatch {
        type Error = String;

        fn try_from(d: MotifMatchData) -> Result<Self, String> {
            if !crate::alignment::splits_range(&d.permutation, &d.unmatched) {
                return Err("permutation and unmatched must partition the target atoms".into());
            }
            if d.images
                .as_ref()
                .is_some_and(|i| i.len() != d.permutation.len())
            {
                return Err("images and permutation have different lengths".into());
            }
            Ok(MotifMatch {
                distance: d.distance,
                rmsd: d.rmsd,
                max_deviation: d.max_deviation,
                rotation: d.rotation,
                inverted: d.inverted,
                translation: d.translation,
                matched_centroid: d.matched_centroid,
                permutation: d.permutation,
                unmatched: d.unmatched,
                images: d.images,
                swapped: d.swapped,
                periodic: d.periodic,
                source: d.source,
            })
        }
    }
}

impl MotifMatch {
    pub fn distance(&self) -> f64 {
        self.distance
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

    pub fn permutation(&self) -> &[u32] {
        &self.permutation
    }

    pub fn unmatched(&self) -> &[u32] {
        &self.unmatched
    }

    pub fn images(&self) -> Option<&[[i32; 3]]> {
        self.images.as_deref()
    }

    pub fn swapped(&self) -> bool {
        self.swapped
    }

    pub fn source(&self) -> Source {
        self.source
    }

    pub fn rmsd(&self) -> f64 {
        self.rmsd
    }

    pub fn max_deviation(&self) -> f64 {
        self.max_deviation
    }

    /// The argument whose cell was used, `None` for a cluster match.
    pub fn periodic(&self) -> Option<Side> {
        self.periodic
    }

    /// Moves every target atom with the rigid transform; not defined for periodic matches, whose atoms need unwrapping first.
    pub fn apply(&self, target: &[Point]) -> Result<Vec<Point>> {
        if self.images.is_some() {
            return Err(Error::InvalidParameter(
                "apply is not defined for a periodic match, use matched_positions".into(),
            ));
        }
        Ok(target.iter().map(|&p| self.transform(p)).collect())
    }

    /// The aligned matched atoms, in the order of the motif, unwrapped with `images` when the match is periodic.
    pub fn matched_positions(&self, target: &[Point], cell: Option<&Cell>) -> Result<Vec<Point>> {
        if let Some(images) = &self.images {
            if images.len() != self.permutation.len() {
                return Err(Error::InvalidParameter(
                    "images and permutation have different lengths".into(),
                ));
            }
        }
        let mut out = Vec::with_capacity(self.permutation.len());
        for (i, &j) in self.permutation.iter().enumerate() {
            let Some(&p) = target.get(j as usize) else {
                return Err(Error::ShapeMismatch {
                    expected: j as usize + 1,
                    found: target.len(),
                });
            };
            let mut p = p;
            if let Some(images) = &self.images {
                let Some(cell) = cell else {
                    return Err(Error::InvalidParameter(
                        "a periodic match needs the cell to unwrap its atoms".into(),
                    ));
                };
                let lattice = cell.lattice();
                for (k, pk) in p.iter_mut().enumerate() {
                    *pk += (0..3)
                        .map(|a| f64::from(images[i][a]) * lattice[a][k])
                        .sum::<f64>();
                }
            }
            out.push(self.transform(p));
        }
        Ok(out)
    }

    fn transform(&self, p: Point) -> Point {
        let s = if self.inverted { -1.0 } else { 1.0 };
        let r = &self.rotation;
        let mut out = [0.0; 3];
        for (k, o) in out.iter_mut().enumerate() {
            *o = s * (r[k][0] * p[0] + r[k][1] * p[1] + r[k][2] * p[2]) + self.translation[k];
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::geometry::centroid;
    use approx::assert_abs_diff_eq;

    const MOTIF: [Point; 3] = [[2.0, 1.0, -1.0], [1.0, 3.0, -1.0], [1.0, 1.0, 2.0]];
    const RZ: [[f64; 3]; 3] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];

    fn build(inverted: bool) -> (MotifMatch, Vec<Point>) {
        let s = if inverted { -1.0 } else { 1.0 };
        let perm = vec![3u32, 0, 4];
        let c_ref = centroid(&MOTIF);
        let offset = [5.0, 5.0, 5.0];
        let mut target = vec![[0.0; 3]; 6];
        for (i, p) in MOTIF.iter().enumerate() {
            let d = [p[0] - c_ref[0], p[1] - c_ref[1], p[2] - c_ref[2]];
            let mut t = [0.0; 3];
            for (k, tk) in t.iter_mut().enumerate() {
                *tk = s * (RZ[0][k] * d[0] + RZ[1][k] * d[1] + RZ[2][k] * d[2]) + offset[k];
            }
            target[perm[i] as usize] = t;
        }
        target[1] = [9.0, -3.0, 0.5];
        target[2] = [-4.0, 7.0, 2.0];
        target[5] = [0.0, 8.0, -6.0];
        let matched: Vec<Point> = perm.iter().map(|&j| target[j as usize]).collect();
        let mc = centroid(&matched);
        let shift: Point =
            std::array::from_fn(|k| s * (RZ[k][0] * mc[0] + RZ[k][1] * mc[1] + RZ[k][2] * mc[2]));
        let sub = MotifMatch {
            distance: 0.0,
            rmsd: 0.0,
            max_deviation: 0.0,
            rotation: RZ,
            inverted,
            translation: std::array::from_fn(|k| c_ref[k] - shift[k]),
            matched_centroid: mc,
            permutation: perm,
            unmatched: vec![1, 2, 5],
            images: None,
            swapped: false,
            periodic: None,
            source: Source::Direct,
        };
        (sub, target)
    }

    #[test]
    fn motif_match_apply_matches_convention() {
        for inverted in [false, true] {
            let (sub, target) = build(inverted);
            let moved = sub.apply(&target).unwrap();
            assert_eq!(moved.len(), target.len());
            for (i, &j) in sub.permutation.iter().enumerate() {
                for k in 0..3 {
                    assert_abs_diff_eq!(moved[j as usize][k], MOTIF[i][k], epsilon = 1e-12);
                }
            }
            let matched = sub.matched_positions(&target, None).unwrap();
            for (m, r) in matched.iter().zip(MOTIF.iter()) {
                for k in 0..3 {
                    assert_abs_diff_eq!(m[k], r[k], epsilon = 1e-12);
                }
            }
        }
    }

    #[test]
    fn motif_match_periodic_images_unwrap_and_block_apply() {
        let (mut sub, mut target) = build(false);
        let cell = Cell::new([[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]]).unwrap();
        target[3][0] -= 20.0;
        sub.images = Some(vec![[1, 0, 0], [0, 0, 0], [0, 0, 0]]);
        sub.matched_centroid = {
            let m: Vec<Point> = vec![
                [target[3][0] + 20.0, target[3][1], target[3][2]],
                target[0],
                target[4],
            ];
            centroid(&m)
        };
        let matched = sub.matched_positions(&target, Some(&cell)).unwrap();
        for (m, r) in matched.iter().zip(MOTIF.iter()) {
            for k in 0..3 {
                assert_abs_diff_eq!(m[k], r[k], epsilon = 1e-12);
            }
        }
        assert!(matches!(
            sub.apply(&target),
            Err(Error::InvalidParameter(_))
        ));
        assert!(matches!(
            sub.matched_positions(&target, None),
            Err(Error::InvalidParameter(_))
        ));
    }
}
