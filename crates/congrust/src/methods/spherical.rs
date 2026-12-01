use crate::aligner::Aligner;
use crate::geometry::{centered, check_finite, check_magnitude};
use crate::groups::Groups;
use crate::overlap::{coefficients, Coefficients, Harmonics, OverlapScratch};
use crate::refine::{self, iterate};
use crate::so3::{peaks, Grid, GridWorkspace};
use crate::{Alignment, Error, Point, Result};

const MAX_LMAX: usize = 64;
const IDENTITY: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// Global alignment by the Gaussian overlap of the two structures, summed within permutation groups only, over a rotation-group FFT grid; every grid peak is refined by alternating assignment and Kabsch fits.
pub struct SphericalAlign {
    groups: Groups,
    scale: f64,
    lmax: usize,
    invert: bool,
    n_peaks: usize,
    max_iter: usize,
    grid: Grid,
}

impl SphericalAlign {
    pub fn new(groups: Groups, scale: f64, lmax: usize) -> Result<SphericalAlign> {
        if !(scale.is_finite() && scale > 0.0) {
            return Err(Error::InvalidParameter(format!(
                "scale must be finite and positive, got {scale}"
            )));
        }
        if lmax > MAX_LMAX {
            return Err(Error::InvalidParameter(format!(
                "lmax must be at most {MAX_LMAX}, got {lmax}"
            )));
        }
        Ok(SphericalAlign {
            groups,
            scale,
            lmax,
            invert: true,
            n_peaks: 10,
            max_iter: 50,
            grid: Grid::new(lmax),
        })
    }

    pub fn with_invert(mut self, invert: bool) -> Self {
        self.invert = invert;
        self
    }

    pub fn with_n_peaks(mut self, n_peaks: usize) -> Result<Self> {
        if n_peaks == 0 {
            return Err(Error::InvalidParameter("n_peaks must be at least 1".into()));
        }
        self.n_peaks = n_peaks;
        Ok(self)
    }

    pub fn with_max_iter(mut self, max_iter: usize) -> Result<Self> {
        if max_iter == 0 {
            return Err(Error::InvalidParameter(
                "max_iter must be at least 1".into(),
            ));
        }
        self.max_iter = max_iter;
        Ok(self)
    }

    pub fn scale(&self) -> f64 {
        self.scale
    }

    pub fn lmax(&self) -> usize {
        self.lmax
    }

    pub fn invert(&self) -> bool {
        self.invert
    }

    pub fn n_peaks(&self) -> usize {
        self.n_peaks
    }

    pub fn max_iter(&self) -> usize {
        self.max_iter
    }
}

#[derive(Debug, Clone)]
pub struct SphericalPrepared {
    centred: Vec<Point>,
    centroid: Point,
    harmonics: Harmonics,
}

pub struct SphericalWorkspace {
    grid_size: usize,
    lmax: usize,
    scratch: OverlapScratch,
    coefficients: Coefficients,
    grid: GridWorkspace,
    values: Vec<f64>,
    peaks: Vec<usize>,
    refine: refine::Workspace,
}

impl Aligner for SphericalAlign {
    type Prepared = SphericalPrepared;
    type Workspace = SphericalWorkspace;

    fn groups(&self) -> &Groups {
        &self.groups
    }

    fn prepare(&self, structure: &[Point]) -> Result<SphericalPrepared> {
        if structure.len() != self.groups.n_atoms() {
            return Err(Error::ShapeMismatch {
                expected: self.groups.n_atoms(),
                found: structure.len(),
            });
        }
        if structure.is_empty() {
            return Err(Error::Empty);
        }
        check_finite(structure)?;
        let (centred, centroid) = centered(structure);
        check_magnitude(&centred, &centroid)?;
        let harmonics = Harmonics::new(&centred, self.lmax);
        Ok(SphericalPrepared {
            centred,
            centroid,
            harmonics,
        })
    }

    fn workspace(&self) -> SphericalWorkspace {
        SphericalWorkspace {
            grid_size: self.grid.size(),
            lmax: self.lmax,
            scratch: OverlapScratch::default(),
            coefficients: Coefficients::new(self.lmax),
            grid: self.grid.workspace(),
            values: Vec::new(),
            peaks: Vec::new(),
            refine: refine::Workspace::default(),
        }
    }

    fn align_prepared(
        &self,
        reference: &SphericalPrepared,
        target: &SphericalPrepared,
        ws: &mut SphericalWorkspace,
    ) -> Result<Alignment> {
        let n_atoms = self.groups.n_atoms();
        for prepared in [reference, target] {
            if prepared.centred.len() != n_atoms {
                return Err(Error::ShapeMismatch {
                    expected: n_atoms,
                    found: prepared.centred.len(),
                });
            }
            if prepared.harmonics.lmax != self.lmax || prepared.harmonics.radii.len() != n_atoms {
                return Err(Error::InvalidParameter(format!(
                    "structure was prepared with lmax {}, this aligner uses {}",
                    prepared.harmonics.lmax, self.lmax
                )));
            }
        }
        if ws.grid_size != self.grid.size() || ws.lmax != self.lmax {
            return Err(Error::InvalidParameter(
                "workspace was created by a different aligner".into(),
            ));
        }

        coefficients(
            &reference.harmonics,
            &target.harmonics,
            &self.groups,
            self.scale,
            &mut ws.coefficients,
            &mut ws.scratch,
        );

        let orientations: &[bool] = if self.invert {
            &[false, true]
        } else {
            &[false]
        };
        let n = self.grid.size();
        let mut best: Option<Alignment> = None;
        for &inverted in orientations {
            self.grid
                .evaluate(&ws.coefficients, inverted, &mut ws.grid, &mut ws.values);
            peaks(&ws.values, n, self.n_peaks, &mut ws.peaks);
            let mut starts: Vec<[[f64; 3]; 3]> =
                ws.peaks.iter().map(|&p| self.grid.rotation(p)).collect();
            if starts.is_empty() {
                starts.push(IDENTITY);
            }
            for start in starts {
                let candidate = iterate(
                    &reference.centred,
                    &target.centred,
                    &self.groups,
                    start,
                    inverted,
                    self.max_iter,
                    &mut ws.refine,
                )?;
                if best
                    .as_ref()
                    .is_none_or(|b| candidate.distance < b.distance)
                {
                    best = Some(candidate);
                }
            }
        }
        let mut best = best.expect("at least one start orientation");
        best.translation = reference.centroid;
        Ok(best)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::seq::SliceRandom;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn random_cluster(rng: &mut ChaCha8Rng, n: usize) -> Vec<Point> {
        (0..n)
            .map(|_| {
                [
                    rng.gen_range(-3.0..3.0),
                    rng.gen_range(-2.0..2.0),
                    rng.gen_range(-1.0..1.0),
                ]
            })
            .collect()
    }

    fn random_rotation(rng: &mut ChaCha8Rng) -> [[f64; 3]; 3] {
        let q = loop {
            let q: [f64; 4] = std::array::from_fn(|_| rng.gen_range(-1.0..1.0));
            let n2: f64 = q.iter().map(|x| x * x).sum();
            if n2 > 0.01 && n2 <= 1.0 {
                let n = n2.sqrt();
                break q.map(|x| x / n);
            }
        };
        let [w, x, y, z] = q;
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - w * z),
                2.0 * (x * z + w * y),
            ],
            [
                2.0 * (x * y + w * z),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - w * x),
            ],
            [
                2.0 * (x * z - w * y),
                2.0 * (y * z + w * x),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ]
    }

    fn transform(points: &[Point], r: &[[f64; 3]; 3], s: f64, shift: Point) -> Vec<Point> {
        points
            .iter()
            .map(|p| {
                std::array::from_fn(|k| {
                    s * (r[k][0] * p[0] + r[k][1] * p[1] + r[k][2] * p[2]) + shift[k]
                })
            })
            .collect()
    }

    fn groups_8_12() -> Groups {
        Groups::new(vec![(0..8).collect(), (8..20).collect()], 20).unwrap()
    }

    fn scrambled_copy(rng: &mut ChaCha8Rng, reference: &[Point], s: f64) -> Vec<Point> {
        let mut q: Vec<u32> = (0..8).collect();
        q.shuffle(rng);
        let mut second: Vec<u32> = (8..20).collect();
        second.shuffle(rng);
        q.extend(second);
        let moved = transform(reference, &random_rotation(rng), s, [4.0, -2.0, 7.0]);
        q.iter().map(|&i| moved[i as usize]).collect()
    }

    fn det(r: &[[f64; 3]; 3]) -> f64 {
        r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
            - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
            + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0])
    }

    fn rms(a: &[Point], b: &[Point]) -> f64 {
        a.iter()
            .zip(b)
            .flat_map(|(x, y)| (0..3).map(move |k| (x[k] - y[k]).powi(2)))
            .sum::<f64>()
            .sqrt()
    }

    #[test]
    fn recovers_rotated_permuted_copy() {
        let mut rng = ChaCha8Rng::seed_from_u64(21);
        let reference = random_cluster(&mut rng, 20);
        let aligner = SphericalAlign::new(groups_8_12(), 1.0, 10).unwrap();

        let target = scrambled_copy(&mut rng, &reference, 1.0);
        let result = aligner.align(&reference, &target).unwrap();
        assert!(result.distance < 1e-8, "{}", result.distance);
        assert!(rms(&result.apply(&target), &reference) < 1e-9);

        let mirrored = scrambled_copy(&mut rng, &reference, -1.0);
        let result = aligner.align(&reference, &mirrored).unwrap();
        assert!(result.distance < 1e-8, "{}", result.distance);
        assert!(result.inverted);
        assert!(rms(&result.apply(&mirrored), &reference) < 1e-9);

        let strict = SphericalAlign::new(groups_8_12(), 1.0, 10)
            .unwrap()
            .with_invert(false);
        let result = strict.align(&reference, &mirrored).unwrap();
        assert!(result.distance > 0.1, "{}", result.distance);
    }

    #[test]
    fn degenerate_inputs_are_finite() {
        let single = vec![[1.0, 2.0, 3.0]];
        let coincident = vec![[0.5, 0.5, 0.5]; 4];
        let line: Vec<Point> = (0..5).map(|i| [i as f64, 0.0, 0.0]).collect();
        let plane: Vec<Point> = (0..6)
            .map(|i| [(i as f64).cos(), (i as f64).sin() * 2.0, 0.0])
            .collect();
        for shape in [single, coincident, line, plane] {
            let aligner = SphericalAlign::new(Groups::single(shape.len()), 1.0, 6).unwrap();
            let other = transform(
                &shape,
                &[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                1.0,
                [1.0, 0.0, 0.0],
            );
            let result = aligner.align(&shape, &other).unwrap();
            assert!(result.distance.is_finite());
            assert!(result.rotation.iter().flatten().all(|x| x.is_finite()));
            assert!((det(&result.rotation) - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn rejects_bad_settings() {
        let g = || Groups::single(3);
        for scale in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                SphericalAlign::new(g(), scale, 4),
                Err(Error::InvalidParameter(_))
            ));
        }
        assert!(matches!(
            SphericalAlign::new(g(), 1.0, 65),
            Err(Error::InvalidParameter(_))
        ));
        let ok = SphericalAlign::new(g(), 1.0, 4).unwrap();
        assert!(matches!(
            ok.with_n_peaks(0),
            Err(Error::InvalidParameter(_))
        ));
        let ok = SphericalAlign::new(g(), 1.0, 4).unwrap();
        assert!(matches!(
            ok.with_max_iter(0),
            Err(Error::InvalidParameter(_))
        ));
    }

    #[test]
    fn rejects_foreign_prepared_and_workspace() {
        let shape: Vec<Point> = (0..5)
            .map(|i| [i as f64, (i * i) as f64 * 0.1, 0.0])
            .collect();
        let small = SphericalAlign::new(Groups::single(5), 1.0, 6).unwrap();
        let large = SphericalAlign::new(Groups::single(5), 1.0, 10).unwrap();
        let foreign = small.prepare(&shape).unwrap();
        let own = large.prepare(&shape).unwrap();
        let mut ws = large.workspace();
        assert!(large.align_prepared(&foreign, &own, &mut ws).is_err());
        assert!(large.align_prepared(&own, &foreign, &mut ws).is_err());
        let mut foreign_ws = small.workspace();
        assert!(large.align_prepared(&own, &own, &mut foreign_ws).is_err());
        assert!(large.align_prepared(&own, &own, &mut ws).is_ok());
    }
}
