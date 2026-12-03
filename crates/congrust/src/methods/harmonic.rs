use crate::aligner::GroupAligner;
use crate::alignment::Method;
use crate::blocks::geometry::{centered, check_finite, check_magnitude};
use crate::blocks::groups::Groups;
use crate::blocks::radial::{self, panel_count, Projection, Rule};
use crate::blocks::so3::Grid;
use crate::methods::spherical::{search, SearchSettings, SearchWorkspace};
use crate::{Alignment, Error, Point, Result};
use std::sync::Arc;

const MAX_POINTS_PER_SIGMA: usize = 64;
const MAX_PROJECTION_BYTES: f64 = 1073741824.0;

/// Global alignment as in `SphericalKernel`, with the overlap coefficients computed from a radial projection of each structure instead of from every atom pair.
///
/// The overlap coefficients of a pair cost the same for any atom count; the refinement of the starts still grows with the atoms. In timings on random 28 to 1000 atom clusters it was comparable to `SphericalKernel` from about 60 atoms, slower below, and never reliably faster, so it offers no speed advantage. It keeps a projection per structure for the whole batch: `groups * nodes * (lmax + 1)^2` complex numbers, where `nodes` is `points_per_sigma` times the structure radius over `scale` (plus seven). Structures whose projection would exceed 1 GiB are rejected.
#[derive(Debug, Clone)]
pub(crate) struct HarmonicAlign {
    groups: Groups,
    settings: SearchSettings,
    points_per_sigma: usize,
    rule: Arc<Rule>,
    grid: Arc<Grid>,
}

impl HarmonicAlign {
    /// `scale`, `lmax` and the search settings mean what they do in `SphericalKernel`; `points_per_sigma` starts at `DEFAULT_POINTS_PER_SIGMA`.
    pub fn new(groups: Groups, scale: f64, lmax: usize) -> Result<HarmonicAlign> {
        let settings = SearchSettings::new(scale, lmax)?;
        let points = radial::DEFAULT_POINTS_PER_SIGMA;
        Ok(HarmonicAlign {
            groups,
            settings,
            points_per_sigma: points,
            rule: Arc::new(Rule::new(points)),
            grid: Arc::new(Grid::new(lmax)),
        })
    }

    /// The same settings applied to other `groups`, sharing this aligner's rotation grid and quadrature rule.
    pub fn with_groups(&self, groups: Groups) -> HarmonicAlign {
        HarmonicAlign {
            groups,
            ..self.clone()
        }
    }

    /// Checks the settings that relate to each other; alignment calls this first.
    pub fn validate(&self) -> Result<()> {
        self.settings.validate()
    }

    /// Gauss-Legendre points per radial panel of width `scale`, from 1 to 64.
    pub fn with_points_per_sigma(mut self, points: usize) -> Result<Self> {
        if !(1..=MAX_POINTS_PER_SIGMA).contains(&points) {
            return Err(Error::InvalidParameter(format!(
                "points_per_sigma must be between 1 and {MAX_POINTS_PER_SIGMA}, got {points}"
            )));
        }
        self.points_per_sigma = points;
        self.rule = Arc::new(Rule::new(points));
        Ok(self)
    }

    /// With `strict`, a grid with no peaks is an `Error::Degenerate` instead of an identity start tagged `Source::Fallback`.
    pub fn with_strict(mut self, strict: bool) -> Self {
        self.settings.strict = strict;
        self
    }

    pub fn with_invert(mut self, invert: bool) -> Self {
        self.settings.invert = invert;
        self
    }

    pub fn with_n_peaks(mut self, n_peaks: usize) -> Result<Self> {
        self.settings = self.settings.with_n_peaks(n_peaks)?;
        Ok(self)
    }

    pub fn with_n_refine_peaks(mut self, n_refine_peaks: usize) -> Self {
        self.settings.n_refine_peaks = n_refine_peaks;
        self
    }

    pub fn with_max_iter(mut self, max_iter: usize) -> Result<Self> {
        self.settings = self.settings.with_max_iter(max_iter)?;
        Ok(self)
    }

    pub fn scale(&self) -> f64 {
        self.settings.scale
    }

    pub fn lmax(&self) -> usize {
        self.settings.lmax
    }

    pub fn points_per_sigma(&self) -> usize {
        self.points_per_sigma
    }

    pub fn invert(&self) -> bool {
        self.settings.invert
    }

    pub fn n_peaks(&self) -> usize {
        self.settings.n_peaks
    }

    pub fn n_refine_peaks(&self) -> usize {
        self.settings.n_refine_peaks
    }

    pub fn max_iter(&self) -> usize {
        self.settings.max_iter
    }

    pub fn strict(&self) -> bool {
        self.settings.strict
    }
}

#[derive(Debug, Clone)]
pub(crate) struct HarmonicPrepared {
    centred: Vec<Point>,
    centroid: Point,
    groups: Groups,
    projection: Projection,
}

#[derive(Debug)]
pub(crate) struct HarmonicWorkspace {
    grid_size: usize,
    lmax: usize,
    search: SearchWorkspace,
}

impl GroupAligner for HarmonicAlign {
    type Prepared = HarmonicPrepared;
    type Workspace = HarmonicWorkspace;

    fn producer(&self) -> Method {
        Method::HarmonicAlign
    }

    fn groups(&self) -> &Groups {
        &self.groups
    }

    fn prepare(&self, structure: &[Point]) -> Result<HarmonicPrepared> {
        self.validate()?;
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
        let radius = radial::radius(&centred);
        let panels = panel_count(radius, self.settings.scale);
        let width = ((self.settings.lmax + 1) * (self.settings.lmax + 1)) as f64;
        let n_groups = self.groups.iter().count() as f64;
        let bytes = n_groups * panels as f64 * self.points_per_sigma as f64 * width * 16.0;
        if bytes > MAX_PROJECTION_BYTES {
            let width_text = if panels == usize::MAX {
                "too many panels".to_string()
            } else {
                format!("{panels} panels wide")
            };
            return Err(Error::InvalidParameter(format!(
                "a structure of radius {radius:.6e} is {width_text} at scale {:e}, and its radial projection would need {:.2} GiB (limit 1 GiB); use a larger scale or drop the far outlier",
                self.settings.scale,
                bytes / MAX_PROJECTION_BYTES,
            )));
        }
        let projection = Projection::with_rule(
            &centred,
            &self.groups,
            self.settings.scale,
            self.settings.lmax,
            &self.rule,
        );
        Ok(HarmonicPrepared {
            centred,
            centroid,
            groups: self.groups.clone(),
            projection,
        })
    }

    fn workspace(&self) -> HarmonicWorkspace {
        HarmonicWorkspace {
            grid_size: self.grid.size(),
            lmax: self.settings.lmax,
            search: SearchWorkspace::new(&self.grid, self.settings.lmax),
        }
    }

    fn align_prepared(
        &self,
        reference: &HarmonicPrepared,
        target: &HarmonicPrepared,
        ws: &mut HarmonicWorkspace,
    ) -> Result<Alignment> {
        self.validate()?;
        let n_atoms = self.groups.n_atoms();
        for prepared in [reference, target] {
            if prepared.centred.len() != n_atoms {
                return Err(Error::ShapeMismatch {
                    expected: n_atoms,
                    found: prepared.centred.len(),
                });
            }
            let p = &prepared.projection;
            if p.lmax() != self.settings.lmax
                || p.points_per_sigma() != self.points_per_sigma
                || p.scale() != self.settings.scale
                || prepared.groups != self.groups
            {
                return Err(Error::InvalidParameter(
                    "structure was prepared by an aligner with different scale, lmax, points_per_sigma or groups".into(),
                ));
            }
        }
        if ws.grid_size != self.grid.size() || ws.lmax != self.settings.lmax {
            return Err(Error::InvalidParameter(
                "workspace was created by a different aligner".into(),
            ));
        }
        radial::coefficients(
            &reference.projection,
            &target.projection,
            &mut ws.search.coefficients,
        );
        let best = search(
            &self.settings,
            &self.grid,
            &self.groups,
            &reference.centred,
            &target.centred,
            &mut ws.search,
        )?;
        Ok(best.finish_centred(
            &reference.centred,
            &target.centred,
            reference.centroid,
            target.centroid,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::methods::SphericalKernel;
    use rand::seq::SliceRandom;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn cluster(rng: &mut ChaCha8Rng, n: usize) -> Vec<Point> {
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

    fn groups() -> Groups {
        Groups::new(vec![(0..8).collect(), (8..20).collect()], 20).unwrap()
    }

    fn rotate_z(points: &[Point], angle: f64) -> Vec<Point> {
        let (s, c) = angle.sin_cos();
        points
            .iter()
            .map(|p| [c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]])
            .collect()
    }

    #[test]
    fn matches_spherical_alignment() {
        let mut rng = ChaCha8Rng::seed_from_u64(61);
        let harmonic = HarmonicAlign::new(groups(), 1.0, 8).unwrap();
        let spherical = SphericalKernel::new(groups(), 1.0, 8).unwrap();
        for _ in 0..5 {
            let reference = cluster(&mut rng, 20);
            let mut order: Vec<usize> = (0..8).collect();
            order.shuffle(&mut rng);
            let mut tail: Vec<usize> = (8..20).collect();
            tail.shuffle(&mut rng);
            order.extend(tail);
            let moved = rotate_z(&reference, rng.gen_range(0.0..6.0));
            let target: Vec<Point> = order.iter().map(|&i| moved[i]).collect();
            let a = harmonic.align(&reference, &target).unwrap();
            let b = spherical.align(&reference, &target).unwrap();
            assert!((a.distance - b.distance).abs() < 1e-6, "{a:?} {b:?}");
            assert!(a.distance < 1e-8);
        }
    }

    #[test]
    fn matches_spherical_alignment_at_huge_scales() {
        let mut rng = ChaCha8Rng::seed_from_u64(62);
        let reference = cluster(&mut rng, 20);
        let target = rotate_z(&reference, 1.3);
        for scale in [1e103, 1e120] {
            let harmonic = HarmonicAlign::new(groups(), scale, 8).unwrap();
            let spherical = SphericalKernel::new(groups(), scale, 8).unwrap();
            let a = harmonic.align(&reference, &target).unwrap();
            let b = spherical.align(&reference, &target).unwrap();
            assert!(
                (a.distance - b.distance).abs() <= 1e-6 * b.distance.max(1e-12),
                "scale={scale:e}: {a:?} {b:?}"
            );
        }
    }

    #[test]
    fn rejects_bad_settings_and_foreign_inputs() {
        let g = || Groups::single(5);
        for scale in [0.0, f64::NAN, 1e-200] {
            assert!(HarmonicAlign::new(g(), scale, 4).is_err());
        }
        assert!(HarmonicAlign::new(g(), 1.0, 65).is_err());
        let ok = || HarmonicAlign::new(g(), 1.0, 4).unwrap();
        for points in [0, 65] {
            assert!(ok().with_points_per_sigma(points).is_err());
        }
        assert!(ok().with_n_peaks(0).is_err());
        assert!(ok().with_max_iter(0).is_err());
        assert!(ok().with_n_refine_peaks(11).validate().is_err());

        let shape: Vec<Point> = (0..5)
            .map(|i| [i as f64, (i * i) as f64 * 0.1, 0.0])
            .collect();
        let method = ok();
        let own = method.prepare(&shape).unwrap();
        let mut ws = method.workspace();
        for other in [
            HarmonicAlign::new(g(), 1.5, 4).unwrap(),
            HarmonicAlign::new(g(), 1.0, 6).unwrap(),
            ok().with_points_per_sigma(8).unwrap(),
            ok().with_groups(Groups::new(vec![vec![0, 1], vec![2, 3, 4]], 5).unwrap()),
        ] {
            let foreign = other.prepare(&shape).unwrap();
            assert!(method.align_prepared(&foreign, &own, &mut ws).is_err());
            assert!(method.align_prepared(&own, &foreign, &mut ws).is_err());
        }
        let mut foreign_ws = HarmonicAlign::new(g(), 1.0, 6).unwrap().workspace();
        assert!(method.align_prepared(&own, &own, &mut foreign_ws).is_err());
        assert!(method.align_prepared(&own, &own, &mut ws).is_ok());
    }

    #[test]
    fn far_outlier_is_rejected_before_allocating() {
        let method = HarmonicAlign::new(Groups::single(3), 0.8, 10).unwrap();
        let far = [[0.0; 3], [1.0, 0.0, 0.0], [1e12, 0.0, 0.0]];
        match method.prepare(&far) {
            Err(Error::InvalidParameter(m)) => assert!(m.contains("scale"), "{m}"),
            other => panic!("expected a parameter error, got {other:?}"),
        }
    }
}
