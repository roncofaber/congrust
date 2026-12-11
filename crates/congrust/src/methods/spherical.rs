use crate::aligner::{builders, public_aligner, GroupAligner, Labeled, Recompose};
use crate::alignment::{Method, Source};
use crate::blocks::cell::Cell;
use crate::blocks::geometry::{centered, check_finite, check_magnitude};
use crate::blocks::groups::Groups;
use crate::blocks::overlap::{
    coefficients, direct_overlap, Coefficients, Harmonics, OverlapScratch,
};
use crate::blocks::refine::{self, best_of_starts, rotate_into, Start};
use crate::blocks::rotation::matmul;
use crate::blocks::so3::{is_flat, peaks_with, Grid, GridWorkspace, PeakWorkspace};
use crate::{Alignment, Error, Point, Result};
use std::f64::consts::PI;
use std::sync::Arc;

const MAX_LMAX: usize = 64;
const PEAK_REFINE_ITER: usize = 50;
const PEAK_REFINE_TOL: f64 = 1e-6;
const IDENTITY: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

pub(super) fn check_scale(scale: f64) -> Result<()> {
    if !(scale.is_finite() && scale > 0.0) {
        return Err(Error::InvalidParameter(format!(
            "scale must be finite and positive, got {scale}"
        )));
    }
    let width = 4.0 * scale * scale;
    if !width.is_normal() || !(1.0 / width).is_normal() {
        return Err(Error::InvalidParameter(format!(
            "scale {scale} is too small or too large, use a value between 7.5e-155 and 3.3e153"
        )));
    }
    Ok(())
}

pub(super) fn check_tolerance(name: &str, value: f64) -> Result<()> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        Err(Error::InvalidParameter(format!(
            "{name} must be finite and non-negative, got {value}"
        )))
    }
}

pub(super) fn check_lmax(lmax: usize) -> Result<()> {
    if lmax > MAX_LMAX {
        return Err(Error::InvalidParameter(format!(
            "lmax must be at most {MAX_LMAX}, got {lmax}"
        )));
    }
    Ok(())
}

public_aligner! {
    /// Global alignment by the Gaussian overlap of the two structures over a rotation-group FFT grid, every grid peak refined by alternating assignment and Kabsch fits.
    SphericalAlign(SphericalKernel)
}

impl SphericalAlign {
    /// Checks the settings that relate to each other, which the builder methods accept in any order; alignment checks them too.
    pub fn validate(&self) -> Result<()> {
        self.0.template().validate()
    }

    /// `scale` is the absolute Gaussian width sigma in the coordinates' length units; `lmax` (at most 64) is the harmonic cutoff and fixes the rotation grid.
    pub fn new(scale: f64, lmax: usize) -> Result<Self> {
        Ok(Self(Labeled::from_kernel(SphericalKernel::new(
            Groups::single(0),
            scale,
            lmax,
        )?)))
    }

    pub fn scale(&self) -> f64 {
        self.0.template().settings.scale
    }

    pub fn lmax(&self) -> usize {
        self.0.template().settings.lmax
    }

    pub fn invert(&self) -> bool {
        self.0.template().invert()
    }

    pub fn strict(&self) -> bool {
        self.0.template().strict()
    }

    pub fn n_peaks(&self) -> usize {
        self.0.template().settings.n_peaks
    }

    pub fn n_refine_peaks(&self) -> usize {
        self.0.template().settings.n_refine_peaks
    }

    pub fn max_iter(&self) -> usize {
        self.0.template().settings.max_iter
    }
}

builders!(SphericalAlign;
    plain { with_strict(strict: bool), with_invert(invert: bool), with_n_refine_peaks(n_refine_peaks: usize) }
    checked { with_n_peaks(n_peaks: usize), with_max_iter(max_iter: usize) });

impl Recompose for SphericalKernel {
    fn recompose(&self, groups: Groups, _cell: Option<&Cell>) -> Result<Self> {
        Ok(self.with_groups(groups))
    }
}

/// Global alignment by the Gaussian overlap of the two structures, summed within permutation groups only, over a rotation-group FFT grid; the best `n_refine_peaks` grid peaks first get a local refinement (quasi-Newton ascent of the overlap off the grid), and every peak is then refined by alternating assignment and Kabsch fits.
#[derive(Debug, Clone)]
pub(crate) struct SphericalKernel {
    groups: Groups,
    settings: SearchSettings,
    grid: Arc<Grid>,
}

impl SphericalKernel {
    /// `scale` is the absolute Gaussian width sigma in the coordinates' length units, so the overlap kernel is `exp(-|a-b|^2 / (4 scale^2))`; `lmax` (at most 64) is the harmonic cutoff and fixes the rotation grid, which costs memory growing as `lmax^4`.
    pub fn new(groups: Groups, scale: f64, lmax: usize) -> Result<SphericalKernel> {
        Ok(SphericalKernel {
            groups,
            settings: SearchSettings::new(scale, lmax)?,
            grid: Arc::new(Grid::new(lmax)),
        })
    }

    /// The same settings applied to other `groups`, sharing this aligner's rotation grid.
    pub fn with_groups(&self, groups: Groups) -> SphericalKernel {
        SphericalKernel {
            groups,
            ..self.clone()
        }
    }

    /// Checks the settings that relate to each other; the builder methods accept them in any order, and alignment calls this first.
    pub fn validate(&self) -> Result<()> {
        self.settings.validate()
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

    pub fn invert(&self) -> bool {
        self.settings.invert
    }

    pub fn strict(&self) -> bool {
        self.settings.strict
    }
}

fn exp_rotation(omega: [f64; 3]) -> [[f64; 3]; 3] {
    let angle = (omega[0] * omega[0] + omega[1] * omega[1] + omega[2] * omega[2]).sqrt();
    if angle < 1e-300 {
        return IDENTITY;
    }
    let k = omega.map(|x| x / angle);
    let (s, c) = angle.sin_cos();
    let v = 1.0 - c;
    [
        [
            c + k[0] * k[0] * v,
            k[0] * k[1] * v - k[2] * s,
            k[0] * k[2] * v + k[1] * s,
        ],
        [
            k[1] * k[0] * v + k[2] * s,
            c + k[1] * k[1] * v,
            k[1] * k[2] * v - k[0] * s,
        ],
        [
            k[2] * k[0] * v - k[1] * s,
            k[2] * k[1] * v + k[0] * s,
            c + k[2] * k[2] * v,
        ],
    ]
}

/// BFGS ascent of the direct overlap over rotations of `target` (scaled by `s`), starting at `start`, on the space-frame rotation vector; the first trial rotation turns by at most `max_step` radians. Only increases are accepted, so the result never has a lower overlap than `start`.
#[allow(clippy::too_many_arguments)]
fn refine_peak(
    reference: &[Point],
    target: &[Point],
    groups: &Groups,
    scale: f64,
    s: f64,
    start: [[f64; 3]; 3],
    max_step: f64,
    rotated: &mut Vec<Point>,
) -> [[f64; 3]; 3] {
    refine_peak_counted(
        reference, target, groups, scale, s, start, max_step, rotated, &mut 0,
    )
}

#[allow(clippy::too_many_arguments)]
fn refine_peak_counted(
    reference: &[Point],
    target: &[Point],
    groups: &Groups,
    scale: f64,
    s: f64,
    start: [[f64; 3]; 3],
    max_step: f64,
    rotated: &mut Vec<Point>,
    evals: &mut usize,
) -> [[f64; 3]; 3] {
    let norm3 = |g: [f64; 3]| (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
    let mut rotation = start;
    rotate_into(rotated, &rotation, s, target);
    let (mut value, mut grad) = direct_overlap(reference, rotated, groups, scale);
    *evals += 1;
    let mut t0 = scale * scale;
    let first = norm3(grad);
    if first > 0.0 {
        t0 = t0.min(max_step / first);
    }
    // Inverse Hessian approximation of the negated overlap.
    let mut h = [[t0, 0.0, 0.0], [0.0, t0, 0.0], [0.0, 0.0, t0]];
    for _ in 0..PEAK_REFINE_ITER {
        let p: [f64; 3] =
            std::array::from_fn(|i| h[i][0] * grad[0] + h[i][1] * grad[1] + h[i][2] * grad[2]);
        let p_norm = norm3(p);
        let mut alpha = 1.0;
        let mut accepted = None;
        while alpha * p_norm >= PEAK_REFINE_TOL {
            let step = p.map(|x| alpha * x);
            let trial = matmul(&exp_rotation(step), &rotation);
            rotate_into(rotated, &trial, s, target);
            let (v, g) = direct_overlap(reference, rotated, groups, scale);
            *evals += 1;
            if v > value {
                accepted = Some((trial, v, g, step));
                break;
            }
            alpha *= 0.5;
        }
        let Some((trial, v, g, step)) = accepted else {
            break;
        };
        let y: [f64; 3] = std::array::from_fn(|i| grad[i] - g[i]);
        let sy = step[0] * y[0] + step[1] * y[1] + step[2] * y[2];
        rotation = trial;
        value = v;
        grad = g;
        if norm3(step) < PEAK_REFINE_TOL {
            break;
        }
        if sy > 1e-300 {
            let rho = 1.0 / sy;
            let hy: [f64; 3] =
                std::array::from_fn(|i| h[i][0] * y[0] + h[i][1] * y[1] + h[i][2] * y[2]);
            let yhy = y[0] * hy[0] + y[1] * hy[1] + y[2] * hy[2];
            for i in 0..3 {
                for j in 0..3 {
                    h[i][j] += (1.0 + rho * yhy) * rho * step[i] * step[j]
                        - rho * (hy[i] * step[j] + step[i] * hy[j]);
                }
            }
        }
    }
    rotation
}

#[derive(Debug, Clone)]
pub(crate) struct SphericalPrepared {
    centered: Vec<Point>,
    centroid: Point,
    harmonics: Harmonics,
}

#[derive(Debug)]
pub(crate) struct SphericalWorkspace {
    grid_size: usize,
    lmax: usize,
    scratch: OverlapScratch,
    search: SearchWorkspace,
}

/// The settings of the rotation search shared by the methods that differ only in how they compute the overlap coefficients.
#[derive(Debug, Clone, Copy)]
pub(super) struct SearchSettings {
    pub scale: f64,
    pub lmax: usize,
    pub invert: bool,
    pub n_peaks: usize,
    pub n_refine_peaks: usize,
    pub max_iter: usize,
    pub strict: bool,
}

impl SearchSettings {
    pub(super) fn new(scale: f64, lmax: usize) -> Result<SearchSettings> {
        check_scale(scale)?;
        check_lmax(lmax)?;
        Ok(SearchSettings {
            scale,
            lmax,
            invert: false,
            n_peaks: 10,
            n_refine_peaks: 1,
            max_iter: 50,
            strict: false,
        })
    }

    pub(super) fn with_n_peaks(mut self, n_peaks: usize) -> Result<Self> {
        if n_peaks == 0 {
            return Err(Error::InvalidParameter("n_peaks must be at least 1".into()));
        }
        self.n_peaks = n_peaks;
        Ok(self)
    }

    pub(super) fn with_max_iter(mut self, max_iter: usize) -> Result<Self> {
        if max_iter == 0 {
            return Err(Error::InvalidParameter(
                "max_iter must be at least 1".into(),
            ));
        }
        self.max_iter = max_iter;
        Ok(self)
    }

    pub(super) fn validate(&self) -> Result<()> {
        if self.n_refine_peaks > self.n_peaks {
            return Err(Error::InvalidParameter(format!(
                "n_refine_peaks must be at most n_peaks, got n_refine_peaks {} and n_peaks {}",
                self.n_refine_peaks, self.n_peaks
            )));
        }
        Ok(())
    }
}

/// Buffers of one search; the caller fills `coefficients` before calling `search`.
#[derive(Debug)]
pub(super) struct SearchWorkspace {
    pub coefficients: Coefficients,
    grid: GridWorkspace,
    values: Vec<f64>,
    mirrored: Vec<f64>,
    peaks: Vec<usize>,
    peak_scratch: PeakWorkspace,
    rotated: Vec<Point>,
    refine: refine::Workspace,
    starts: Vec<Start>,
}

impl SearchWorkspace {
    pub(super) fn new(grid: &Grid, lmax: usize) -> SearchWorkspace {
        SearchWorkspace {
            coefficients: Coefficients::new(lmax),
            grid: grid.workspace(),
            values: Vec::new(),
            mirrored: Vec::new(),
            peaks: Vec::new(),
            peak_scratch: PeakWorkspace::new(grid.size()),
            rotated: Vec::new(),
            refine: refine::Workspace::default(),
            starts: Vec::new(),
        }
    }
}

/// Finds the best alignment from the overlap coefficients in `ws.coefficients`: grid peaks, local peak refinement, then refinement of every start. The translation is left for the caller.
pub(super) fn search(
    settings: &SearchSettings,
    grid: &Grid,
    groups: &Groups,
    reference: &[Point],
    target: &[Point],
    ws: &mut SearchWorkspace,
) -> Result<Alignment> {
    let orientations: &[bool] = if settings.invert {
        &[false, true]
    } else {
        &[false]
    };
    let n = grid.size();
    ws.starts.clear();
    if settings.invert {
        grid.evaluate_pair(
            &ws.coefficients,
            &mut ws.grid,
            &mut ws.values,
            &mut ws.mirrored,
        );
    } else {
        grid.evaluate(&ws.coefficients, false, &mut ws.grid, &mut ws.values);
    }
    for &inverted in orientations {
        let values = if inverted { &ws.mirrored } else { &ws.values };
        peaks_with(
            values,
            n,
            settings.n_peaks,
            &mut ws.peak_scratch,
            &mut ws.peaks,
        );
        if is_flat(values) {
            ws.peaks.clear();
        }
        let s = if inverted { -1.0 } else { 1.0 };
        if ws.peaks.is_empty() {
            if settings.strict {
                return Err(Error::Degenerate(
                    "the rotation grid has no overlap peak".into(),
                ));
            }
            ws.starts.push(Start {
                rotation: IDENTITY,
                inverted,
                source: Source::Fallback,
            });
        }
        for (k, &peak) in ws.peaks.iter().enumerate() {
            let rank = k as u32;
            let raw = grid.rotation(peak);
            ws.starts.push(Start {
                rotation: raw,
                inverted,
                source: Source::GridPeak {
                    rank,
                    refined: false,
                },
            });
            if k < settings.n_refine_peaks {
                let refined = refine_peak(
                    reference,
                    target,
                    groups,
                    settings.scale,
                    s,
                    raw,
                    PI / (settings.lmax + 1) as f64,
                    &mut ws.rotated,
                );
                ws.starts.push(Start {
                    rotation: refined,
                    inverted,
                    source: Source::GridPeak {
                        rank,
                        refined: true,
                    },
                });
            }
        }
    }
    best_of_starts(
        reference,
        target,
        groups,
        &ws.starts,
        settings.max_iter,
        &mut ws.refine,
    )
}

impl GroupAligner for SphericalKernel {
    type Prepared = SphericalPrepared;
    type Workspace = SphericalWorkspace;

    fn producer(&self) -> Method {
        Method::SphericalAlign
    }

    fn groups(&self) -> &Groups {
        &self.groups
    }

    fn prepare(&self, structure: &[Point]) -> Result<SphericalPrepared> {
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
        let (centered, centroid) = centered(structure);
        check_magnitude(&centered, &centroid)?;
        let harmonics = Harmonics::new(&centered, self.settings.lmax);
        Ok(SphericalPrepared {
            centered,
            centroid,
            harmonics,
        })
    }

    fn workspace(&self) -> SphericalWorkspace {
        SphericalWorkspace {
            grid_size: self.grid.size(),
            lmax: self.settings.lmax,
            scratch: OverlapScratch::default(),
            search: SearchWorkspace::new(&self.grid, self.settings.lmax),
        }
    }

    fn align_prepared(
        &self,
        reference: &SphericalPrepared,
        target: &SphericalPrepared,
        ws: &mut SphericalWorkspace,
    ) -> Result<Alignment> {
        self.validate()?;
        let n_atoms = self.groups.n_atoms();
        for prepared in [reference, target] {
            if prepared.centered.len() != n_atoms {
                return Err(Error::ShapeMismatch {
                    expected: n_atoms,
                    found: prepared.centered.len(),
                });
            }
            if prepared.harmonics.lmax != self.settings.lmax
                || prepared.harmonics.radii.len() != n_atoms
            {
                return Err(Error::InvalidParameter(format!(
                    "structure was prepared with lmax {}, this aligner uses {}",
                    prepared.harmonics.lmax, self.settings.lmax
                )));
            }
        }
        if ws.grid_size != self.grid.size() || ws.lmax != self.settings.lmax {
            return Err(Error::InvalidParameter(
                "workspace was created by a different aligner".into(),
            ));
        }

        coefficients(
            &reference.harmonics,
            &target.harmonics,
            &self.groups,
            self.settings.scale,
            &mut ws.search.coefficients,
            &mut ws.scratch,
        );
        let best = search(
            &self.settings,
            &self.grid,
            &self.groups,
            &reference.centered,
            &target.centered,
            &mut ws.search,
        )?;
        Ok(best.finish_centered(
            &reference.centered,
            &target.centered,
            reference.centroid,
            target.centroid,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::geometry::centered;
    use crate::test_util::{random_cluster, random_rotation};
    use rand::seq::SliceRandom;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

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
    fn public_aligner_reports_its_settings() {
        let aligner = SphericalAlign::new(0.7, 6)
            .unwrap()
            .with_n_peaks(5)
            .unwrap()
            .with_n_refine_peaks(2)
            .with_max_iter(9)
            .unwrap()
            .with_invert(true)
            .with_strict(true);
        assert_eq!(
            (
                aligner.scale(),
                aligner.lmax(),
                aligner.n_peaks(),
                aligner.n_refine_peaks()
            ),
            (0.7, 6, 5, 2)
        );
        assert_eq!(
            (aligner.max_iter(), aligner.invert(), aligner.strict()),
            (9, true, true)
        );
    }

    #[test]
    fn recovers_rotated_permuted_copy() {
        let mut rng = ChaCha8Rng::seed_from_u64(21);
        let reference = random_cluster(&mut rng, 20);
        let aligner = SphericalKernel::new(groups_8_12(), 1.0, 10)
            .unwrap()
            .with_invert(true);

        let target = scrambled_copy(&mut rng, &reference, 1.0);
        let result = aligner.align(&reference, &target).unwrap();
        assert!(result.distance < 1e-8, "{}", result.distance);
        assert!(rms(&result.apply(&target).unwrap(), &reference) < 1e-9);

        let mirrored = scrambled_copy(&mut rng, &reference, -1.0);
        let result = aligner.align(&reference, &mirrored).unwrap();
        assert!(result.distance < 1e-8, "{}", result.distance);
        assert!(result.inverted);
        assert!(rms(&result.apply(&mirrored).unwrap(), &reference) < 1e-9);

        let strict = SphericalKernel::new(groups_8_12(), 1.0, 10)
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
            let aligner = SphericalKernel::new(Groups::single(shape.len()), 1.0, 6).unwrap();
            let other = transform(
                &shape,
                &[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                1.0,
                [1.0, 0.0, 0.0],
            );
            let result = aligner.align(&shape, &other).unwrap();
            assert!(result.distance.is_finite());
            assert!((rms(&result.apply(&other).unwrap(), &shape) - result.distance).abs() < 1e-9);
            assert!(result.rotation.iter().flatten().all(|x| x.is_finite()));
            assert!((det(&result.rotation) - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn rejects_bad_settings() {
        let g = || Groups::single(3);
        for scale in [0.0, -1.0, f64::NAN, f64::INFINITY, 1e-160, 1e-200, 1e160] {
            assert!(matches!(
                SphericalKernel::new(g(), scale, 4),
                Err(Error::InvalidParameter(_))
            ));
        }
        assert!(matches!(
            SphericalKernel::new(g(), 1.0, 65),
            Err(Error::InvalidParameter(_))
        ));
        let ok = SphericalKernel::new(g(), 1.0, 4).unwrap();
        assert!(matches!(
            ok.with_n_peaks(0),
            Err(Error::InvalidParameter(_))
        ));
        let ok = SphericalKernel::new(g(), 1.0, 4).unwrap();
        assert!(ok.with_n_refine_peaks(11).validate().is_err());
        let ok = SphericalKernel::new(g(), 1.0, 4).unwrap();
        assert!(matches!(
            ok.with_max_iter(0),
            Err(Error::InvalidParameter(_))
        ));
    }

    #[test]
    fn peak_and_refine_counts_may_be_set_in_any_order() {
        let shape: Vec<Point> = (0..5)
            .map(|i| [i as f64, (i * i) as f64 * 0.1, 0.0])
            .collect();
        let build = || SphericalKernel::new(Groups::single(5), 1.0, 4).unwrap();
        let either = build().with_n_refine_peaks(15).with_n_peaks(20).unwrap();
        assert!(either.validate().is_ok());
        assert!(either.align(&shape, &shape).is_ok());
        let both = build().with_n_peaks(20).unwrap().with_n_refine_peaks(15);
        assert!(both.validate().is_ok());
        let bad = build().with_n_refine_peaks(15);
        assert!(matches!(bad.validate(), Err(Error::InvalidParameter(_))));
        assert!(matches!(
            bad.align(&shape, &shape),
            Err(Error::InvalidParameter(_))
        ));
    }

    #[test]
    fn peak_refinement_increases_overlap() {
        for s in [1.0, -1.0] {
            let mut rng = ChaCha8Rng::seed_from_u64(33);
            let (reference, _) = centered(&random_cluster(&mut rng, 12));
            let groups = Groups::new(vec![(0..5).collect(), (5..12).collect()], 12).unwrap();
            let truth = random_rotation(&mut rng);
            let inv_truth: [[f64; 3]; 3] =
                std::array::from_fn(|i| std::array::from_fn(|j| truth[j][i]));
            let target = transform(&reference, &inv_truth, s, [0.0; 3]);

            let off = exp_rotation([0.1, -0.1, 0.1]);
            let start = matmul(&off, &truth);
            let mut rotated = Vec::new();
            rotate_into(&mut rotated, &start, s, &target);
            let (before, _) = direct_overlap(&reference, &rotated, &groups, 1.0);
            let refined = refine_peak(
                &reference,
                &target,
                &groups,
                1.0,
                s,
                start,
                0.5,
                &mut rotated,
            );
            rotate_into(&mut rotated, &refined, s, &target);
            let (after, _) = direct_overlap(&reference, &rotated, &groups, 1.0);
            assert!(after > before);
            let delta = matmul(&refined, &inv_truth);
            let angle = ((delta[0][0] + delta[1][1] + delta[2][2] - 1.0) / 2.0)
                .clamp(-1.0, 1.0)
                .acos();
            assert!(angle < 1e-3, "s = {s}: {angle}");
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn refine_peak_reference(
        reference: &[Point],
        target: &[Point],
        groups: &Groups,
        scale: f64,
        s: f64,
        start: [[f64; 3]; 3],
        max_step: f64,
        rotated: &mut Vec<Point>,
        evals: &mut usize,
    ) -> [[f64; 3]; 3] {
        let mut rotation = start;
        rotate_into(rotated, &rotation, s, target);
        let (mut value, mut grad) = direct_overlap(reference, rotated, groups, scale);
        *evals += 1;
        let norm = |g: [f64; 3]| (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
        let mut t = scale * scale;
        let first = norm(grad);
        if first > 0.0 {
            t = t.min(max_step / first);
        }
        for _ in 0..PEAK_REFINE_ITER {
            let n = norm(grad);
            let mut accepted = false;
            while t * n >= PEAK_REFINE_TOL {
                let trial = matmul(&exp_rotation(grad.map(|g| t * g)), &rotation);
                rotate_into(rotated, &trial, s, target);
                let (v, g) = direct_overlap(reference, rotated, groups, scale);
                *evals += 1;
                if v > value {
                    rotation = trial;
                    value = v;
                    grad = g;
                    accepted = true;
                    break;
                }
                t *= 0.5;
            }
            if !accepted {
                break;
            }
            t *= 2.0;
        }
        rotation
    }

    fn overlap_at(
        reference: &[Point],
        target: &[Point],
        groups: &Groups,
        scale: f64,
        s: f64,
        rotation: &[[f64; 3]; 3],
    ) -> f64 {
        let mut rotated = Vec::new();
        rotate_into(&mut rotated, rotation, s, target);
        direct_overlap(reference, &rotated, groups, scale).0
    }

    #[test]
    fn refine_peak_never_decreases_overlap() {
        let mut rng = ChaCha8Rng::seed_from_u64(77);
        let mut rotated = Vec::new();
        for trial in 0..40 {
            let n = 4 + (trial % 12) as u32;
            let (reference, _) = centered(&random_cluster(&mut rng, n as usize));
            let (target, _) = centered(&random_cluster(&mut rng, n as usize));
            let groups =
                Groups::new(vec![(0..n / 2).collect(), (n / 2..n).collect()], n as usize).unwrap();
            for s in [1.0, -1.0] {
                let start = random_rotation(&mut rng);
                let before = overlap_at(&reference, &target, &groups, 1.0, s, &start);
                let refined = refine_peak(
                    &reference,
                    &target,
                    &groups,
                    1.0,
                    s,
                    start,
                    0.5,
                    &mut rotated,
                );
                let after = overlap_at(&reference, &target, &groups, 1.0, s, &refined);
                assert!(after >= before, "{after} < {before}");
            }
        }

        let (reference, _) = centered(&random_cluster(&mut rng, 10));
        let groups = Groups::single(10);
        let truth = random_rotation(&mut rng);
        let inv: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| truth[j][i]));
        let target = transform(&reference, &inv, 1.0, [0.0; 3]);
        let refined = refine_peak(
            &reference,
            &target,
            &groups,
            1.0,
            1.0,
            truth,
            0.5,
            &mut rotated,
        );
        let at_peak = overlap_at(&reference, &target, &groups, 1.0, 1.0, &truth);
        assert!(overlap_at(&reference, &target, &groups, 1.0, 1.0, &refined) >= at_peak);

        let far: Vec<Point> = (0..6).map(|i| [1e3 + i as f64, 0.0, 0.0]).collect();
        let flat = refine_peak(
            &reference[..6],
            &far,
            &Groups::single(6),
            1.0,
            1.0,
            IDENTITY,
            0.5,
            &mut rotated,
        );
        assert_eq!(flat, IDENTITY);
    }

    #[test]
    fn quasi_newton_needs_at_most_half_the_overlap_evaluations() {
        let mut rng = ChaCha8Rng::seed_from_u64(91);
        let (reference, _) = centered(&random_cluster(&mut rng, 28));
        let groups = Groups::single(28);
        let truth = random_rotation(&mut rng);
        let inv: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| truth[j][i]));
        let target = transform(&reference, &inv, 1.0, [0.0; 3]);
        let mut rotated = Vec::new();
        let (mut old, mut new) = (0, 0);
        for _ in 0..10 {
            let axis = loop {
                let v: [f64; 3] = std::array::from_fn(|_| rng.gen_range(-1.0..1.0));
                let n2: f64 = v.iter().map(|x| x * x).sum();
                if n2 > 0.01 && n2 <= 1.0 {
                    break v.map(|x| x / n2.sqrt());
                }
            };
            let angle = rng.gen_range(0.1..0.2);
            let start = matmul(&exp_rotation(axis.map(|x| x * angle)), &truth);
            let a = refine_peak_reference(
                &reference,
                &target,
                &groups,
                1.0,
                1.0,
                start,
                0.5,
                &mut rotated,
                &mut old,
            );
            let b = refine_peak_counted(
                &reference,
                &target,
                &groups,
                1.0,
                1.0,
                start,
                0.5,
                &mut rotated,
                &mut new,
            );
            let (fa, fb) = (
                overlap_at(&reference, &target, &groups, 1.0, 1.0, &a),
                overlap_at(&reference, &target, &groups, 1.0, 1.0, &b),
            );
            assert!(fb >= fa - 1e-9);
        }
        assert!(2 * new <= old, "new {new}, old {old}");
    }

    #[test]
    fn rejects_foreign_prepared_and_workspace() {
        let shape: Vec<Point> = (0..5)
            .map(|i| [i as f64, (i * i) as f64 * 0.1, 0.0])
            .collect();
        let small = SphericalKernel::new(Groups::single(5), 1.0, 6).unwrap();
        let large = SphericalKernel::new(Groups::single(5), 1.0, 10).unwrap();
        let foreign = small.prepare(&shape).unwrap();
        let own = large.prepare(&shape).unwrap();
        let fewer = SphericalKernel::new(Groups::single(4), 1.0, 10).unwrap();
        let other_count = fewer.prepare(&shape[..4]).unwrap();
        let mut ws = large.workspace();
        assert!(large.align_prepared(&foreign, &own, &mut ws).is_err());
        assert!(large.align_prepared(&own, &foreign, &mut ws).is_err());
        assert!(matches!(
            large.align_prepared(&other_count, &own, &mut ws),
            Err(Error::ShapeMismatch { .. })
        ));
        let mut foreign_ws = small.workspace();
        assert!(large.align_prepared(&own, &own, &mut foreign_ws).is_err());
        assert!(large.align_prepared(&own, &own, &mut ws).is_ok());
    }

    #[test]
    fn flat_grids_fall_back_visibly_or_fail_when_strict() {
        let cases: [(Vec<Point>, Vec<Point>); 3] = [
            (vec![[0.0; 3]], vec![[1.0, 2.0, 3.0]]),
            (vec![[1.0, 2.0, 3.0]; 3], vec![[1.0, 2.0, 3.0]; 3]),
            (
                vec![[0.0, 0.0, -50.0], [0.0, 0.0, 50.0]],
                vec![[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]],
            ),
        ];
        for (reference, target) in &cases {
            let groups = || Groups::single(reference.len());
            let lax = SphericalKernel::new(groups(), 1.0, 6).unwrap();
            assert_eq!(
                lax.align(reference, target).unwrap().source,
                Source::Fallback
            );
            let strict = lax.with_strict(true);
            match strict.align(reference, target) {
                Err(Error::Degenerate(message)) => assert!(message.contains("grid"), "{message}"),
                other => panic!("expected a degenerate error, got {other:?}"),
            }
        }
        let mut rng = ChaCha8Rng::seed_from_u64(23);
        let reference = random_cluster(&mut rng, 20);
        let target = scrambled_copy(&mut rng, &reference, 1.0);
        let normal = SphericalKernel::new(groups_8_12(), 1.0, 10)
            .unwrap()
            .with_strict(true);
        let result = normal.align(&reference, &target).unwrap();
        assert!(matches!(result.source, Source::GridPeak { .. }));
    }

    #[test]
    fn source_reports_grid_peak() {
        let mut rng = ChaCha8Rng::seed_from_u64(22);
        let reference = random_cluster(&mut rng, 20);
        let target = scrambled_copy(&mut rng, &reference, 1.0);
        let aligner = SphericalKernel::new(groups_8_12(), 1.0, 10).unwrap();
        let result = aligner.align(&reference, &target).unwrap();
        assert!(matches!(result.source, Source::GridPeak { .. }));
    }
}
