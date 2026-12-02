use crate::blocks::assignment::{solve_with, Workspace as LapWorkspace};
use crate::blocks::groups::Groups;
use crate::{Error, Point, Result};

#[derive(Debug, Default, Clone)]
pub struct Workspace {
    lap: LapWorkspace,
    cost: Vec<f64>,
}

/// Matches reference atoms to target atoms of the paired group, optimally under a truncated cost: a matched pair costs its squared distance and is only allowed within `tolerance`, every unmatched atom on either side costs `tolerance^2 / 2`.
///
/// Returns the pairs (reference index, target index) sorted by reference index and the total cost. Extra trailing target groups are ignored. Ties are resolved by the deterministic order of the underlying assignment solver.
pub fn assign(
    reference: &[Point],
    target: &[Point],
    reference_groups: &Groups,
    target_groups: &Groups,
    tolerance: f64,
    ws: &mut Workspace,
) -> Result<(Vec<(u32, u32)>, f64)> {
    if !(tolerance.is_finite() && tolerance > 0.0 && (tolerance * tolerance).is_normal()) {
        return Err(Error::InvalidParameter(
            "tolerance must be finite and positive, with a normal square".into(),
        ));
    }
    for (len, expected) in [
        (reference.len(), reference_groups.n_atoms()),
        (target.len(), target_groups.n_atoms()),
    ] {
        if len != expected {
            return Err(Error::ShapeMismatch {
                expected,
                found: len,
            });
        }
    }
    if reference_groups.iter().count() > target_groups.iter().count() {
        return Err(Error::InvalidGroups(
            "the reference has more groups than the target".into(),
        ));
    }

    let tol2 = tolerance * tolerance;
    let unmatched = tol2 / 2.0;
    let mut pairs = Vec::new();
    let mut total = 0.0;
    let mut cost = std::mem::take(&mut ws.cost);
    for (rows, cols) in reference_groups.iter().zip(target_groups.iter()) {
        let (n_r, n_t) = (rows.len(), cols.len());
        let n = n_r + n_t;
        // Larger than any feasible total, so a forbidden cell is never chosen while the all-dummy assignment exists.
        let forbidden = tol2 * (2 * n + 2) as f64;
        cost.clear();
        cost.resize(n * n, 0.0);
        for (a, &i) in rows.iter().enumerate() {
            let r = reference[i as usize];
            for (b, &j) in cols.iter().enumerate() {
                let t = target[j as usize];
                let d2: f64 = (0..3).map(|c| (r[c] - t[c]).powi(2)).sum();
                cost[a * n + b] = if d2 <= tol2 { d2 } else { forbidden };
            }
            for b in 0..n_r {
                cost[a * n + n_t + b] = if a == b { unmatched } else { forbidden };
            }
        }
        for b in 0..n_t {
            let row = (n_r + b) * n;
            for c in 0..n_t {
                cost[row + c] = if b == c { unmatched } else { forbidden };
            }
        }
        let (chosen, _) = solve_with(&mut ws.lap, &cost, n, n)?;
        for (a, &c) in chosen.iter().take(n_r).enumerate() {
            if (c as usize) < n_t {
                let (i, j) = (rows[a], cols[c as usize]);
                let d2: f64 = (0..3)
                    .map(|k| (reference[i as usize][k] - target[j as usize][k]).powi(2))
                    .sum();
                total += d2 - 2.0 * unmatched;
                pairs.push((i, j));
            }
        }
        total += (n_r + n_t) as f64 * unmatched;
    }
    ws.cost = cost;
    pairs.sort_unstable();
    Ok((pairs, total))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};

    fn d2(a: Point, b: Point) -> f64 {
        (0..3).map(|c| (a[c] - b[c]).powi(2)).sum()
    }

    struct Brute<'a> {
        r: &'a [Point],
        t: &'a [Point],
        rl: &'a [usize],
        tl: &'a [usize],
        tol2: f64,
        used: Vec<bool>,
        pairs: Vec<(u32, u32)>,
        best: (f64, Vec<(u32, u32)>),
    }

    impl Brute<'_> {
        fn run(&mut self, i: usize, cost: f64) {
            if i == self.r.len() {
                let k = self.pairs.len();
                let n_unmatched = (self.r.len() - k) + (self.t.len() - k);
                let total = cost + n_unmatched as f64 * self.tol2 / 2.0;
                if total < self.best.0 {
                    self.best = (total, self.pairs.clone());
                }
                return;
            }
            self.run(i + 1, cost);
            for j in 0..self.t.len() {
                let d = d2(self.r[i], self.t[j]);
                if !self.used[j] && self.rl[i] == self.tl[j] && d <= self.tol2 {
                    self.used[j] = true;
                    self.pairs.push((i as u32, j as u32));
                    self.run(i + 1, cost + d);
                    self.pairs.pop();
                    self.used[j] = false;
                }
            }
        }
    }

    fn groups_of(labels: &[usize]) -> Groups {
        let members = (0..2)
            .map(|l| {
                (0..labels.len() as u32)
                    .filter(|&i| labels[i as usize] == l)
                    .collect()
            })
            .collect();
        Groups::new(members, labels.len()).unwrap()
    }

    fn random_case(
        rng: &mut rand_chacha::ChaCha8Rng,
        tol: f64,
    ) -> (Vec<Point>, Vec<Point>, Vec<usize>, Vec<usize>) {
        let n_r = rng.gen_range(2..=5);
        let n_t = rng.gen_range(2..=5);
        let mut pts = |n: usize| -> (Vec<Point>, Vec<usize>) {
            let p = (0..n)
                .map(|_| {
                    [
                        rng.gen_range(0.0..2.0 * tol),
                        rng.gen_range(0.0..2.0 * tol),
                        rng.gen_range(0.0..2.0 * tol),
                    ]
                })
                .collect();
            let mut l: Vec<usize> = (0..n).map(|_| rng.gen_range(0..2)).collect();
            l[0] = 0;
            l[1] = 1;
            (p, l)
        };
        let (r, rl) = pts(n_r);
        let (t, tl) = pts(n_t);
        (r, t, rl, tl)
    }

    #[test]
    fn partial_matches_brute_force() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(7);
        let tol = 0.6;
        let mut ws = Workspace::default();
        for case in 0..400 {
            let (r, t, rl, tl) = random_case(&mut rng, tol);
            let mut brute = Brute {
                r: &r,
                t: &t,
                rl: &rl,
                tl: &tl,
                tol2: tol * tol,
                used: vec![false; t.len()],
                pairs: Vec::new(),
                best: (f64::INFINITY, Vec::new()),
            };
            brute.run(0, 0.0);
            let best = brute.best;
            let (pairs, total) =
                assign(&r, &t, &groups_of(&rl), &groups_of(&tl), tol, &mut ws).unwrap();
            assert!(
                (total - best.0).abs() < 1e-12,
                "case {case}: {total} vs {}",
                best.0
            );
            assert_eq!(pairs, best.1, "case {case}");
        }
    }

    #[test]
    fn partial_never_matches_beyond_tolerance() {
        let r = [[0.0; 3], [5.0, 0.0, 0.0]];
        let t = [[0.0, 0.0, 1.0], [5.0, 0.0, 0.5], [9.0, 9.0, 9.0]];
        let g = Groups::single(2);
        let gt = Groups::single(3);
        let (pairs, total) = assign(&r, &t, &g, &gt, 0.9, &mut Workspace::default()).unwrap();
        assert_eq!(pairs, vec![(1, 1)]);
        let expected = 0.25 + 3.0 * 0.81 / 2.0;
        assert!((total - expected).abs() < 1e-12);
        assert!(assign(&r, &t, &g, &gt, f64::NAN, &mut Workspace::default()).is_err());
        assert!(assign(&r, &t, &g, &gt, 0.0, &mut Workspace::default()).is_err());
        for bad in [1e-200, 1e160] {
            assert!(assign(&r, &t, &g, &gt, bad, &mut Workspace::default()).is_err());
        }
    }
}
