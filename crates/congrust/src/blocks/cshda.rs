use crate::blocks::groups::Groups;
#[cfg(test)]
use crate::Permutation;
use crate::{Error, Point, Result};

/// Pairs sorted at a time per atom still to match.
const CHUNK_PER_ATOM: usize = 4;

#[derive(Debug, Default, Clone)]
pub struct Workspace {
    #[cfg(test)]
    pairs: Vec<(f64, u32, u32)>,
    taken_reference: Vec<bool>,
    taken_target: Vec<bool>,
    keys: Vec<u128>,
}

#[cfg(test)]
pub fn assign(
    reference: &[Point],
    target: &[Point],
    reference_groups: &Groups,
    target_groups: &Groups,
    ws: &mut Workspace,
) -> Result<(Permutation, f64)> {
    let mut perm = vec![Permutation::UNMATCHED; reference.len()];
    let h = run(
        reference,
        target,
        reference_groups,
        target_groups,
        ws,
        Some(&mut perm),
    )?;
    Ok((Permutation(perm), h))
}

impl Workspace {
    /// Target atoms used by the most recent assignment or distance call.
    pub fn matched_target(&self) -> &[bool] {
        &self.taken_target
    }
}

/// As `distance`, but returns None when the result is at least `threshold`, usually before the assignment is complete. After a None, `matched_target` is meaningless.
pub fn distance_below(
    reference: &[Point],
    target: &[Point],
    reference_groups: &Groups,
    target_groups: &Groups,
    ws: &mut Workspace,
    threshold: f64,
) -> Result<Option<f64>> {
    validate(reference, target, reference_groups, target_groups)?;
    let limit = threshold * threshold * (1.0 + 1e-12);
    let h = closest_first(
        reference,
        target,
        reference_groups,
        target_groups,
        ws,
        limit,
    );
    Ok(h.filter(|&h| h < threshold))
}

/// The Hausdorff distance of the closest-pair-first assignment, without its permutation.
pub fn distance(
    reference: &[Point],
    target: &[Point],
    reference_groups: &Groups,
    target_groups: &Groups,
    ws: &mut Workspace,
) -> Result<f64> {
    validate(reference, target, reference_groups, target_groups)?;
    Ok(closest_first(
        reference,
        target,
        reference_groups,
        target_groups,
        ws,
        f64::INFINITY,
    )
    .unwrap_or(f64::INFINITY))
}

/// Matches the closest pair of free atoms first, ties by reference and then target index, using only pairs of squared distance up to `limit`; None when an atom of the reference is left over. The pairs are ordered a chunk at a time, and those of matched atoms are dropped in between, so most are never sorted. A squared distance is not negative, so its bits order as its value and a key holds the pair as (distance, reference, target).
fn closest_first(
    reference: &[Point],
    target: &[Point],
    reference_groups: &Groups,
    target_groups: &Groups,
    ws: &mut Workspace,
    limit: f64,
) -> Option<f64> {
    let Workspace {
        taken_reference,
        taken_target,
        keys,
        ..
    } = ws;
    taken_reference.clear();
    taken_reference.resize(reference.len(), false);
    taken_target.clear();
    taken_target.resize(target.len(), false);
    let mut worst = 0.0_f64;
    // Without a limit a pair at a NaN distance is kept, ordered last; public calls reject such coordinates.
    let unlimited = limit == f64::INFINITY;
    for (rm, tm) in reference_groups.iter().zip(target_groups.iter()) {
        let most = rm.len() * tm.len();
        if keys.len() < most {
            keys.resize(most, 0);
        }
        let mut len = 0;
        for &i in rm {
            let r = reference[i as usize];
            let row = len;
            for &j in tm {
                let t = target[j as usize];
                let (x, y, z) = (r[0] - t[0], r[1] - t[1], r[2] - t[2]);
                let d2 = x * x + y * y + z * z;
                keys[len] = u128::from(d2.to_bits()) << 64 | u128::from(i) << 32 | u128::from(j);
                len += usize::from(unlimited | (d2 <= limit));
            }
            if len == row {
                return None;
            }
        }
        let mut pairs = &mut keys[..len];
        let mut left = rm.len();
        while left > 0 {
            if pairs.is_empty() {
                return None;
            }
            let chunk = CHUNK_PER_ATOM * left;
            let rest = if pairs.len() > 2 * chunk {
                pairs.select_nth_unstable(chunk - 1);
                let (head, rest) = pairs.split_at_mut(chunk);
                pairs = head;
                rest
            } else {
                &mut []
            };
            pairs.sort_unstable();
            for &key in pairs.iter() {
                let (i, j) = ((key >> 32) as u32 as usize, key as u32 as usize);
                if taken_reference[i] || taken_target[j] {
                    continue;
                }
                taken_reference[i] = true;
                taken_target[j] = true;
                worst = worst.max(f64::from_bits((key >> 64) as u64));
                left -= 1;
                if left == 0 {
                    break;
                }
            }
            let mut kept = 0;
            for k in 0..rest.len() {
                let key = rest[k];
                let (i, j) = ((key >> 32) as u32 as usize, key as u32 as usize);
                rest[kept] = key;
                kept += usize::from(!taken_reference[i] & !taken_target[j]);
            }
            pairs = &mut rest[..kept];
        }
    }
    Some(worst.sqrt())
}

fn validate(
    reference: &[Point],
    target: &[Point],
    reference_groups: &Groups,
    target_groups: &Groups,
) -> Result<()> {
    for (len, groups) in [
        (reference.len(), reference_groups),
        (target.len(), target_groups),
    ] {
        if len != groups.n_atoms() {
            return Err(Error::ShapeMismatch {
                expected: groups.n_atoms(),
                found: len,
            });
        }
    }
    if reference_groups.iter().count() > target_groups.iter().count() {
        return Err(Error::InvalidGroups(
            "the target has fewer groups than the reference".into(),
        ));
    }
    for (g, (rm, tm)) in reference_groups
        .iter()
        .zip(target_groups.iter())
        .enumerate()
    {
        if tm.len() < rm.len() {
            return Err(Error::InvalidGroups(format!(
                "target group {g} has {} atoms, fewer than the {} of the reference group",
                tm.len(),
                rm.len()
            )));
        }
    }
    Ok(())
}

/// The definition of the assignment: every pair in order. The tests hold `closest_first` to it.
#[cfg(test)]
fn run(
    reference: &[Point],
    target: &[Point],
    reference_groups: &Groups,
    target_groups: &Groups,
    ws: &mut Workspace,
    mut perm: Option<&mut [u32]>,
) -> Result<f64> {
    validate(reference, target, reference_groups, target_groups)?;
    ws.taken_reference.clear();
    ws.taken_reference.resize(reference.len(), false);
    ws.taken_target.clear();
    ws.taken_target.resize(target.len(), false);
    let mut worst = 0.0_f64;
    for (rm, tm) in reference_groups.iter().zip(target_groups.iter()) {
        ws.pairs.clear();
        for &i in rm {
            let r = reference[i as usize];
            for &j in tm {
                let t = target[j as usize];
                let d2 = (0..3).map(|c| (r[c] - t[c]).powi(2)).sum::<f64>();
                ws.pairs.push((d2, i, j));
            }
        }
        ws.pairs
            .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        let mut left = rm.len();
        for &(d2, i, j) in &ws.pairs {
            if left == 0 {
                break;
            }
            if ws.taken_reference[i as usize] || ws.taken_target[j as usize] {
                continue;
            }
            ws.taken_reference[i as usize] = true;
            ws.taken_target[j as usize] = true;
            if let Some(perm) = perm.as_deref_mut() {
                perm[i as usize] = j;
            }
            worst = worst.max(d2);
            left -= 1;
        }
    }
    Ok(worst.sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::seq::SliceRandom;
    use rand::{Rng, SeedableRng};

    fn d2(a: Point, b: Point) -> f64 {
        (0..3).map(|c| (a[c] - b[c]).powi(2)).sum()
    }

    fn brute(reference: &[Point], target: &[Point], rg: &Groups, tg: &Groups) -> (Vec<u32>, f64) {
        let mut perm = vec![u32::MAX; reference.len()];
        let mut taken = vec![false; target.len()];
        for (rm, tm) in rg.iter().zip(tg.iter()) {
            for _ in 0..rm.len() {
                let mut best: Option<(f64, u32, u32)> = None;
                for &i in rm {
                    if perm[i as usize] != u32::MAX {
                        continue;
                    }
                    for &j in tm {
                        if taken[j as usize] {
                            continue;
                        }
                        let c = (d2(reference[i as usize], target[j as usize]), i, j);
                        if best.is_none_or(|b| c.partial_cmp(&b).unwrap().is_lt()) {
                            best = Some(c);
                        }
                    }
                }
                let (_, i, j) = best.unwrap();
                perm[i as usize] = j;
                taken[j as usize] = true;
            }
        }
        let h = perm
            .iter()
            .enumerate()
            .map(|(i, &j)| d2(reference[i], target[j as usize]).sqrt())
            .fold(0.0, f64::max);
        (perm, h)
    }

    #[test]
    fn cshda_matches_greedy_definition() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(7);
        let mut ws = Workspace::default();
        for case in 0..500 {
            let n = rng.gen_range(1..=12);
            let extra = if case % 2 == 0 {
                0
            } else {
                rng.gen_range(1..=4)
            };
            let labels_r: Vec<u8> = (0..n).map(|_| rng.gen_range(0..3)).collect();
            let rg = Groups::from_labels(&labels_r);
            let mut labels_t = labels_r.clone();
            for _ in 0..extra {
                labels_t.push(labels_r[rng.gen_range(0..n)]);
            }
            let tg = Groups::from_labels(&labels_t);
            let grid = |rng: &mut rand_chacha::ChaCha8Rng| -> Point {
                [
                    rng.gen_range(0..3) as f64,
                    rng.gen_range(0..3) as f64,
                    rng.gen_range(0..2) as f64,
                ]
            };
            let reference: Vec<Point> = (0..n).map(|_| grid(&mut rng)).collect();
            let target: Vec<Point> = (0..labels_t.len()).map(|_| grid(&mut rng)).collect();
            let (perm, h) = assign(&reference, &target, &rg, &tg, &mut ws).unwrap();
            let (want, want_h) = brute(&reference, &target, &rg, &tg);
            assert_eq!(perm.0, want, "case {case}");
            assert_eq!(h, want_h, "case {case}");
        }
    }

    #[test]
    fn bounded_distance_matches_full_below_threshold() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(11);
        let mut ws = Workspace::default();
        let shuffled = |labels: &[u8], rng: &mut rand_chacha::ChaCha8Rng| -> Groups {
            let mut members: Vec<Vec<u32>> = Groups::from_labels(labels)
                .iter()
                .map(|m| m.to_vec())
                .collect();
            for m in &mut members {
                m.shuffle(rng);
            }
            Groups::new(members, labels.len()).unwrap()
        };
        for case in 0..1000 {
            let n = rng.gen_range(1..=12);
            let extra = if case % 2 == 0 {
                0
            } else {
                rng.gen_range(1..=4)
            };
            let labels_r: Vec<u8> = (0..n).map(|_| rng.gen_range(0..3)).collect();
            let mut labels_t = labels_r.clone();
            for _ in 0..extra {
                labels_t.push(labels_r[rng.gen_range(0..n)]);
            }
            let rg = shuffled(&labels_r, &mut rng);
            let tg = shuffled(&labels_t, &mut rng);
            let grid = |rng: &mut rand_chacha::ChaCha8Rng| -> Point {
                [
                    rng.gen_range(0..4) as f64,
                    rng.gen_range(0..3) as f64,
                    rng.gen_range(0..2) as f64,
                ]
            };
            let reference: Vec<Point> = (0..n).map(|_| grid(&mut rng)).collect();
            let target: Vec<Point> = (0..labels_t.len()).map(|_| grid(&mut rng)).collect();
            let full = distance(&reference, &target, &rg, &tg, &mut ws).unwrap();
            let matched = ws.matched_target().to_vec();
            let thresholds = [
                full,
                full * (1.0 + 1e-13),
                full * (1.0 - 1e-13),
                full + 0.5,
                full * 0.5,
                rng.gen_range(0.0..4.0),
                f64::INFINITY,
            ];
            for t in thresholds {
                let got = distance_below(&reference, &target, &rg, &tg, &mut ws, t).unwrap();
                let want = (full < t).then_some(full);
                assert_eq!(got, want, "case {case} threshold {t}");
                if got.is_some() {
                    assert_eq!(ws.matched_target(), matched, "case {case} threshold {t}");
                }
            }
        }
    }

    #[test]
    fn bounded_distance_agrees_with_distance_on_nan() {
        let g = Groups::single(2);
        let reference = [[0.0; 3], [1.0, 0.0, 0.0]];
        let target = [[0.0; 3], [5.0, 0.0, 0.0], [f64::NAN, 0.0, 0.0]];
        let tg = Groups::single(3);
        let mut ws = Workspace::default();
        let full = distance(&reference, &target, &g, &tg, &mut ws).unwrap();
        assert_eq!(full, 4.0);
        let got = distance_below(&reference, &target, &g, &tg, &mut ws, 2.0).unwrap();
        assert_eq!(got, None);
    }

    #[test]
    fn nan_coordinates_do_not_panic() {
        let g = Groups::single(2);
        let reference = [[0.0; 3], [1.0, 0.0, 0.0]];
        let target = [[f64::NAN, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let mut ws = Workspace::default();
        let h = distance(&reference, &target, &g, &g, &mut ws).unwrap();
        let (_, a) = assign(&reference, &target, &g, &g, &mut ws).unwrap();
        assert_eq!(h.is_nan(), a.is_nan());
        assert_eq!(h, a);
    }

    #[test]
    fn distance_equals_assign_distance() {
        let reference: Vec<Point> = (0..6)
            .map(|i| [i as f64, (i * i % 5) as f64, 0.0])
            .collect();
        let target: Vec<Point> = (0..6)
            .map(|i| [(5 - i) as f64 + 0.3, 1.0, (i % 2) as f64])
            .collect();
        let g = Groups::single(6);
        let mut ws = Workspace::default();
        let (_, h) = assign(&reference, &target, &g, &g, &mut ws).unwrap();
        assert_eq!(distance(&reference, &target, &g, &g, &mut ws).unwrap(), h);
    }

    #[test]
    fn cshda_exact_copy_has_zero_distance() {
        let pts: Vec<Point> = (0..9)
            .map(|i| [i as f64, (i * i % 7) as f64, 0.5 * i as f64])
            .collect();
        let g = Groups::single(9);
        let (perm, h) = assign(&pts, &pts, &g, &g, &mut Workspace::default()).unwrap();
        assert_eq!(perm.0, (0..9).collect::<Vec<u32>>());
        assert_eq!(h, 0.0);
    }

    #[test]
    fn cshda_allows_larger_target() {
        let reference: Vec<Point> = (0..5).map(|i| [i as f64, 0.0, 0.0]).collect();
        let target: Vec<Point> = (0..8).map(|i| [i as f64 + 0.1, 0.0, 0.0]).collect();
        let (perm, h) = assign(
            &reference,
            &target,
            &Groups::single(5),
            &Groups::single(8),
            &mut Workspace::default(),
        )
        .unwrap();
        let mut seen = perm.0.clone();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), 5);
        assert!(perm.0.iter().all(|&j| j < 8));
        assert!(h <= 1.1 + 1e-12);
    }

    #[test]
    fn cshda_accepts_extra_target_groups() {
        let reference = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [5.0, 0.0, 0.0]];
        let target = [
            [5.1, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [1.1, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [7.0, 0.0, 0.0],
        ];
        let rg = Groups::from_labels(&[0, 0, 1]);
        let tg = Groups::new(vec![vec![1, 2], vec![0], vec![3, 4]], 5).unwrap();
        let (perm, h) = assign(&reference, &target, &rg, &tg, &mut Workspace::default()).unwrap();
        assert_eq!(perm.0, vec![1, 2, 0]);
        assert!((h - 0.1).abs() < 1e-12);
        let short = Groups::from_labels(&[0, 0, 0, 0, 0]);
        assert!(matches!(
            assign(&reference, &target, &rg, &short, &mut Workspace::default()),
            Err(Error::InvalidGroups(_))
        ));
    }

    #[test]
    fn cshda_rejects_small_target_group() {
        let reference = vec![[0.0; 3]; 4];
        let target = vec![[0.0; 3]; 4];
        let rg = Groups::from_labels(&[0, 0, 0, 1]);
        let tg = Groups::from_labels(&[0, 0, 1, 1]);
        let r = assign(&reference, &target, &rg, &tg, &mut Workspace::default());
        assert!(matches!(r, Err(Error::InvalidGroups(_))));
    }

    #[test]
    fn cshda_ties_are_deterministic() {
        let cube: Vec<Point> = (0..8)
            .map(|i| {
                [
                    (i & 1) as f64 * 2.0 - 1.0,
                    (i >> 1 & 1) as f64 * 2.0 - 1.0,
                    (i >> 2 & 1) as f64 * 2.0 - 1.0,
                ]
            })
            .collect();
        let g = Groups::single(8);
        let mut ws = Workspace::default();
        let (a, _) = assign(&[[0.0; 3]], &cube, &Groups::single(1), &g, &mut ws).unwrap();
        assert_eq!(a.0, vec![0]);
        let origin = vec![[0.0; 3]; 3];
        let (b, _) = assign(&origin, &cube, &Groups::single(3), &g, &mut ws).unwrap();
        assert_eq!(b.0, vec![0, 1, 2]);
        let (c, _) = assign(&cube, &cube, &g, &g, &mut ws).unwrap();
        assert_eq!(c.0, (0..8).collect::<Vec<u32>>());
    }
}
