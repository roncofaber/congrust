use congrust::aligner::GroupAligner;
use congrust::batch::{all_pairs, many_to_many, one_to_many, Output, StructureSet};
use congrust::blocks::groups::Groups;
use congrust::methods::{
    BestOfKernel, BranchBoundKernel, FrameKernel, IterativeKernel, SphericalKernel,
};
use congrust::{Alignment, Error, Permutation, Point};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

const N_ATOMS: usize = 12;

fn clusters(count: usize, seed: u64) -> Vec<Point> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    (0..count * N_ATOMS)
        .map(|_| {
            [
                rng.gen_range(-3.0..3.0),
                rng.gen_range(-3.0..3.0),
                rng.gen_range(-3.0..3.0),
            ]
        })
        .collect()
}

fn method() -> IterativeKernel {
    IterativeKernel::new(Groups::single(N_ATOMS))
}

#[test]
fn many_to_many_equals_single_calls() {
    let m = method();
    let refs = clusters(4, 1);
    let tgts = clusters(7, 2);
    let rs = StructureSet::new(&refs, N_ATOMS).unwrap();
    let ts = StructureSet::new(&tgts, N_ATOMS).unwrap();
    let res = many_to_many(&m, &rs, &ts, Output::Full, None).unwrap();
    assert_eq!(res.shape, (4, 7));
    for i in 0..4 {
        for j in 0..7 {
            let k = i * 7 + j;
            let a = m.align(rs.get(i), ts.get(j)).unwrap();
            assert_eq!(res.distance[k], a.distance());
            assert_eq!(res.rotation[k], *a.rotation());
            assert_eq!(res.translation[k], a.translation());
            assert_eq!(res.rmsd[k], a.rmsd());
            assert_eq!(res.max_deviation[k], a.max_deviation());
            assert_eq!(res.inverted[k], a.inverted());
            assert_eq!(
                &res.permutation[k * N_ATOMS..(k + 1) * N_ATOMS],
                &a.permutation().0[..]
            );
        }
    }
}

#[test]
fn one_to_many_has_single_row() {
    let m = method();
    let refs = clusters(1, 3);
    let tgts = clusters(5, 4);
    let ts = StructureSet::new(&tgts, N_ATOMS).unwrap();
    let res = one_to_many(&m, &refs, &ts, Output::Full, None).unwrap();
    assert_eq!(res.shape, (1, 5));
    let a = m.align(&refs, ts.get(3)).unwrap();
    assert_eq!(res.distance[3], a.distance());
}

#[test]
fn results_do_not_depend_on_thread_count() {
    let m = method();
    let refs = clusters(50, 5);
    let tgts = clusters(50, 6);
    let rs = StructureSet::new(&refs, N_ATOMS).unwrap();
    let ts = StructureSet::new(&tgts, N_ATOMS).unwrap();
    let one = many_to_many(&m, &rs, &ts, Output::Full, Some(1)).unwrap();
    let four = many_to_many(&m, &rs, &ts, Output::Full, Some(4)).unwrap();
    assert_eq!(one, four);
}

#[test]
fn results_do_not_depend_on_thread_count_for_tied_optima() {
    let octahedron: [Point; 6] = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    let mut rng = ChaCha8Rng::seed_from_u64(13);
    let mut coords = Vec::new();
    for _ in 0..8 {
        let mut shuffled = octahedron;
        shuffled.shuffle(&mut rng);
        for p in shuffled {
            coords.push([p[1], -p[0], p[2]]);
        }
    }
    let m = IterativeKernel::new(Groups::single(6));
    let set = StructureSet::new(&coords, 6).unwrap();
    let one = many_to_many(&m, &set, &set, Output::Full, Some(1)).unwrap();
    let four = many_to_many(&m, &set, &set, Output::Full, Some(4)).unwrap();
    assert_eq!(one, four);
    assert!(one.distance.iter().all(|&d| d < 1e-9));
    let pairs_one = all_pairs(&m, &set, Output::Full, Some(1)).unwrap();
    let pairs_four = all_pairs(&m, &set, Output::Full, Some(4)).unwrap();
    assert_eq!(pairs_one, pairs_four);
}

#[test]
fn symmetric_clusters_are_deterministic() {
    let octahedron: Vec<Point> = vec![
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    let mut cube_centre: Vec<Point> = (0..8)
        .map(|k| std::array::from_fn(|a| if k >> a & 1 == 1 { 1.0 } else { -1.0 }))
        .collect();
    cube_centre.push([0.0; 3]);
    let mut rng = ChaCha8Rng::seed_from_u64(17);
    for shape in [octahedron, cube_centre] {
        let n = shape.len();
        let mut coords = Vec::new();
        for _ in 0..4 {
            let mut shuffled = shape.clone();
            shuffled.shuffle(&mut rng);
            coords.extend(shuffled.iter().map(|p| [p[1], -p[0], p[2] + 2.0]));
        }
        let m = BranchBoundKernel::new(Groups::single(n));
        let set = StructureSet::new(&coords, n).unwrap();
        let one = many_to_many(&m, &set, &set, Output::Full, Some(1)).unwrap();
        let four = many_to_many(&m, &set, &set, Output::Full, Some(4)).unwrap();
        assert_eq!(one, four);
        assert!(one.distance.iter().all(|&d| d < 1e-9));
        assert!(one.certified.iter().all(|&c| c));
        let pairs_one = all_pairs(&m, &set, Output::Full, Some(1)).unwrap();
        let pairs_four = all_pairs(&m, &set, Output::Full, Some(4)).unwrap();
        assert_eq!(pairs_one, pairs_four);
    }
}

#[test]
fn batch_reports_bounds() {
    let coords = clusters(4, 21);
    let set = StructureSet::new(&coords, N_ATOMS).unwrap();
    let bound = BranchBoundKernel::new(Groups::single(N_ATOMS))
        .with_max_cubes(30)
        .unwrap();
    let full = all_pairs(&bound, &set, Output::Full, Some(2)).unwrap();
    let only = all_pairs(&bound, &set, Output::DistancesOnly, Some(2)).unwrap();
    assert_eq!(full.lower_bound, only.lower_bound);
    assert_eq!(full.certified, only.certified);
    for i in 0..4 {
        for j in 0..4 {
            let k = i * 4 + j;
            assert_eq!(full.lower_bound[k], full.lower_bound[j * 4 + i]);
            assert_eq!(full.certified[k], full.certified[j * 4 + i]);
            assert!(full.lower_bound[k] <= full.distance[k]);
            if i == j {
                assert!(full.certified[k]);
            } else {
                let single = bound.align(set.get(i), set.get(j)).unwrap();
                let single = if i < j {
                    single
                } else {
                    bound.align(set.get(j), set.get(i)).unwrap()
                };
                assert_eq!(full.lower_bound[k], single.lower_bound().unwrap());
                assert_eq!(full.certified[k], single.certified());
                assert!(!single.certified());
            }
        }
    }
    let plain = all_pairs(&method(), &set, Output::DistancesOnly, Some(2)).unwrap();
    for (k, b) in plain.lower_bound.iter().enumerate() {
        assert!(if k / 4 == k % 4 {
            *b == 0.0
        } else {
            b.is_nan()
        });
    }
    assert_eq!(plain.certified.iter().filter(|&&c| c).count(), 4);
}

struct FailsOnSomeTargets {
    groups: Groups,
}

impl GroupAligner for FailsOnSomeTargets {
    type Prepared = usize;
    type Workspace = ();

    fn groups(&self) -> &Groups {
        &self.groups
    }

    fn prepare(&self, structure: &[Point]) -> congrust::Result<usize> {
        Ok(structure[0][0] as usize)
    }

    fn workspace(&self) {}

    fn align_prepared(
        &self,
        reference: &usize,
        target: &usize,
        _: &mut (),
    ) -> congrust::Result<Alignment> {
        if target % 13 == 7 {
            return Err(Error::ShapeMismatch {
                expected: *reference,
                found: *target,
            });
        }
        Ok(Alignment::new(
            0.0,
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [0.0; 3],
            false,
            Permutation::identity(1),
        ))
    }
}

#[test]
fn first_error_by_cell_index_is_reported_for_any_thread_count() {
    let m = FailsOnSomeTargets {
        groups: Groups::single(1),
    };
    let coords: Vec<Point> = (0..40).map(|j| [j as f64, 0.0, 0.0]).collect();
    let set = StructureSet::new(&coords, 1).unwrap();
    let reference = [[0.0; 3]];
    for threads in [Some(1), Some(4)] {
        assert_eq!(
            one_to_many(&m, &reference, &set, Output::Full, threads),
            Err(Error::ShapeMismatch {
                expected: 0,
                found: 7
            })
        );
    }
}

#[test]
fn all_pairs_is_consistent() {
    let m = method();
    let coords = clusters(10, 7);
    let set = StructureSet::new(&coords, N_ATOMS).unwrap();
    let res = all_pairs(&m, &set, Output::Full, None).unwrap();
    assert_eq!(res.shape, (10, 10));
    for i in 0..10 {
        assert_eq!(res.distance[i * 10 + i], 0.0);
        for j in 0..10 {
            let (dij, dji) = (res.distance[i * 10 + j], res.distance[j * 10 + i]);
            assert!((dij - dji).abs() < 1e-12);
            let k = j * 10 + i;
            let alignment = Alignment::new(
                res.distance[k],
                res.rotation[k],
                res.translation[k],
                res.inverted[k],
                Permutation(res.permutation[k * N_ATOMS..(k + 1) * N_ATOMS].to_vec()),
            );
            let aligned = alignment.apply(set.get(i)).unwrap();
            let d: f64 = aligned
                .iter()
                .zip(set.get(j))
                .map(|(a, b)| (0..3).map(|c| (a[c] - b[c]).powi(2)).sum::<f64>())
                .sum::<f64>()
                .sqrt();
            assert!(
                (d - res.distance[k]).abs() < 1e-9,
                "pair ({j},{i}): {d} vs {}",
                res.distance[k]
            );
        }
    }
}

#[test]
fn distances_only_returns_only_distances() {
    let m = method();
    let refs = clusters(3, 8);
    let tgts = clusters(4, 9);
    let rs = StructureSet::new(&refs, N_ATOMS).unwrap();
    let ts = StructureSet::new(&tgts, N_ATOMS).unwrap();
    let full = many_to_many(&m, &rs, &ts, Output::Full, None).unwrap();
    let lean = many_to_many(&m, &rs, &ts, Output::DistancesOnly, None).unwrap();
    assert_eq!(lean.distance, full.distance);
    assert!(lean.rotation.is_empty());
    assert!(lean.translation.is_empty());
    assert!(lean.inverted.is_empty());
    assert!(lean.permutation.is_empty());
}

#[test]
fn empty_targets_give_empty_result() {
    let m = method();
    let refs = clusters(1, 10);
    let ts = StructureSet::new(&[], N_ATOMS).unwrap();
    let res = one_to_many(&m, &refs, &ts, Output::Full, None).unwrap();
    assert_eq!(res.shape, (1, 0));
    assert!(res.distance.is_empty());
}

#[test]
fn atom_count_mismatch_is_an_error() {
    let m = method();
    let coords = clusters(3, 11);
    let set = StructureSet::new(&coords, N_ATOMS / 2).unwrap();
    assert!(matches!(
        all_pairs(&m, &set, Output::Full, None),
        Err(Error::ShapeMismatch { .. })
    ));
}

#[test]
fn structure_set_rejects_bad_shapes() {
    let coords = clusters(1, 12);
    assert!(StructureSet::new(&coords, 0).is_err());
    assert!(matches!(
        StructureSet::new(&coords, 5),
        Err(Error::InvalidParameter(_))
    ));
}

#[test]
fn zero_threads_is_an_error() {
    let m = method();
    let coords = clusters(3, 5);
    let set = StructureSet::new(&coords, N_ATOMS).unwrap();
    let result = one_to_many(&m, set.get(0), &set, Output::Full, Some(0));
    assert!(matches!(result, Err(Error::InvalidParameter(_))));
}

#[test]
fn spherical_batch_is_thread_independent() {
    let cube_and_centre: Vec<Point> = (0..9)
        .map(|i| {
            if i == 8 {
                [0.0; 3]
            } else {
                [
                    if i & 1 == 0 { 1.0 } else { -1.0 },
                    if i & 2 == 0 { 1.0 } else { -1.0 },
                    if i & 4 == 0 { 1.0 } else { -1.0 },
                ]
            }
        })
        .collect();
    let random = |count: usize, seed: u64| -> Vec<Point> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        (0..count * 9)
            .map(|_| {
                [
                    rng.gen_range(-2.0..2.0),
                    rng.gen_range(-2.0..2.0),
                    rng.gen_range(-2.0..2.0),
                ]
            })
            .collect()
    };
    let mut refs = random(5, 20);
    refs.extend(&cube_and_centre);
    let mut tgts = random(4, 21);
    tgts.extend(&cube_and_centre);
    let groups = Groups::new(vec![(0..4).collect(), (4..9).collect()], 9).unwrap();
    let m = SphericalKernel::new(groups, 1.0, 6).unwrap();
    let rs = StructureSet::new(&refs, 9).unwrap();
    let ts = StructureSet::new(&tgts, 9).unwrap();
    let one = many_to_many(&m, &rs, &ts, Output::Full, Some(1)).unwrap();
    let four = many_to_many(&m, &rs, &ts, Output::Full, Some(4)).unwrap();
    assert_eq!(one.shape, (6, 5));
    assert_eq!(one, four);
}

#[test]
fn frame_batch_is_thread_independent() {
    let cube_and_centre: Vec<Point> = (0..9)
        .map(|i| {
            if i == 8 {
                [0.0; 3]
            } else {
                [
                    if i & 1 == 0 { 1.0 } else { -1.0 },
                    if i & 2 == 0 { 1.0 } else { -1.0 },
                    if i & 4 == 0 { 1.0 } else { -1.0 },
                ]
            }
        })
        .collect();
    let random = |count: usize, seed: u64| -> Vec<Point> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        (0..count * 9)
            .map(|_| {
                [
                    rng.gen_range(-2.0..2.0),
                    rng.gen_range(-2.0..2.0),
                    rng.gen_range(-2.0..2.0),
                ]
            })
            .collect()
    };
    let mut refs = random(5, 30);
    refs.extend(&cube_and_centre);
    let mut tgts = random(4, 31);
    tgts.extend(&cube_and_centre);
    let groups = Groups::new(vec![(0..4).collect(), (4..9).collect()], 9).unwrap();
    let m = FrameKernel::new(groups);
    let rs = StructureSet::new(&refs, 9).unwrap();
    let ts = StructureSet::new(&tgts, 9).unwrap();
    let one = many_to_many(&m, &rs, &ts, Output::Full, Some(1)).unwrap();
    let four = many_to_many(&m, &rs, &ts, Output::Full, Some(4)).unwrap();
    assert_eq!(one.shape, (6, 5));
    assert_eq!(one, four);
}

fn best_of_members(n: usize) -> Vec<congrust::methods::AnyKernel> {
    let groups = Groups::new(vec![(0..4).collect(), (4..n as u32).collect()], n).unwrap();
    vec![
        IterativeKernel::new(groups.clone()).into(),
        SphericalKernel::new(groups.clone(), 1.0, 6).unwrap().into(),
        FrameKernel::new(groups).into(),
    ]
}

fn random_cloud(n: usize, seed: u64) -> Vec<Point> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    (0..n)
        .map(|_| {
            [
                rng.gen_range(-2.0..2.0),
                rng.gen_range(-2.0..2.0),
                rng.gen_range(-2.0..2.0),
            ]
        })
        .collect()
}

#[test]
fn best_of_never_worse_than_members() {
    let members = best_of_members(9);
    let best = BestOfKernel::new(members.clone()).unwrap();
    for seed in 0..30u64 {
        let a = random_cloud(9, 100 + seed);
        let b = random_cloud(9, 200 + seed);
        let got = best.align(&a, &b).unwrap();
        let mut lowest = f64::INFINITY;
        for m in &members {
            lowest = lowest.min(m.align(&a, &b).unwrap().distance());
        }
        assert_eq!(got.distance(), lowest);
    }
}

#[test]
fn best_of_ties_keep_first() {
    let members = best_of_members(9);
    let a = random_cloud(9, 7);
    let b = random_cloud(9, 8);
    let first = members[0].align(&a, &b).unwrap();
    let best = BestOfKernel::new(vec![members[0].clone(), members[0].clone()]).unwrap();
    assert_eq!(best.align(&a, &b).unwrap(), first);
    let swapped = BestOfKernel::new(vec![members[2].clone(), members[2].clone()]).unwrap();
    assert_eq!(
        swapped.align(&a, &b).unwrap(),
        members[2].align(&a, &b).unwrap()
    );
}

#[test]
fn best_of_rejects_empty_and_mismatched() {
    assert!(BestOfKernel::new(vec![]).is_err());
    let nine = best_of_members(9);
    let ten = best_of_members(10);
    assert!(BestOfKernel::new(vec![nine[0].clone(), ten[1].clone()]).is_err());
}

#[test]
fn best_of_rejects_members_with_different_groups() {
    let groups = Groups::new(vec![(0..4).collect(), (4..9).collect()], 9).unwrap();
    let reordered = Groups::new(vec![(4..9).rev().collect(), (0..4).collect()], 9).unwrap();
    let other = Groups::new(vec![(0..5).collect(), (5..9).collect()], 9).unwrap();
    let spherical = SphericalKernel::new(groups.clone(), 1.0, 6).unwrap();
    assert!(BestOfKernel::new(vec![
        spherical.clone().into(),
        FrameKernel::new(reordered).into()
    ])
    .is_ok());
    for member in [
        FrameKernel::new(Groups::single(9)).into(),
        FrameKernel::new(other.clone()).into(),
        IterativeKernel::new(other).into(),
    ] {
        assert!(matches!(
            BestOfKernel::new(vec![spherical.clone().into(), member]),
            Err(Error::InvalidGroups(_))
        ));
    }
}

#[test]
fn all_pairs_takes_the_better_direction_of_asymmetric_methods() {
    let coords: Vec<Point> = (0..7).flat_map(|s| random_cloud(9, 300 + s)).collect();
    let set = StructureSet::new(&coords, 9).unwrap();
    let methods: Vec<congrust::methods::AnyKernel> = vec![
        FrameKernel::new(Groups::single(9)).into(),
        SphericalKernel::new(Groups::single(9), 1.0, 6)
            .unwrap()
            .into(),
    ];
    let best = BestOfKernel::new(methods.clone()).unwrap();
    assert!(!FrameKernel::new(Groups::single(9)).symmetric());
    assert!(!best.symmetric());
    let full = all_pairs(&best, &set, Output::Full, Some(2)).unwrap();
    let grid = many_to_many(&best, &set, &set, Output::Full, Some(2)).unwrap();
    let only = all_pairs(&best, &set, Output::DistancesOnly, Some(1)).unwrap();
    assert_eq!(full.distance, only.distance);
    let n = 7;
    for i in 0..n {
        for j in 0..n {
            let d = full.distance[i * n + j];
            assert_eq!(d, full.distance[j * n + i]);
            if i != j {
                let lowest = grid.distance[i * n + j].min(grid.distance[j * n + i]);
                assert!(d <= lowest + 1e-12, "{d} {lowest}");
                let cell = Alignment::new(
                    d,
                    full.rotation[i * n + j],
                    full.translation[i * n + j],
                    full.inverted[i * n + j],
                    Permutation(full.permutation[(i * n + j) * 9..(i * n + j + 1) * 9].to_vec()),
                );
                let applied = cell.apply(set.get(j)).unwrap();
                let sq: f64 = applied
                    .iter()
                    .zip(set.get(i))
                    .flat_map(|(a, b)| (0..3).map(move |k| (a[k] - b[k]).powi(2)))
                    .sum();
                assert!((sq.sqrt() - d).abs() < 1e-9, "{} {d}", sq.sqrt());
            }
        }
    }
}

#[test]
fn best_of_rejects_mismatched_prepared_and_workspace() {
    let members = best_of_members(9);
    let a = BestOfKernel::new(members.clone()).unwrap();
    let b = BestOfKernel::new(vec![
        members[2].clone(),
        members[1].clone(),
        members[0].clone(),
    ])
    .unwrap();
    let x = random_cloud(9, 1);
    let pa = a.prepare(&x).unwrap();
    let mut wsb = b.workspace();
    assert!(a.align_prepared(&pa, &pa, &mut wsb).is_err());
    let pb = b.prepare(&x).unwrap();
    let mut wsa = a.workspace();
    assert!(a.align_prepared(&pb, &pb, &mut wsa).is_err());
}

#[test]
fn prepare_error_is_the_lowest_index_at_any_thread_count() {
    let m = method();
    let mut coords = clusters(300, 77);
    coords[40 * N_ATOMS][0] = 1e160;
    coords[41 * N_ATOMS][1] = f64::NAN;
    let set = StructureSet::new(&coords, N_ATOMS).unwrap();
    let reference = clusters(1, 78);
    for threads in [Some(1), Some(2), Some(8), Some(31), None] {
        for _ in 0..20 {
            assert_eq!(
                one_to_many(&m, &reference, &set, Output::Full, threads).unwrap_err(),
                Error::OutOfRange
            );
        }
    }
}

#[test]
fn best_of_batch_is_thread_independent() {
    let refs: Vec<Point> = (0..5).flat_map(|s| random_cloud(9, 40 + s)).collect();
    let tgts: Vec<Point> = (0..4).flat_map(|s| random_cloud(9, 50 + s)).collect();
    let m = BestOfKernel::new(best_of_members(9)).unwrap();
    let rs = StructureSet::new(&refs, 9).unwrap();
    let ts = StructureSet::new(&tgts, 9).unwrap();
    let one = many_to_many(&m, &rs, &ts, Output::Full, Some(1)).unwrap();
    let four = many_to_many(&m, &rs, &ts, Output::Full, Some(4)).unwrap();
    assert_eq!(one.shape, (5, 4));
    assert_eq!(one, four);
}
