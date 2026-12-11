use crate::aligner::GroupAligner;
use crate::batch::{all_pairs, many_to_many, one_to_many, Output, StructureSet};
use crate::blocks::cell::Cell;
use crate::blocks::groups::Groups;
use crate::methods::{
    BestOfKernel, BranchBoundKernel, FrameKernel, IterativeKernel, SphericalKernel,
};
use crate::{
    Aligner, Alignment, BatchOptions, BranchBoundAlign, Error, FrameAlign, IterativeAlign,
    PeriodicAlign, Permutation, Point, Structure,
};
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
fn into_parts_moves_the_buffers_the_accessors_show() {
    let m = method();
    let refs = clusters(2, 1);
    let tgts = clusters(3, 2);
    let rs = StructureSet::new(&refs, N_ATOMS).unwrap();
    let ts = StructureSet::new(&tgts, N_ATOMS).unwrap();
    let res = many_to_many(&m, &rs, &ts, Output::Full, None).unwrap();
    let (distance, rotation, permutation, methods): (Vec<f64>, Vec<_>, Vec<u32>, Vec<&str>) = (
        res.distance().to_vec(),
        res.rotation().to_vec(),
        res.permutation().to_vec(),
        res.methods().collect(),
    );
    let ptr = res.distance().as_ptr();
    let parts = res.into_parts();
    assert_eq!(parts.shape, (2, 3));
    assert_eq!(parts.n_atoms, N_ATOMS);
    assert_eq!(parts.distance, distance);
    assert_eq!(parts.distance.as_ptr(), ptr);
    assert_eq!(parts.rotation, rotation);
    assert_eq!(parts.permutation, permutation);
    assert_eq!(parts.methods, methods);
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

    fn producer(&self) -> crate::alignment::Method {
        crate::alignment::Method::IterativeAlign
    }

    fn prepare(&self, structure: &[Point]) -> crate::Result<usize> {
        Ok(structure[0][0] as usize)
    }

    fn workspace(&self) {}

    fn align_prepared(
        &self,
        reference: &usize,
        target: &usize,
        _: &mut (),
    ) -> crate::Result<Alignment> {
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

fn best_of_members(n: usize) -> Vec<crate::methods::AnyKernel> {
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
    let methods: Vec<crate::methods::AnyKernel> = vec![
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

const LABELS: [&str; N_ATOMS] = ["A", "A", "A", "A", "A", "B", "B", "B", "B", "C", "C", "C"];

type Labelled = (Vec<Point>, Vec<&'static str>);

fn labelled_structures(count: usize, seed: u64) -> Vec<Labelled> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    (0..count)
        .map(|_| {
            let mut order: Vec<usize> = (0..N_ATOMS).collect();
            order.shuffle(&mut rng);
            let points = clusters(1, rng.gen());
            (
                order.iter().map(|&k| points[k]).collect(),
                order.iter().map(|&k| LABELS[k]).collect(),
            )
        })
        .collect()
}

fn view(set: &[Labelled]) -> Vec<Structure<'_>> {
    set.iter()
        .map(|(p, l)| Structure::new(p).with_labels(l).unwrap())
        .collect()
}

fn with_threads(threads: usize) -> BatchOptions {
    BatchOptions {
        threads: Some(threads),
        ..Default::default()
    }
}

#[test]
fn align_many_matches_loop() {
    let set = labelled_structures(9, 40);
    let structures = view(&set);
    let aligner = IterativeAlign::new();
    for threads in [1, 24] {
        let found = aligner
            .align_many(&structures[0], &structures[1..], &with_threads(threads))
            .unwrap();
        assert_eq!(found.shape(), (1, 8));
        for (j, target) in structures[1..].iter().enumerate() {
            assert_eq!(
                found.get(j).unwrap(),
                aligner.align(&structures[0], target).unwrap()
            );
        }
    }
}

fn distance_after(alignment: &Alignment, target: &[Point], reference: &[Point]) -> f64 {
    alignment
        .apply(target)
        .unwrap()
        .iter()
        .zip(reference)
        .flat_map(|(a, b)| (0..3).map(move |k| (a[k] - b[k]).powi(2)))
        .sum::<f64>()
        .sqrt()
}

#[test]
fn pairwise_matches_loop() {
    let set = labelled_structures(7, 41);
    let structures = view(&set);
    let aligners: [&dyn Aligner; 2] = [&IterativeAlign::new(), &FrameAlign::new()];
    for (which, aligner) in aligners.into_iter().enumerate() {
        let one = aligner
            .pairwise(&structures, None, &with_threads(1))
            .unwrap();
        let many = aligner
            .pairwise(&structures, None, &with_threads(24))
            .unwrap();
        assert_eq!(one, many);
        for i in 0..7 {
            for j in 0..7 {
                let cell = one.get(i * 7 + j).unwrap();
                if i == j {
                    assert_eq!(cell.distance(), 0.0);
                    assert_eq!(
                        cell.permutation().0,
                        (0..N_ATOMS as u32).collect::<Vec<_>>()
                    );
                    continue;
                }
                let d = distance_after(&cell, &set[j].0, &set[i].0);
                assert!((d - cell.distance()).abs() < 1e-9, "({i},{j}) {d}");
                if which == 0 {
                    let looped = aligner.align(&structures[i], &structures[j]).unwrap();
                    assert!((looped.distance() - cell.distance()).abs() < 1e-9);
                    if i < j {
                        assert_eq!(looped.permutation(), cell.permutation(), "({i},{j})");
                        let (a, b) = (looped.rotation(), cell.rotation());
                        assert!(a
                            .iter()
                            .flatten()
                            .zip(b.iter().flatten())
                            .all(|(x, y)| (x - y).abs() < 1e-9));
                    }
                }
            }
        }
    }
}

#[test]
fn pairwise_within_set_shape() {
    let set = labelled_structures(5, 42);
    let others = labelled_structures(3, 43);
    let (a, b) = (view(&set), view(&others));
    let aligner = IterativeAlign::new();
    let square = aligner
        .pairwise(&a, None, &BatchOptions::default())
        .unwrap();
    assert_eq!(square.shape(), (5, 5));
    assert_eq!(square.len(), 25);
    assert!((0..5).all(|i| square.distance()[i * 6] == 0.0));
    let grid = aligner
        .pairwise(&a, Some(&b), &BatchOptions::default())
        .unwrap();
    assert_eq!(grid.shape(), (5, 3));
    let cell = grid.get(2 * 3 + 1).unwrap();
    assert_eq!(cell.permutation().0.len(), N_ATOMS);
    assert!(aligner
        .pairwise(&[], None, &BatchOptions::default())
        .unwrap()
        .is_empty());
}

#[test]
fn batch_errors_name_the_structure() {
    let mut set = labelled_structures(4, 44);
    set[3].1[0] = "Z";
    let structures = view(&set);
    let aligner = IterativeAlign::new();
    let opts = BatchOptions::default();
    for (err, expected) in [
        (
            aligner
                .align_many(&structures[0], &structures[1..], &opts)
                .unwrap_err(),
            2,
        ),
        (aligner.pairwise(&structures, None, &opts).unwrap_err(), 3),
    ] {
        assert!(
            matches!(&err, Error::Structure { index, .. } if *index == expected),
            "{err}"
        );
        assert!(err.to_string().contains("different label counts"), "{err}");
    }

    let mut others = labelled_structures(3, 46);
    others[1].1[0] = "Z";
    let others = view(&others);
    let err = aligner
        .pairwise(&structures[..3], Some(&others), &opts)
        .unwrap_err();
    assert!(matches!(&err, Error::Other { index: 1, .. }), "{err}");
    assert!(err.to_string().contains("different label counts"), "{err}");

    let plain = labelled_structures(3, 45);
    let cell = Cell::new([[9.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]]).unwrap();
    let mut mixed = view(&plain);
    mixed[2] = mixed[2].clone().with_cell(cell);
    let err = aligner
        .align_many(&mixed[0], &mixed[1..], &opts)
        .unwrap_err();
    assert!(matches!(&err, Error::Structure { index: 1, .. }), "{err}");
    assert!(err.to_string().contains("only one"), "{err}");
    assert!(aligner.pairwise(&mixed, None, &opts).is_err());
}

#[test]
fn empty_pairwise_runs_the_capability_checks() {
    let points = clusters(1, 9);
    let weights = vec![1.0; N_ATOMS];
    let weighted = [Structure::new(&points).with_weights(&weights).unwrap()];
    let cell = Cell::new([[9.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]]).unwrap();
    let celled = [Structure::new(&points).with_cell(cell)];
    let opts = BatchOptions::default();
    let bb = BranchBoundAlign::new();
    let err = bb.pairwise(&weighted, None, &opts).unwrap_err();
    assert_eq!(bb.pairwise(&[], Some(&weighted), &opts).unwrap_err(), err);
    let iterative = IterativeAlign::new();
    let err = iterative.pairwise(&celled, None, &opts).unwrap_err();
    assert_eq!(
        iterative.pairwise(&[], Some(&celled), &opts).unwrap_err(),
        Error::Other {
            index: 0,
            error: Box::new(err)
        }
    );
    let plain = [Structure::new(&points)];
    let mixed = [plain[0].clone(), celled[0].clone()];
    let err = iterative.pairwise(&[], Some(&mixed), &opts).unwrap_err();
    assert!(matches!(&err, Error::Other { index: 1, .. }), "{err}");

    let periodic = PeriodicAlign::new();
    let cells = [celled[0].clone(), celled[0].clone()];
    let empty = periodic.pairwise(&[], Some(&cells), &opts).unwrap();
    assert!(empty.periodic() && empty.shape() == (0, 2));
}

#[test]
fn integer_labels_of_any_width_and_type_mismatch() {
    let points = clusters(1, 7);
    let ids: Vec<usize> = (0..N_ATOMS).map(|i| i % 3).collect();
    let names: Vec<&str> = ids.iter().map(|&i| ["A", "B", "C"][i]).collect();
    let as_usize = Structure::new(&points).with_labels(&ids).unwrap();
    let as_u64 = Structure::new(&points)
        .with_labels(&ids.iter().map(|&i| i as u64).collect::<Vec<_>>())
        .unwrap();
    let aligner = IterativeAlign::new();
    assert_eq!(aligner.align(&as_usize, &as_u64).unwrap().distance(), 0.0);

    let too_big = vec![u64::MAX; N_ATOMS];
    let err = Structure::new(&points).with_labels(&too_big).unwrap_err();
    assert!(err.to_string().contains("does not fit"), "{err}");

    let strings = Structure::new(&points).with_labels(&names).unwrap();
    let err = aligner.align(&as_usize, &strings).unwrap_err();
    assert!(err.to_string().contains("label types differ"), "{err}");
}

#[test]
fn label_codes_match_expanded_labels() {
    use crate::Label;
    let points = clusters(1, 9);
    let names: Vec<&str> = (0..N_ATOMS).map(|i| ["B", "A", "C"][(i * i) % 3]).collect();
    let direct = Structure::new(&points).with_labels(&names).unwrap();
    let (ids, distinct): (Vec<u32>, Vec<Label>) = (
        names
            .iter()
            .map(|&n| u32::from(n != "A") + u32::from(n == "C"))
            .collect(),
        vec!["A".into(), "B".into(), "C".into()],
    );
    let coded = Structure::new(&points)
        .with_label_codes(&ids, distinct)
        .unwrap();
    let aligner = IterativeAlign::new();
    let a = aligner.align(&direct, &coded).unwrap();
    assert_eq!(a.distance(), 0.0);
    assert_eq!(a.permutation().0, Permutation::identity(N_ATOMS).0);

    let two: Vec<Label> = vec!["A".into(), "A".into()];
    assert!(Structure::new(&points).with_label_codes(&ids, two).is_err());
    let few: Vec<Label> = vec!["A".into()];
    assert!(Structure::new(&points).with_label_codes(&ids, few).is_err());
    let mixed: Vec<Label> = vec!["A".into(), Label::Int(1), "C".into()];
    assert!(Structure::new(&points)
        .with_label_codes(&ids, mixed)
        .is_err());
}

#[test]
fn new_batch_is_thread_independent_for_tied_optima() {
    let octahedron: [Point; 6] = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    let mut rng = ChaCha8Rng::seed_from_u64(13);
    let coords: Vec<Vec<Point>> = (0..8)
        .map(|_| {
            let mut shuffled = octahedron;
            shuffled.shuffle(&mut rng);
            shuffled.iter().map(|p| [p[1], -p[0], p[2]]).collect()
        })
        .collect();
    let structures: Vec<Structure> = coords.iter().map(|c| Structure::new(c)).collect();
    let aligner = IterativeAlign::new();
    let run = |threads| {
        (
            aligner
                .align_many(&structures[0], &structures, &with_threads(threads))
                .unwrap(),
            aligner
                .pairwise(&structures, None, &with_threads(threads))
                .unwrap(),
        )
    };
    let (one, four) = (run(1), run(4));
    assert_eq!(one, four);
    assert!(one.0.distance().iter().all(|&d| d < 1e-9));
    assert!(one.1.distance().iter().all(|&d| d < 1e-9));
}

#[test]
fn distances_only_keeps_no_transforms() {
    let set = labelled_structures(4, 46);
    let structures = view(&set);
    let aligner = IterativeAlign::new();
    let lean = BatchOptions {
        distances_only: true,
        ..Default::default()
    };
    let full = aligner
        .pairwise(&structures, None, &BatchOptions::default())
        .unwrap();
    let only = aligner.pairwise(&structures, None, &lean).unwrap();
    assert_eq!(only.distance(), full.distance());
    assert_eq!(only.sources(), full.sources());
    assert!(only.rotation().is_empty() && only.permutation().is_empty());
    assert!(only.get(0).is_none() && full.get(0).is_some() && full.get(16).is_none());
    assert!(full.has_transforms() && !only.has_transforms());
    let (rows, cols) = full.shape();
    assert_eq!(full.get_2d(1, 2), full.get(cols + 2));
    assert!(full.get_2d(rows, 0).is_none() && full.get_2d(0, cols).is_none());
    assert!(only.get_2d(1, 2).is_none());
}
