use congrust::batch::{all_pairs, many_to_many, one_to_many, Output, StructureSet};
use congrust::groups::Groups;
use congrust::{Aligner, Error, IterativeAlign, Point};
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

fn method() -> IterativeAlign {
    IterativeAlign::new(Groups::single(N_ATOMS))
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
            assert_eq!(res.distance[k], a.distance);
            assert_eq!(res.rotation[k], a.rotation);
            assert_eq!(res.translation[k], a.translation);
            assert_eq!(res.inverted[k], a.inverted);
            assert_eq!(
                &res.permutation[k * N_ATOMS..(k + 1) * N_ATOMS],
                &a.permutation.0[..]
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
    assert_eq!(res.distance[3], a.distance);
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
            let alignment = congrust::Alignment {
                distance: res.distance[k],
                rotation: res.rotation[k],
                translation: res.translation[k],
                inverted: res.inverted[k],
                permutation: congrust::Permutation(
                    res.permutation[k * N_ATOMS..(k + 1) * N_ATOMS].to_vec(),
                ),
            };
            let aligned = alignment.apply(set.get(i));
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
    assert!(StructureSet::new(&coords, 5).is_err());
}
