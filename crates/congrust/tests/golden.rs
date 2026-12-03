use congrust::aligner::GroupAligner;
use congrust::blocks::cell::Cell;
use congrust::blocks::groups::Groups;
use congrust::methods::{
    AnyKernel, BestOf, BestOfKernel, BranchBoundKernel, FrameKernel, IterativeKernel,
    PeriodicKernel, SphericalKernel,
};
use congrust::{
    Aligner, Alignment, BranchBoundAlign, Error, FrameAlign, IterativeAlign, Label, PeriodicAlign,
    Point, SphericalAlign, Structure,
};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::fmt::Write;

const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/golden_starts.txt");
const N_PAIRS: usize = 20;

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

fn cube_with_centre() -> Vec<Point> {
    let mut pts = Vec::new();
    for x in [-1.0, 1.0] {
        for y in [-1.0, 1.0] {
            for z in [-1.0, 1.0] {
                pts.push([x, y, z]);
            }
        }
    }
    pts.push([0.0; 3]);
    pts
}

fn two_labels(first: usize, n: usize) -> Vec<u8> {
    (0..n).map(|i| u8::from(i >= first)).collect()
}

fn scrambled(
    rng: &mut ChaCha8Rng,
    reference: &[Point],
    first: usize,
    s: f64,
    noise: f64,
) -> Vec<Point> {
    let n = reference.len();
    let mut q: Vec<u32> = (0..first as u32).collect();
    q.shuffle(rng);
    let mut rest: Vec<u32> = (first as u32..n as u32).collect();
    rest.shuffle(rng);
    q.extend(rest);
    let mut moved = transform(reference, &random_rotation(rng), s, [4.0, -2.0, 7.0]);
    for p in &mut moved {
        for c in p.iter_mut() {
            *c += noise * rng.gen_range(-1.0..1.0);
        }
    }
    q.iter().map(|&i| moved[i as usize]).collect()
}

fn pairs() -> Vec<(Vec<Point>, Vec<Point>, Vec<u8>)> {
    let mut rng = ChaCha8Rng::seed_from_u64(2026);
    let mut out = Vec::new();
    for i in 0..N_PAIRS - 2 {
        let n = 14;
        let reference: Vec<Point> = (0..n)
            .map(|_| {
                [
                    rng.gen_range(-3.0..3.0),
                    rng.gen_range(-2.0..2.0),
                    rng.gen_range(-1.0..1.0),
                ]
            })
            .collect();
        let s = if i % 2 == 0 { 1.0 } else { -1.0 };
        let noise = if i % 3 == 0 { 0.2 } else { 0.0 };
        let target = scrambled(&mut rng, &reference, 6, s, noise);
        out.push((reference, target, two_labels(6, n)));
    }
    let cube = cube_with_centre();
    let target = scrambled(&mut rng, &cube, 8, 1.0, 0.0);
    out.push((cube.clone(), target, two_labels(8, 9)));
    let target = scrambled(&mut rng, &cube, 8, -1.0, 0.05);
    out.push((cube, target, two_labels(8, 9)));
    out
}

fn record(out: &mut String, label: &str, a: &Alignment) {
    write!(
        out,
        "{label} {:016x} {}",
        a.distance().to_bits(),
        a.inverted() as u8
    )
    .unwrap();
    for row in a.rotation() {
        for x in row {
            write!(out, " {:016x}", x.to_bits()).unwrap();
        }
    }
    for x in a.translation() {
        write!(out, " {:016x}", x.to_bits()).unwrap();
    }
    for j in &a.permutation().0 {
        write!(out, " {j}").unwrap();
    }
    out.push('\n');
}

fn align(
    aligner: &impl Aligner,
    reference: &[Point],
    target: &[Point],
    labels: &[u8],
) -> Alignment {
    let reference = Structure::new(reference).with_labels(labels).unwrap();
    let target = Structure::new(target).with_labels(labels).unwrap();
    aligner.align(&reference, &target).unwrap()
}

fn snapshot() -> String {
    let mut out = String::new();
    for (i, (reference, target, labels)) in pairs().into_iter().enumerate() {
        let iterative = IterativeAlign::new();
        record(
            &mut out,
            &format!("iterative {i}"),
            &align(&iterative, &reference, &target, &labels),
        );
        let spherical = SphericalAlign::new(1.0, 8)
            .unwrap()
            .with_n_peaks(6)
            .unwrap()
            .with_n_refine_peaks(2);
        record(
            &mut out,
            &format!("spherical {i}"),
            &align(&spherical, &reference, &target, &labels),
        );
    }
    out
}

#[test]
#[ignore]
fn generate_golden() {
    std::fs::write(FIXTURE, snapshot()).unwrap();
}

#[test]
fn golden_snapshot_is_stable() {
    let expected = std::fs::read_to_string(FIXTURE).unwrap();
    let actual = snapshot();
    assert_eq!(expected.lines().count(), actual.lines().count());
    for (e, a) in expected.lines().zip(actual.lines()) {
        assert_eq!(e, a);
    }
}

fn deviations(reference: &[Point], aligned: &[Point]) -> (f64, f64) {
    let norms: Vec<f64> = reference
        .iter()
        .zip(aligned)
        .map(|(r, a)| (0..3).map(|k| (r[k] - a[k]).powi(2)).sum::<f64>().sqrt())
        .collect();
    let distance = norms.iter().map(|d| d * d).sum::<f64>().sqrt();
    (distance, norms.into_iter().fold(0.0, f64::max))
}

fn results() -> Vec<(Vec<Point>, Vec<Point>, Alignment)> {
    let mut out = Vec::new();
    let spherical = SphericalAlign::new(1.0, 8).unwrap();
    for (i, (reference, target, labels)) in pairs().into_iter().enumerate() {
        let mut found = vec![
            align(&IterativeAlign::new(), &reference, &target, &labels),
            align(&spherical, &reference, &target, &labels),
            align(&FrameAlign::new(), &reference, &target, &labels),
        ];
        if i < 2 {
            found.push(align(
                &BranchBoundAlign::new(),
                &reference,
                &target,
                &labels,
            ));
        }
        out.extend(
            found
                .into_iter()
                .map(|a| (reference.clone(), target.clone(), a)),
        );
    }
    out
}

#[test]
fn apply_matches_reported_metrics() {
    let all = results();
    assert!(all.iter().any(|(_, _, a)| a.inverted()));
    for (reference, target, a) in &all {
        let (distance, max) = deviations(reference, &a.apply(target).unwrap());
        assert!(
            (distance - a.distance()).abs() < 1e-12,
            "{distance} {}",
            a.distance()
        );
        assert!((a.rmsd() - distance / (reference.len() as f64).sqrt()).abs() < 1e-12);
        assert!(
            (a.max_deviation() - max).abs() < 1e-12,
            "{max} {}",
            a.max_deviation()
        );
    }
}

#[test]
fn inverse_round_trips() {
    let all = results();
    assert!(all.iter().any(|(_, _, a)| !a.inverted()));
    for (_, target, a) in &all {
        let inverse = a.inverse().unwrap();
        assert_eq!(inverse.distance(), a.distance());
        let back = inverse.apply(&a.apply(target).unwrap()).unwrap();
        for (b, t) in back.iter().zip(target) {
            for k in 0..3 {
                assert!((b[k] - t[k]).abs() < 1e-12);
            }
        }
    }
}

fn labelled<'a>(positions: &'a [Point], labels: &[&str]) -> Structure<'a> {
    Structure::new(positions).with_labels(labels).unwrap()
}

#[test]
fn label_order_independent() {
    let names = ["O", "H"];
    for (i, (reference, target, labels)) in pairs().into_iter().enumerate().take(6) {
        let labels: Vec<&str> = labels.iter().map(|&l| names[l as usize]).collect();
        let mut rng = ChaCha8Rng::seed_from_u64(900 + i as u64);
        let mut order: Vec<usize> = (0..target.len()).collect();
        order.shuffle(&mut rng);
        let shuffled: Vec<Point> = order.iter().map(|&k| target[k]).collect();
        let shuffled_labels: Vec<&str> = order.iter().map(|&k| labels[k]).collect();
        assert_ne!(shuffled_labels, labels);
        let mut sorted_order: Vec<usize> = (0..target.len()).collect();
        sorted_order.sort_by_key(|&k| shuffled_labels[k] != "O");
        let sorted: Vec<Point> = sorted_order.iter().map(|&k| shuffled[k]).collect();
        let sorted_labels: Vec<&str> = sorted_order.iter().map(|&k| shuffled_labels[k]).collect();
        let reference_structure = labelled(&reference, &labels);
        let spherical = SphericalAlign::new(1.0, 8).unwrap();
        for aligner in [
            &IterativeAlign::new() as &dyn Aligner,
            &spherical,
            &FrameAlign::new(),
        ] {
            let a = aligner
                .align(&reference_structure, &labelled(&shuffled, &shuffled_labels))
                .unwrap();
            let b = aligner
                .align(&reference_structure, &labelled(&sorted, &sorted_labels))
                .unwrap();
            assert_eq!(a.distance().to_bits(), b.distance().to_bits(), "pair {i}");
            assert_eq!(a.rotation(), b.rotation());
            let (distance, _) = deviations(&reference, &a.apply(&shuffled).unwrap());
            assert!((distance - a.distance()).abs() < 1e-12, "pair {i}");
        }
    }
}

fn index_groups(labels: &[u8]) -> Groups {
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); 2];
    for (i, &l) in labels.iter().enumerate() {
        members[l as usize].push(i as u32);
    }
    Groups::new(members, labels.len()).unwrap()
}

fn periodic_pair() -> (Vec<Point>, Vec<Point>, Vec<u8>, Cell) {
    let mut rng = ChaCha8Rng::seed_from_u64(77);
    let cell = Cell::new([[8.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 10.0]]).unwrap();
    let mut points = || -> Vec<Point> {
        (0..12)
            .map(|_| {
                [
                    rng.gen_range(0.0..8.0),
                    rng.gen_range(0.0..9.0),
                    rng.gen_range(0.0..10.0),
                ]
            })
            .collect()
    };
    (points(), points(), two_labels(7, 12), cell)
}

#[test]
fn index_groups_equivalent() {
    let strings = |labels: &[u8]| labels.iter().map(|l| l.to_string()).collect::<Vec<_>>();
    for (i, (reference, target, labels)) in pairs().into_iter().enumerate() {
        let groups = index_groups(&labels);
        let names = strings(&labels);
        let (a, b) = (
            Structure::new(&reference).with_labels(&names).unwrap(),
            Structure::new(&target).with_labels(&names).unwrap(),
        );
        let mut cases: Vec<(&str, Alignment, Alignment)> = vec![
            (
                "iterative",
                IterativeAlign::new().align(&a, &b).unwrap(),
                IterativeKernel::new(groups.clone())
                    .align(&reference, &target)
                    .unwrap(),
            ),
            (
                "spherical",
                SphericalAlign::new(1.0, 8).unwrap().align(&a, &b).unwrap(),
                SphericalKernel::new(groups.clone(), 1.0, 8)
                    .unwrap()
                    .align(&reference, &target)
                    .unwrap(),
            ),
            (
                "frame",
                FrameAlign::new().align(&a, &b).unwrap(),
                FrameKernel::new(groups.clone())
                    .align(&reference, &target)
                    .unwrap(),
            ),
        ];
        if i < 2 {
            cases.push((
                "branch_bound",
                BranchBoundAlign::new().align(&a, &b).unwrap(),
                BranchBoundKernel::new(groups.clone())
                    .align(&reference, &target)
                    .unwrap(),
            ));
            let best = BestOf::new(vec![
                SphericalAlign::new(1.0, 8).unwrap().into(),
                FrameAlign::new().into(),
            ])
            .unwrap();
            let kernel = BestOfKernel::new(vec![
                AnyKernel::Spherical(SphericalKernel::new(groups.clone(), 1.0, 8).unwrap()),
                AnyKernel::Frame(FrameKernel::new(groups.clone())),
            ])
            .unwrap();
            cases.push((
                "best_of",
                best.align(&a, &b).unwrap(),
                kernel.align(&reference, &target).unwrap(),
            ));
        }
        for (name, new, old) in &cases {
            assert_eq!(new, old, "{name} pair {i}");
            assert_eq!(
                new.translation().map(f64::to_bits),
                old.translation().map(f64::to_bits)
            );
        }
    }
    let (reference, target, labels, cell) = periodic_pair();
    let names = strings(&labels);
    let a = Structure::new(&reference)
        .with_labels(&names)
        .unwrap()
        .with_cell(cell.clone());
    let b = Structure::new(&target)
        .with_labels(&names)
        .unwrap()
        .with_cell(cell.clone());
    let new = PeriodicAlign::new().unwrap().align(&a, &b).unwrap();
    let old = PeriodicKernel::new(cell, index_groups(&labels))
        .unwrap()
        .align(&reference, &target)
        .unwrap();
    assert_eq!(new, old);
}

#[test]
fn errors_name_the_problem_and_degenerate_inputs_return() {
    let points: Vec<Point> = (0..4)
        .map(|i| [i as f64, (i * i) as f64, 0.5 * i as f64])
        .collect();
    let aligner = IterativeAlign::new();
    let message = |result: Result<Alignment, Error>| result.unwrap_err().to_string();

    let a = labelled(&points, &["x", "x", "x", "y"]);
    let b = labelled(&points, &["x", "x", "y", "y"]);
    let text = message(aligner.align(&a, &b));
    assert!(text.contains("[3, 1]") && text.contains("[2, 2]"), "{text}");
    let c = labelled(&points, &["x", "x", "x", "z"]);
    assert!(message(aligner.align(&a, &c)).contains("[3, 1]"));

    let mixed = Structure::new(&points).with_labels(&[
        Label::Int(1),
        Label::from("a"),
        Label::Int(1),
        Label::Int(2),
    ]);
    assert!(mixed.is_err());
    assert!(Label::try_from(u64::MAX).is_err());
    assert_eq!(Label::from(7u8), Label::Int(7));
    let plain = Structure::new(&points);
    assert!(message(aligner.align(&a, &plain)).contains("labels"));

    let cell = Cell::new([[9.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]]).unwrap();
    let other = Cell::new([[9.0, 0.0, 0.0], [0.0, 9.5, 0.0], [0.0, 0.0, 9.0]]).unwrap();
    let with_cell = Structure::new(&points).with_cell(cell.clone());
    assert!(message(PeriodicAlign::new().unwrap().align(&plain, &plain)).contains("cell"));
    assert!(message(aligner.align(&with_cell, &with_cell)).contains("cell"));
    let disagreeing = Structure::new(&points).with_cell(other);
    assert!(message(
        PeriodicAlign::new()
            .unwrap()
            .align(&with_cell, &disagreeing)
    )
    .contains("disagree"));
    assert!(message(PeriodicAlign::new().unwrap().align(&with_cell, &plain)).contains("only one"));

    let weights = [1.0; 4];
    let weighted = Structure::new(&points).with_weights(&weights).unwrap();
    assert!(message(aligner.align(&weighted, &plain)).contains("weights are not supported yet"));
    let best = BestOf::new(vec![FrameAlign::new().into()]).unwrap();
    assert!(message(best.align(&plain, &weighted)).contains("weights are not supported yet"));

    for n in [1usize, 2] {
        let few = &points[..n];
        let one = vec!["x"; n];
        let distinct: Vec<String> = (0..n).map(|i| i.to_string()).collect();
        let layouts = [
            (
                one.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
                Groups::single(n),
            ),
            (
                distinct.clone(),
                Groups::new((0..n as u32).map(|i| vec![i]).collect(), n).unwrap(),
            ),
        ];
        for (labels, groups) in &layouts {
            let (a, b) = (
                Structure::new(few).with_labels(labels).unwrap(),
                Structure::new(few).with_labels(labels).unwrap(),
            );
            let cases = [
                (
                    IterativeAlign::new().align(&a, &b).unwrap(),
                    IterativeKernel::new(groups.clone())
                        .align(few, few)
                        .unwrap(),
                ),
                (
                    SphericalAlign::new(1.0, 8).unwrap().align(&a, &b).unwrap(),
                    SphericalKernel::new(groups.clone(), 1.0, 8)
                        .unwrap()
                        .align(few, few)
                        .unwrap(),
                ),
                (
                    FrameAlign::new().align(&a, &b).unwrap(),
                    FrameKernel::new(groups.clone()).align(few, few).unwrap(),
                ),
            ];
            for (new, old) in &cases {
                assert_eq!(new, old, "{n} atoms");
                assert_eq!(
                    new.translation().map(f64::to_bits),
                    old.translation().map(f64::to_bits)
                );
            }
        }
    }
}

#[test]
fn non_contiguous_labels_match_index_groups_bit_for_bit() {
    let mut rng = ChaCha8Rng::seed_from_u64(31);
    let labels = ["A", "B", "A", "B", "A"];
    let groups = Groups::new(vec![vec![0, 2, 4], vec![1, 3]], 5).unwrap();
    for _ in 0..8 {
        let reference: Vec<Point> = (0..5)
            .map(|_| std::array::from_fn(|_| rng.gen_range(-3.0..3.0)))
            .collect();
        let target: Vec<Point> = (0..5)
            .map(|_| std::array::from_fn(|_| rng.gen_range(-3.0..3.0)))
            .collect();
        let (a, b) = (labelled(&reference, &labels), labelled(&target, &labels));
        let spherical = SphericalAlign::new(1.0, 8).unwrap();
        let cases = [
            (
                IterativeAlign::new().align(&a, &b).unwrap(),
                IterativeKernel::new(groups.clone())
                    .align(&reference, &target)
                    .unwrap(),
            ),
            (
                spherical.align(&a, &b).unwrap(),
                SphericalKernel::new(groups.clone(), 1.0, 8)
                    .unwrap()
                    .align(&reference, &target)
                    .unwrap(),
            ),
            (
                FrameAlign::new().align(&a, &b).unwrap(),
                FrameKernel::new(groups.clone())
                    .align(&reference, &target)
                    .unwrap(),
            ),
        ];
        for (new, old) in &cases {
            assert_eq!(new, old);
            assert_eq!(
                new.translation().map(f64::to_bits),
                old.translation().map(f64::to_bits)
            );
            assert_eq!(new.distance().to_bits(), old.distance().to_bits());
        }
    }
}
