use congrust::aligner::GroupAligner;
use congrust::blocks::cell::Cell;
use congrust::blocks::groups::Groups;
use congrust::methods::{
    AnyKernel, BestOf, BestOfKernel, BranchBoundKernel, FrameKernel, IterativeKernel,
    PeriodicKernel, SphericalKernel,
};
use congrust::{
    Aligner, Alignment, AnyAligner, BranchBoundAlign, Error, FrameAlign, IterativeAlign, Label,
    PeriodicAlign, Point, SphericalAlign, Structure,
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
        let iterative = IterativeAlign::new().with_invert(true);
        record(
            &mut out,
            &format!("iterative {i}"),
            &align(&iterative, &reference, &target, &labels),
        );
        let spherical = SphericalAlign::new(1.0, 8)
            .unwrap()
            .with_invert(true)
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
    let spherical = SphericalAlign::new(1.0, 8).unwrap().with_invert(true);
    for (i, (reference, target, labels)) in pairs().into_iter().enumerate() {
        let mut found = vec![
            align(
                &IterativeAlign::new().with_invert(true),
                &reference,
                &target,
                &labels,
            ),
            align(&spherical, &reference, &target, &labels),
            align(
                &FrameAlign::new().with_invert(true),
                &reference,
                &target,
                &labels,
            ),
        ];
        if i < 2 {
            found.push(align(
                &BranchBoundAlign::new().with_invert(true),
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

fn weighted_sum(
    reference: &[Point],
    aligned: &[Point],
    weights: &[f64],
    cell: Option<&Cell>,
) -> f64 {
    reference
        .iter()
        .zip(aligned)
        .zip(weights)
        .map(|((r, a), w)| {
            let d = std::array::from_fn(|k| a[k] - r[k]);
            let d = cell.map_or(d, |c| c.min_image(d).0);
            w * d.iter().map(|x| x * x).sum::<f64>()
        })
        .sum::<f64>()
        .sqrt()
}

fn strings(labels: &[u8]) -> Vec<String> {
    labels.iter().map(|l| format!("e{l}")).collect()
}

fn periodic_structures<'a>(
    reference: &'a [Point],
    target: &'a [Point],
    names: &[String],
    cell: &Cell,
    weights: Option<&'a [f64]>,
) -> (Structure<'a>, Structure<'a>) {
    let a = Structure::new(reference).with_labels(names).unwrap();
    let a = match weights {
        Some(w) => a.with_weights(w).unwrap(),
        None => a,
    };
    let b = Structure::new(target).with_labels(names).unwrap();
    (a.with_cell(cell.clone()), b.with_cell(cell.clone()))
}

fn atom_weights(labels: &[u8], by_label: [f64; 2]) -> Vec<f64> {
    labels.iter().map(|&l| by_label[l as usize]).collect()
}

fn close(a: &Alignment, b: &Alignment, scale: f64, tol: f64) {
    assert_eq!(a.permutation(), b.permutation());
    assert_eq!(a.inverted(), b.inverted());
    for k in 0..3 {
        assert!((a.translation()[k] - b.translation()[k]).abs() < tol);
        for l in 0..3 {
            assert!((a.rotation()[k][l] - b.rotation()[k][l]).abs() < tol);
        }
    }
    assert!((a.distance() - scale * b.distance()).abs() < tol * (1.0 + a.distance()));
    assert!((a.rmsd() - b.rmsd()).abs() < tol);
    assert!((a.max_deviation() - b.max_deviation()).abs() < tol);
}

#[test]
fn uniform_weights_scale() {
    let names = ["O", "H"];
    let c = 4.0;
    let spherical = SphericalAlign::new(1.0, 8).unwrap();
    let best = BestOf::new(vec![FrameAlign::new().into(), IterativeAlign::new().into()]).unwrap();
    for (i, (reference, target, labels)) in pairs().into_iter().enumerate().take(6) {
        let labels: Vec<&str> = labels.iter().map(|&l| names[l as usize]).collect();
        let weights = vec![c; reference.len()];
        let plain = (labelled(&reference, &labels), labelled(&target, &labels));
        let heavy = (
            labelled(&reference, &labels)
                .with_weights(&weights)
                .unwrap(),
            labelled(&target, &labels),
        );
        for aligner in [
            &IterativeAlign::new() as &dyn Aligner,
            &spherical,
            &FrameAlign::new(),
            &best,
        ] {
            let unweighted = aligner.align(&plain.0, &plain.1).unwrap();
            let weighted = aligner.align(&heavy.0, &heavy.1).unwrap();
            close(&weighted, &unweighted, c.sqrt(), 1e-9);
            assert_eq!(weighted.lower_bound(), None, "pair {i}");
        }
    }
    let (reference, target, labels, cell) = periodic_pair();
    let names = strings(&labels);
    let weights = vec![c; reference.len()];
    let periodic = |w: Option<&[f64]>| {
        let (a, b) = periodic_structures(&reference, &target, &names, &cell, w);
        PeriodicAlign::new().unwrap().align(&a, &b).unwrap()
    };
    close(&periodic(Some(&weights)), &periodic(None), c.sqrt(), 1e-9);
}

#[test]
fn weighted_fit_is_optimal() {
    let mut rng = ChaCha8Rng::seed_from_u64(5);
    let reference: Vec<Point> = (0..8)
        .map(|_| std::array::from_fn(|k| rng.gen_range(-2.0..2.0) * (k as f64 + 1.0)))
        .collect();
    let labels = two_labels(4, 8);
    let integer = atom_weights(&labels, [3.0, 1.0]);
    let mut target = transform(
        &reference,
        &random_rotation(&mut rng),
        1.0,
        [1.0, 2.0, -3.0],
    );
    for p in &mut target {
        for c in p.iter_mut() {
            *c += 0.3 * rng.gen_range(-1.0..1.0);
        }
    }
    let names = ["O", "H"];
    let labels: Vec<&str> = labels.iter().map(|&l| names[l as usize]).collect();
    let weighted = IterativeAlign::new()
        .align(
            &labelled(&reference, &labels)
                .with_weights(&integer)
                .unwrap(),
            &labelled(&target, &labels),
        )
        .unwrap();
    let unweighted = IterativeAlign::new()
        .align(&labelled(&reference, &labels), &labelled(&target, &labels))
        .unwrap();
    let identity: Vec<u32> = (0..8).collect();
    assert_eq!(weighted.permutation().0, identity);
    assert!((0..3)
        .any(|k| (0..3)
            .any(|l| (weighted.rotation()[k][l] - unweighted.rotation()[k][l]).abs() > 1e-4)));

    let (mut repeated_reference, mut repeated_target) = (Vec::new(), Vec::new());
    for (i, &w) in integer.iter().enumerate() {
        for _ in 0..w as usize {
            repeated_reference.push(reference[i]);
            repeated_target.push(target[i]);
        }
    }
    let closed =
        congrust::blocks::kabsch::fit(&repeated_reference, &repeated_target, false).unwrap();
    for k in 0..3 {
        assert!((weighted.translation()[k] - closed.translation()[k]).abs() < 1e-10);
        for l in 0..3 {
            assert!((weighted.rotation()[k][l] - closed.rotation()[k][l]).abs() < 1e-10);
        }
    }
    let moved = weighted.apply(&target).unwrap();
    let mass: f64 = integer.iter().sum();
    for k in 0..3 {
        let centroid =
            |p: &[Point]| p.iter().zip(&integer).map(|(p, w)| w * p[k]).sum::<f64>() / mass;
        assert!((centroid(&moved) - centroid(&reference)).abs() < 1e-10);
    }
    let direct = weighted_sum(&reference, &moved, &integer, None);
    assert!((direct - weighted.distance()).abs() < 1e-12);
    assert!((weighted.rmsd() - direct / mass.sqrt()).abs() < 1e-12);
    let (_, max) = deviations(&reference, &moved);
    assert!((weighted.max_deviation() - max).abs() < 1e-12);
}

#[test]
fn weighted_changes_result() {
    let mut rng = ChaCha8Rng::seed_from_u64(8);
    let reference: Vec<Point> = (0..9)
        .map(|_| std::array::from_fn(|k| rng.gen_range(-2.0..2.0) * (k as f64 + 1.0)))
        .collect();
    let labels = two_labels(3, 9);
    let mut target = transform(&reference, &random_rotation(&mut rng), 1.0, [1.0, 0.0, 2.0]);
    for p in target.iter_mut().skip(3) {
        for c in p.iter_mut() {
            *c += 0.8 * rng.gen_range(-1.0..1.0);
        }
    }
    let weights = atom_weights(&labels, [100.0, 1.0]);
    let names = ["Fe", "H"];
    let labels: Vec<&str> = labels.iter().map(|&l| names[l as usize]).collect();
    let spherical = SphericalAlign::new(1.0, 8).unwrap();
    for aligner in [
        &IterativeAlign::new() as &dyn Aligner,
        &spherical,
        &FrameAlign::new(),
    ] {
        let weighted = aligner
            .align(
                &labelled(&reference, &labels)
                    .with_weights(&weights)
                    .unwrap(),
                &labelled(&target, &labels),
            )
            .unwrap();
        let plain = aligner
            .align(&labelled(&reference, &labels), &labelled(&target, &labels))
            .unwrap();
        let own = weighted_sum(
            &reference,
            &weighted.apply(&target).unwrap(),
            &weights,
            None,
        );
        assert!((own - weighted.distance()).abs() < 1e-10);
        let under_weights =
            weighted_sum(&reference, &plain.apply(&target).unwrap(), &weights, None);
        assert!(
            weighted.distance() < under_weights - 1e-3,
            "{} {under_weights}",
            weighted.distance()
        );
    }
}

#[test]
fn periodic_weights_follow_the_minimum_image_objective() {
    let (reference, target, labels, cell) = periodic_pair();
    let names = strings(&labels);
    let weights = atom_weights(&labels, [10.0, 0.5]);
    let aligner = PeriodicAlign::new().unwrap();
    let (a, b) = periodic_structures(&reference, &target, &names, &cell, Some(&weights));
    let weighted = aligner.align(&a, &b).unwrap();
    let (a, b) = periodic_structures(&reference, &target, &names, &cell, None);
    let plain = aligner.align(&a, &b).unwrap();
    let direct = weighted_sum(
        &reference,
        &weighted.apply(&target).unwrap(),
        &weights,
        Some(&cell),
    );
    assert!((direct - weighted.distance()).abs() < 1e-10);
    let under_weights = weighted_sum(
        &reference,
        &plain.apply(&target).unwrap(),
        &weights,
        Some(&cell),
    );
    assert!(
        weighted.distance() < under_weights - 1e-6,
        "{} {under_weights}",
        weighted.distance()
    );
    let moved = weighted.apply(&target).unwrap();
    let mass: f64 = weights.iter().sum();
    for k in 0..3 {
        let residual: f64 = reference
            .iter()
            .zip(&moved)
            .zip(&weights)
            .map(|((r, m), w)| w * cell.min_image(std::array::from_fn(|c| m[c] - r[c])).0[k])
            .sum::<f64>()
            / mass;
        assert!(residual.abs() < 1e-8, "axis {k}: {residual}");
    }
    assert!((weighted.rmsd() - direct / mass.sqrt()).abs() < 1e-10);
}

#[test]
fn weight_errors_and_rules() {
    let points: Vec<Point> = (0..6)
        .map(|i| [i as f64, (i * i) as f64 * 0.3, 0.5 * (i % 3) as f64])
        .collect();
    let labels = ["x", "x", "x", "y", "y", "y"];
    let message = |result: Result<Alignment, Error>| result.unwrap_err().to_string();
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let mut w = [1.0; 6];
        w[2] = bad;
        assert!(Structure::new(&points).with_weights(&w).is_err(), "{bad}");
    }
    let w = [2.0, 2.0, 2.0, 1.0, 1.0, 1.0];
    let uneven = [2.0, 2.0, 3.0, 1.0, 1.0, 1.0];
    let heavier = [3.0, 3.0, 3.0, 1.0, 1.0, 1.0];
    let plain = labelled(&points, &labels);
    let aligner = IterativeAlign::new();
    let text = message(aligner.align(&plain.clone().with_weights(&uneven).unwrap(), &plain));
    assert!(text.contains("differ within"), "{text}");
    let text = message(aligner.align(
        &plain.clone().with_weights(&w).unwrap(),
        &plain.clone().with_weights(&heavier).unwrap(),
    ));
    assert!(text.contains("differently"), "{text}");

    let weighted = plain.clone().with_weights(&w).unwrap();
    let one = aligner.align(&weighted, &plain).unwrap();
    let swapped = aligner.align(&plain, &weighted).unwrap();
    let both = aligner.align(&weighted, &weighted).unwrap();
    assert_eq!(one.distance().to_bits(), both.distance().to_bits());
    assert_eq!(swapped.distance().to_bits(), both.distance().to_bits());

    let bb = BranchBoundAlign::new();
    assert!(message(bb.align(&weighted, &plain)).contains("BranchBoundAlign"));
    let best = BestOf::new(vec![
        FrameAlign::new().into(),
        BranchBoundAlign::new().into(),
    ])
    .unwrap();
    assert!(message(best.align(&plain, &weighted)).contains("BranchBoundAlign"));
    assert!(bb.align(&plain, &plain).is_ok());

    let (reference, target, pl, cell) = periodic_pair();
    let names = strings(&pl);
    let weights = atom_weights(&pl, [2.0, 1.0]);
    let periodic = PeriodicAlign::new()
        .unwrap()
        .with_method(congrust::PeriodicMethod::BranchBound);
    let a = Structure::new(&reference)
        .with_labels(&names)
        .unwrap()
        .with_weights(&weights)
        .unwrap()
        .with_cell(cell.clone());
    let b = Structure::new(&target)
        .with_labels(&names)
        .unwrap()
        .with_cell(cell);
    assert!(message(periodic.align(&a, &b)).contains("BranchBound"));
}

#[test]
fn weighted_batches_match_single_aligns() {
    let names = ["O", "H"];
    let all = pairs();
    let (reference, _, labels) = &all[0];
    let labels: Vec<&str> = labels.iter().map(|&l| names[l as usize]).collect();
    let weights = atom_weights(&all[0].2, [3.0, 0.5]);
    let targets: Vec<(Vec<Point>, Vec<&str>)> = all
        .iter()
        .take(5)
        .map(|(_, t, l)| (t.clone(), l.iter().map(|&l| names[l as usize]).collect()))
        .collect();
    let reference_structure = labelled(reference, &labels).with_weights(&weights).unwrap();
    let structures: Vec<Structure> = targets.iter().map(|(t, l)| labelled(t, l)).collect();
    let aligner = FrameAlign::new();
    for threads in [1, 24] {
        let opts = congrust::BatchOptions {
            threads: Some(threads),
            ..Default::default()
        };
        let many = aligner
            .align_many(&reference_structure, &structures, &opts)
            .unwrap();
        for (j, s) in structures.iter().enumerate() {
            let single = aligner.align(&reference_structure, s).unwrap();
            assert_eq!(many.get(j).unwrap(), single, "threads {threads} target {j}");
        }
    }
    let mut all_structures = vec![reference_structure.clone()];
    all_structures.extend(structures.iter().cloned());
    let matrix = aligner
        .pairwise(&all_structures, None, &Default::default())
        .unwrap();
    assert_eq!(matrix.shape(), (6, 6));
    assert_eq!(matrix.get(0).unwrap().distance(), 0.0);

    let other: Vec<f64> = weights.iter().map(|w| w * 2.0).collect();
    let mut clashing = structures.clone();
    clashing[3] = labelled(&targets[3].0, &targets[3].1)
        .with_weights(&other)
        .unwrap();
    let error = aligner
        .align_many(&reference_structure, &clashing, &Default::default())
        .unwrap_err()
        .to_string();
    assert!(error.contains("structure 3"), "{error}");
}

#[test]
fn best_of_compares_members_under_the_weights() {
    let names = ["a", "b"];
    let weights_by_label = [30.0, 1.0];
    let spherical = SphericalAlign::new(1.0, 6).unwrap();
    let members: [(&str, AnyAligner); 3] = [
        ("iterative", IterativeAlign::new().into()),
        ("spherical", spherical.clone().into()),
        ("frame", FrameAlign::new().into()),
    ];
    let best = BestOf::new(members.iter().map(|(_, m)| m.clone()).collect()).unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(404);
    let mut differing = 0;
    for case in 0..60 {
        let n = 10;
        let mut cloud = || -> Vec<Point> {
            (0..n)
                .map(|_| std::array::from_fn(|k| rng.gen_range(-2.0..2.0) * (k as f64 + 1.0)))
                .collect()
        };
        let (reference, target) = (cloud(), cloud());
        let labels = two_labels(5, n);
        let weights = atom_weights(&labels, weights_by_label);
        let labels: Vec<&str> = labels.iter().map(|&l| names[l as usize]).collect();
        let a = labelled(&reference, &labels)
            .with_weights(&weights)
            .unwrap();
        let b = labelled(&target, &labels);
        let single: Vec<f64> = [
            IterativeAlign::new().align(&a, &b).unwrap().distance(),
            spherical.align(&a, &b).unwrap().distance(),
            FrameAlign::new().align(&a, &b).unwrap().distance(),
        ]
        .to_vec();
        let lowest = single.iter().copied().fold(f64::INFINITY, f64::min);
        let highest = single.iter().copied().fold(0.0, f64::max);
        differing += usize::from(highest - lowest > 1e-6);
        let found = best.align(&a, &b).unwrap();
        assert!(
            found.distance() <= lowest,
            "case {case}: {} vs {single:?}",
            found.distance()
        );
        let batch = best
            .align_many(&a, std::slice::from_ref(&b), &Default::default())
            .unwrap();
        assert_eq!(
            batch.get(0).unwrap().distance().to_bits(),
            found.distance().to_bits()
        );
    }
    assert!(differing > 0, "no fixture separates the members");
}

#[test]
fn mirror_image_not_matched_by_default() {
    let mut rng = ChaCha8Rng::seed_from_u64(77);
    let reference: Vec<Point> = (0..12)
        .map(|_| {
            [
                rng.gen_range(-3.0..3.0),
                rng.gen_range(-2.0..2.0),
                rng.gen_range(-1.0..1.0),
            ]
        })
        .collect();
    let target = transform(
        &reference,
        &random_rotation(&mut rng),
        -1.0,
        [1.0, 2.0, 3.0],
    );
    let labels = vec![0u8; 12];
    let spherical = SphericalAlign::new(1.0, 8).unwrap();
    let branch = BranchBoundAlign::new();
    let defaults: [(&str, Alignment, Alignment); 4] = [
        (
            "iterative",
            align(&IterativeAlign::new(), &reference, &target, &labels),
            align(
                &IterativeAlign::new().with_invert(true),
                &reference,
                &target,
                &labels,
            ),
        ),
        (
            "spherical",
            align(&spherical, &reference, &target, &labels),
            align(
                &spherical.clone().with_invert(true),
                &reference,
                &target,
                &labels,
            ),
        ),
        (
            "frame",
            align(&FrameAlign::new(), &reference, &target, &labels),
            align(
                &FrameAlign::new().with_invert(true),
                &reference,
                &target,
                &labels,
            ),
        ),
        (
            "branch and bound",
            align(&branch, &reference, &target, &labels),
            align(
                &branch.clone().with_invert(true),
                &reference,
                &target,
                &labels,
            ),
        ),
    ];
    for (name, proper, mirrored) in &defaults {
        assert!(
            !proper.inverted() && proper.distance() > 0.5,
            "{name}: {}",
            proper.distance()
        );
        assert!(
            mirrored.inverted() && mirrored.distance() < 1e-6,
            "{name}: {}",
            mirrored.distance()
        );
    }
}

#[test]
fn best_of_reports_winner() {
    let spherical = SphericalAlign::new(1.0, 6)
        .unwrap()
        .with_n_peaks(1)
        .unwrap()
        .with_n_refine_peaks(0);
    let frame = FrameAlign::new();
    let iterative = IterativeAlign::new();
    let best = BestOf::new(vec![
        iterative.clone().into(),
        spherical.clone().into(),
        frame.clone().into(),
    ])
    .unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(31);
    let mut seen = std::collections::BTreeSet::new();
    let mut cases = Vec::new();
    for _ in 0..80 {
        let n = 10;
        let mut cloud = || -> Vec<Point> {
            (0..n)
                .map(|_| std::array::from_fn(|k| rng.gen_range(-2.0..2.0) * (k as f64 + 1.0)))
                .collect()
        };
        let (reference, target) = (cloud(), cloud());
        let labels = vec![0u8; n];
        let distances = [
            align(&iterative, &reference, &target, &labels).distance(),
            align(&spherical, &reference, &target, &labels).distance(),
            align(&frame, &reference, &target, &labels).distance(),
        ];
        let winner = (0..3).fold(0, |w, i| if distances[i] < distances[w] { i } else { w });
        let name = ["IterativeAlign", "SphericalAlign", "FrameAlign"][winner];
        let found = align(&best, &reference, &target, &labels);
        assert_eq!(found.method(), name, "{distances:?}");
        assert_eq!(found.distance(), distances[winner]);
        seen.insert(name);
        cases.push((reference, target, labels, name));
    }
    assert!(
        seen.contains("FrameAlign") && seen.contains("SphericalAlign"),
        "{seen:?}"
    );
    let single = [
        (IterativeAlign::new().into(), "IterativeAlign"),
        (
            SphericalAlign::new(1.0, 8).unwrap().into(),
            "SphericalAlign",
        ),
        (FrameAlign::new().into(), "FrameAlign"),
        (BranchBoundAlign::new().into(), "BranchBoundAlign"),
    ];
    let (reference, target, labels, _) = &cases[0];
    for (member, name) in single {
        let alone = BestOf::new(vec![member]).unwrap();
        assert_eq!(align(&alone, reference, target, labels).method(), name);
    }

    let reference = Structure::new(&cases[0].0)
        .with_labels(&cases[0].2)
        .unwrap();
    let targets: Vec<Structure> = cases
        .iter()
        .map(|(_, target, labels, _)| Structure::new(target).with_labels(labels).unwrap())
        .collect();
    let batch = best
        .align_many(&reference, &targets, &Default::default())
        .unwrap();
    for (j, target) in targets.iter().enumerate() {
        let alone = best.align(&reference, target).unwrap();
        assert_eq!(batch.methods().nth(j), Some(alone.method()));
        assert_eq!(batch.get(j).unwrap().method(), alone.method());
    }
    let few = &targets[..4];
    let grid = best.pairwise(few, None, &Default::default()).unwrap();
    for i in 0..4 {
        for j in 0..4 {
            if i != j {
                let alone = best.align(&few[i], &few[j]).unwrap();
                let cell = grid.get(i * 4 + j).unwrap();
                assert_eq!(cell.method(), alone.method(), "({i}, {j})");
            }
        }
    }
}

#[test]
fn best_of_reports_winner_under_weights() {
    let names = ["a", "b"];
    let weights_by_label = [30.0, 1.0];
    let spherical = SphericalAlign::new(1.0, 6)
        .unwrap()
        .with_n_peaks(1)
        .unwrap()
        .with_n_refine_peaks(0);
    let best = BestOf::new(vec![
        IterativeAlign::new().into(),
        spherical.clone().into(),
        FrameAlign::new().into(),
    ])
    .unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(404);
    let mut seen = std::collections::BTreeSet::new();
    for _ in 0..60 {
        let n = 10;
        let mut cloud = || -> Vec<Point> {
            (0..n)
                .map(|_| std::array::from_fn(|k| rng.gen_range(-2.0..2.0) * (k as f64 + 1.0)))
                .collect()
        };
        let (reference, target) = (cloud(), cloud());
        let labels = two_labels(5, n);
        let weights = atom_weights(&labels, weights_by_label);
        let labels: Vec<&str> = labels.iter().map(|&l| names[l as usize]).collect();
        let a = labelled(&reference, &labels)
            .with_weights(&weights)
            .unwrap();
        let b = labelled(&target, &labels);
        let distances = [
            IterativeAlign::new().align(&a, &b).unwrap().distance(),
            spherical.align(&a, &b).unwrap().distance(),
            FrameAlign::new().align(&a, &b).unwrap().distance(),
        ];
        let winner = (0..3).fold(0, |w, i| if distances[i] < distances[w] { i } else { w });
        let name = ["IterativeAlign", "SphericalAlign", "FrameAlign"][winner];
        let found = best.align(&a, &b).unwrap();
        assert_eq!(found.method(), name, "{distances:?}");
        let batch = best
            .align_many(&a, std::slice::from_ref(&b), &Default::default())
            .unwrap();
        assert_eq!(batch.methods().collect::<Vec<_>>(), [name]);
        seen.insert(name);
    }
    assert!(seen.len() >= 2, "{seen:?}");
}
