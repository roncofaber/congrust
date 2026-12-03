use congrust::blocks::groups::Groups;
use congrust::{
    Aligner, Alignment, BranchBoundAlign, FrameAlign, IterativeAlign, Point, SphericalAlign,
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

fn two_groups(first: usize, n: usize) -> Groups {
    Groups::new(
        vec![
            (0..first as u32).collect(),
            (first as u32..n as u32).collect(),
        ],
        n,
    )
    .unwrap()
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

fn pairs() -> Vec<(Vec<Point>, Vec<Point>, Groups)> {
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
        out.push((reference, target, two_groups(6, n)));
    }
    let cube = cube_with_centre();
    let target = scrambled(&mut rng, &cube, 8, 1.0, 0.0);
    out.push((cube.clone(), target, two_groups(8, 9)));
    let target = scrambled(&mut rng, &cube, 8, -1.0, 0.05);
    out.push((cube, target, two_groups(8, 9)));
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
    for j in &a.permutation().0 {
        write!(out, " {j}").unwrap();
    }
    out.push('\n');
}

fn snapshot() -> String {
    let mut out = String::new();
    for (i, (reference, target, groups)) in pairs().into_iter().enumerate() {
        let iterative = IterativeAlign::new(groups.clone());
        record(
            &mut out,
            &format!("iterative {i}"),
            &iterative.align(&reference, &target).unwrap(),
        );
        let spherical = SphericalAlign::new(groups, 1.0, 8)
            .unwrap()
            .with_n_peaks(6)
            .unwrap()
            .with_n_refine_peaks(2);
        record(
            &mut out,
            &format!("spherical {i}"),
            &spherical.align(&reference, &target).unwrap(),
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
    for (i, (reference, target, groups)) in pairs().into_iter().enumerate() {
        let spherical = SphericalAlign::new(groups.clone(), 1.0, 8).unwrap();
        let mut found = vec![
            IterativeAlign::new(groups.clone())
                .align(&reference, &target)
                .unwrap(),
            spherical.align(&reference, &target).unwrap(),
            FrameAlign::new(groups.clone())
                .align(&reference, &target)
                .unwrap(),
        ];
        if i < 2 {
            found.push(
                BranchBoundAlign::new(groups)
                    .align(&reference, &target)
                    .unwrap(),
            );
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
