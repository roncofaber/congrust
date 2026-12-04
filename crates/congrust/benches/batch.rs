use congrust::{
    Aligner, BatchOptions, BranchBoundAlign, Cell, CommonSearch, FrameAlign, IterativeAlign,
    MotifSearch, PeriodicAlign, PeriodicMethod, Point, SphericalAlign, Structure,
};
use criterion::{criterion_group, criterion_main, Criterion};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

fn random_points(rng: &mut ChaCha8Rng, n: usize) -> Vec<Point> {
    (0..n)
        .map(|_| {
            [
                rng.gen_range(-3.0..3.0),
                rng.gen_range(-3.0..3.0),
                rng.gen_range(-3.0..3.0),
            ]
        })
        .collect()
}

fn rotated_z(points: &[Point], angle: f64) -> Vec<Point> {
    let (s, c) = angle.sin_cos();
    points
        .iter()
        .map(|p| [c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]])
        .collect()
}

fn bench_certified_and_searches(c: &mut Criterion) {
    let mut rng = ChaCha8Rng::seed_from_u64(1);
    let reference_points = random_points(&mut rng, 16);
    let rotated: Vec<Vec<Point>> = (1..=4)
        .map(|k| rotated_z(&reference_points, 0.4 * f64::from(k)))
        .collect();
    let reference = Structure::new(&reference_points);
    let targets: Vec<Structure> = rotated.iter().map(|t| Structure::new(t)).collect();
    let opts = BatchOptions::default();

    let branch_bound = BranchBoundAlign::new();
    c.bench_function("branch_bound_align_many_4x16", |bench| {
        bench.iter(|| {
            branch_bound
                .align_many(&reference, &targets, &opts)
                .unwrap()
        })
    });

    let cell = Cell::new([[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]]).unwrap();
    let box_points: Vec<Point> = (0..16)
        .map(|_| std::array::from_fn(|_| rng.gen_range(0.0..8.0)))
        .collect();
    let shifted: Vec<Vec<Point>> = (1..=4)
        .map(|k| {
            let shift = 0.7 * f64::from(k);
            box_points
                .iter()
                .map(|p| [(p[0] + shift).rem_euclid(8.0), p[1], p[2]])
                .collect()
        })
        .collect();
    let box_reference = Structure::new(&box_points).with_cell(cell.clone());
    let box_targets: Vec<Structure> = shifted
        .iter()
        .map(|t| Structure::new(t).with_cell(cell.clone()))
        .collect();
    for (name, method) in [
        ("periodic_fourier_align_many_4x16", PeriodicMethod::Fourier),
        (
            "periodic_branch_bound_align_many_4x16",
            PeriodicMethod::BranchBound,
        ),
    ] {
        let periodic = PeriodicAlign::new().with_method(method);
        c.bench_function(name, |bench| {
            bench.iter(|| {
                periodic
                    .align_many(&box_reference, &box_targets, &opts)
                    .unwrap()
            })
        });
    }

    let host_points: Vec<Vec<Point>> = (1..=4)
        .map(|k| {
            let mut host = rotated_z(&reference_points, 0.4 * f64::from(k));
            host.extend(random_points(&mut rng, 8));
            host
        })
        .collect();
    let hosts: Vec<Structure> = host_points.iter().map(|h| Structure::new(h)).collect();
    let motif_points = &reference_points[..8];
    let motif = Structure::new(motif_points);
    let motif_search = MotifSearch::new();
    c.bench_function("motif_search_align_many_4x24", |bench| {
        bench.iter(|| motif_search.align_many(&motif, &hosts, &opts).unwrap())
    });
    let common = CommonSearch::new(0.1).unwrap();
    c.bench_function("common_search_align_many_4x24", |bench| {
        bench.iter(|| common.align_many(&reference, &hosts, &opts).unwrap())
    });
}

fn bench(c: &mut Criterion) {
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let a = random_points(&mut rng, 28);
    let b = random_points(&mut rng, 28);
    c.bench_function("kabsch_28", |bench| {
        bench.iter(|| congrust::kabsch(&a, &b, false).unwrap())
    });

    let cost: Vec<f64> = (0..225).map(|_| rng.gen_range(0.0..10.0)).collect();
    c.bench_function("assignment_15x15", |bench| {
        bench.iter(|| congrust::linear_assignment(&cost, 15, 15).unwrap())
    });

    let targets = random_points(&mut rng, 28 * 1000);
    let set: Vec<Structure> = targets.chunks(28).map(Structure::new).collect();
    let reference = Structure::new(&a);
    let opts = BatchOptions {
        distances_only: true,
        ..BatchOptions::default()
    };
    let iterative = IterativeAlign::new();
    c.bench_function("iterative_align_many_1000x28", |bench| {
        bench.iter(|| iterative.align_many(&reference, &set, &opts).unwrap())
    });

    let labels: Vec<u32> = (0..28)
        .map(|i| u32::from(i >= 1) + u32::from(i >= 13))
        .collect();
    let labelled: Vec<Structure> = targets
        .chunks(28)
        .map(|t| Structure::new(t).with_labels(&labels).unwrap())
        .collect();
    let reference = Structure::new(&a).with_labels(&labels).unwrap();
    let frame = FrameAlign::new();
    let spherical = SphericalAlign::new(1.0, 10).unwrap();
    c.bench_function("spherical_align_many", |bench| {
        bench.iter(|| spherical.align_many(&reference, &labelled, &opts).unwrap())
    });
    c.bench_function("frame_align_many", |bench| {
        bench.iter(|| frame.align_many(&reference, &labelled, &opts).unwrap())
    });
}

criterion_group! {
    name = benches;
    config = Criterion::default().sample_size(10);
    targets = bench, bench_certified_and_searches
}
criterion_main!(benches);
