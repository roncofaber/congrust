use congrust::blocks::{assignment, kabsch};
use congrust::{
    Aligner, BatchOptions, FrameAlign, IterativeAlign, Point, SphericalAlign, Structure,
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

fn bench(c: &mut Criterion) {
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let a = random_points(&mut rng, 28);
    let b = random_points(&mut rng, 28);
    c.bench_function("kabsch_28", |bench| {
        bench.iter(|| kabsch::fit(&a, &b, false).unwrap())
    });

    let cost: Vec<f64> = (0..225).map(|_| rng.gen_range(0.0..10.0)).collect();
    c.bench_function("assignment_15x15", |bench| {
        bench.iter(|| assignment::solve(&cost, 15, 15).unwrap())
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
    targets = bench
}
criterion_main!(benches);
