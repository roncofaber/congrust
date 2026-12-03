use congrust::batch::{one_to_many, Output, StructureSet};
use congrust::blocks::groups::Groups;
use congrust::{
    blocks::{assignment, kabsch},
    methods::{FrameKernel, IterativeKernel, SphericalKernel},
    Point,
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

    let m = IterativeKernel::new(Groups::single(28));
    let targets = random_points(&mut rng, 28 * 1000);
    let set = StructureSet::new(&targets, 28).unwrap();
    c.bench_function("iterative_one_to_many_1000x28", |bench| {
        bench.iter(|| one_to_many(&m, &a, &set, Output::DistancesOnly, None).unwrap())
    });

    let groups = Groups::new(
        vec![(0..1).collect(), (1..13).collect(), (13..28).collect()],
        28,
    )
    .unwrap();
    let frame = FrameKernel::new(groups.clone());
    let spherical = SphericalKernel::new(groups, 1.0, 10).unwrap();
    c.bench_function("spherical_one_to_many", |bench| {
        bench.iter(|| one_to_many(&spherical, &a, &set, Output::DistancesOnly, None).unwrap())
    });
    c.bench_function("frame_one_to_many", |bench| {
        bench.iter(|| one_to_many(&frame, &a, &set, Output::DistancesOnly, None).unwrap())
    });
}

criterion_group! {
    name = benches;
    config = Criterion::default().sample_size(10);
    targets = bench
}
criterion_main!(benches);
