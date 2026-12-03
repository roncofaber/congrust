#![cfg(feature = "serde")]

use congrust::blocks::cell::Cell;
use congrust::{Aligner, Alignment, Alignments, Point, SphericalAlign, Structure};

fn cloud() -> Vec<Point> {
    (0..9)
        .map(|i| {
            let t = f64::from(i);
            [(t * 1.7).sin() * 2.0, (t * 0.9).cos() * 1.5, t * 0.3 - 1.0]
        })
        .collect()
}

#[test]
fn results_round_trip_through_json() {
    let reference = cloud();
    let target: Vec<Point> = reference
        .iter()
        .rev()
        .map(|p| [p[1], -p[0], p[2]])
        .collect();
    let (r, t) = (Structure::new(&reference), Structure::new(&target));
    let aligner = SphericalAlign::new(1.0, 6).unwrap();

    let a = aligner.align(&r, &t).unwrap();
    assert_eq!(a.method(), "SphericalAlign");
    let back: Alignment = serde_json::from_str(&serde_json::to_string(&a).unwrap()).unwrap();
    assert_eq!(back, a);

    let cell = Cell::new([[9.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]]).unwrap();
    let periodic = a.clone().with_cell(cell);
    let back: Alignment = serde_json::from_str(&serde_json::to_string(&periodic).unwrap()).unwrap();
    assert_eq!(back, periodic);

    let batch = aligner
        .align_many(&r, &[t.clone(), t], &Default::default())
        .unwrap();
    assert!(batch.lower_bound().iter().all(|b| b.is_nan()));
    let back: Alignments = serde_json::from_str(&serde_json::to_string(&batch).unwrap()).unwrap();
    assert_eq!(back, batch);

    let forged = serde_json::to_string(&a)
        .unwrap()
        .replace("SphericalAlign", "NoSuchAlign");
    assert!(serde_json::from_str::<Alignment>(&forged).is_err());
}
