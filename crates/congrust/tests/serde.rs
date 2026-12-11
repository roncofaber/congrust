#![cfg(feature = "serde")]

use congrust::Cell;
use congrust::{
    Aligner, Alignment, Alignments, BatchOptions, CommonSearch, MotifSearch, Point, SphericalAlign,
    Structure,
};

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

    let by_hand = Alignment::new(
        0.5,
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [0.0; 3],
        false,
        congrust::Permutation::identity(4),
    );
    assert!(by_hand.max_deviation().is_nan());
    let back: Alignment = serde_json::from_str(&serde_json::to_string(&by_hand).unwrap()).unwrap();
    assert_eq!(back, by_hand);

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

    let big = Cell::new([[40.0, 0.0, 0.0], [0.0, 40.0, 0.0], [0.0, 0.0, 40.0]]).unwrap();
    let part = Structure::new(&reference[..5]);
    for target in [
        Structure::new(&target),
        Structure::new(&target).with_cell(big),
    ] {
        let motif = MotifSearch::new().align(&part, &target).unwrap();
        assert_eq!(motif.images().is_some(), target.cell().is_some());
        let back: congrust::MotifMatch =
            serde_json::from_str(&serde_json::to_string(&motif).unwrap()).unwrap();
        assert_eq!(back, motif);

        let common = CommonSearch::new(0.1)
            .unwrap()
            .align(&part, &target)
            .unwrap()
            .unwrap();
        assert_eq!(common.images().is_some(), target.cell().is_some());
        let back: congrust::CommonMatch =
            serde_json::from_str(&serde_json::to_string(&common).unwrap()).unwrap();
        assert_eq!(back, common);
    }

    let forged = serde_json::to_string(&a)
        .unwrap()
        .replace("SphericalAlign", "NoSuchAlign");
    assert!(serde_json::from_str::<Alignment>(&forged).is_err());

    let mut value = serde_json::to_value(&a).unwrap();
    value["rotation"][0][0] = serde_json::json!(2.0);
    assert!(serde_json::from_value::<Alignment>(value).is_err());
}

#[test]
fn malformed_alignments_are_rejected_not_indexed() {
    let reference = cloud();
    let (r, t) = (Structure::new(&reference), Structure::new(&reference));
    let aligner = SphericalAlign::new(1.0, 6).unwrap();
    let batch = aligner
        .align_many(&r, &[t.clone(), t.clone()], &Default::default())
        .unwrap();
    let good = serde_json::to_value(&batch).unwrap();
    assert!(serde_json::from_value::<Alignments>(good.clone()).is_ok());

    let light = BatchOptions::default().with_distances_only(true);
    let light = aligner.align_many(&r, &[t.clone(), t], &light).unwrap();
    let back: Alignments = serde_json::from_value(serde_json::to_value(&light).unwrap()).unwrap();
    assert!(back.get(0).is_none());

    let broken = |edit: &dyn Fn(&mut serde_json::Value)| {
        let mut value = good.clone();
        edit(&mut value);
        serde_json::from_value::<Alignments>(value)
    };
    assert!(broken(&|v| {
        v["distance"].as_array_mut().unwrap().pop();
    })
    .is_err());
    assert!(broken(&|v| {
        v["permutation"].as_array_mut().unwrap().pop();
    })
    .is_err());
    assert!(broken(&|v| {
        v["rotation"] = serde_json::json!([]);
    })
    .is_err());
    assert!(broken(&|v| {
        v["permutation"][0] = serde_json::json!(9);
    })
    .is_err());
    assert!(broken(&|v| {
        v["rotation"][0][0][0] = serde_json::json!(2.0);
    })
    .is_err());
    assert!(broken(&|v| {
        v["shape"] = serde_json::json!([1, 3]);
    })
    .is_err());
    assert!(broken(&|v| {
        v["shape"] = serde_json::json!([usize::MAX, 2]);
    })
    .is_err());
}

#[test]
fn deserialization_validates_what_the_types_can_check() {
    use congrust::{CommonMatch, MotifMatch};
    use serde_json::json;

    let batch = {
        let reference = cloud();
        let (r, t) = (Structure::new(&reference), Structure::new(&reference));
        SphericalAlign::new(1.0, 6)
            .unwrap()
            .align_many(&r, &[t], &Default::default())
            .unwrap()
    };
    let mut value = serde_json::to_value(&batch).unwrap();
    value["max_deviation"] = json!([null]);
    let back: Alignments = serde_json::from_value(value).unwrap();
    assert!(back.max_deviation()[0].is_nan());
    assert!(serde_json::to_value(&back).unwrap()["max_deviation"][0].is_null());

    let identity = json!([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    let alignment = |permutation: serde_json::Value| {
        serde_json::from_value::<Alignment>(json!({
            "distance": 0.0, "rmsd": 0.0, "max_deviation": null, "rotation": identity,
            "translation": [0.0, 0.0, 0.0], "inverted": false, "permutation": permutation,
            "source": "Direct", "lower_bound": null, "certified": false, "cell": null,
            "method": "Unknown",
        }))
    };
    assert!(alignment(json!([1, 0])).is_ok());
    assert!(alignment(json!([999, 0])).is_err());

    let motif = |permutation: serde_json::Value, unmatched: serde_json::Value| {
        serde_json::from_value::<MotifMatch>(json!({
            "distance": 0.0, "rmsd": 0.0, "max_deviation": 0.0, "rotation": identity,
            "inverted": false, "translation": [0.0, 0.0, 0.0],
            "matched_centroid": [0.0, 0.0, 0.0], "permutation": permutation,
            "unmatched": unmatched, "images": null, "swapped": false, "periodic": null,
            "source": "Direct",
        }))
    };
    assert!(motif(json!([2, 0]), json!([1])).is_ok());
    let forged = json!([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    let mut value = serde_json::to_value(
        MotifSearch::new()
            .align(&Structure::new(&cloud()[..4]), &Structure::new(&cloud()))
            .unwrap(),
    )
    .unwrap();
    value["rotation"] = forged.clone();
    assert!(serde_json::from_value::<MotifMatch>(value).is_err());
    assert!(motif(json!([999]), json!([])).is_err());
    assert!(motif(json!([0, 0]), json!([])).is_err());
    let images = |images: serde_json::Value| {
        serde_json::from_value::<MotifMatch>(json!({
            "distance": 0.0, "rmsd": 0.0, "max_deviation": 0.0, "rotation": identity,
            "inverted": false, "translation": [0.0, 0.0, 0.0],
            "matched_centroid": [0.0, 0.0, 0.0], "permutation": [1, 0],
            "unmatched": [], "images": images, "swapped": false, "periodic": "B",
            "source": "Direct",
        }))
    };
    assert!(images(json!([[0, 0, 0], [0, 0, 0]])).is_ok());
    assert!(images(json!([[0, 0, 0]])).is_err());

    let common = |pairs_a: serde_json::Value, pairs_b: serde_json::Value| {
        serde_json::from_value::<CommonMatch>(json!({
            "distance": 0.0, "max_deviation": 0.0, "rotation": identity, "inverted": false,
            "translation": [0.0, 0.0, 0.0], "matched_centroid": [0.0, 0.0, 0.0],
            "pairs_a": pairs_a, "pairs_b": pairs_b, "unmatched_a": [1], "unmatched_b": [],
            "images": null, "periodic": null, "tolerance": 0.1, "source": "Direct",
            "upper_bound": null, "exact_completed": false, "search_complete": true,
        }))
    };
    assert!(common(json!([0]), json!([0])).is_ok());
    let mut value = serde_json::to_value(
        CommonSearch::new(0.1)
            .unwrap()
            .align(&Structure::new(&cloud()[..4]), &Structure::new(&cloud()))
            .unwrap()
            .unwrap(),
    )
    .unwrap();
    value["rotation"] = forged;
    assert!(serde_json::from_value::<CommonMatch>(value).is_err());
    assert!(common(json!([]), json!([])).is_err());
    assert!(common(json!([0]), json!([0, 1])).is_err());
    assert!(common(json!([7]), json!([0])).is_err());
}
