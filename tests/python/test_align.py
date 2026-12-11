import pickle

import numpy as np
import pytest

import congrust
from conftest import random_cluster

LABELS = ["a"] * 15 + ["b"] * 15


def test_recovers_rotated_permuted_copy(scrambled_pair):
    reference, target, q = scrambled_pair
    result = congrust.IterativeAlign().align(
        congrust.Structure(reference, LABELS), congrust.Structure(target, LABELS)
    )
    assert result.distance < 1e-8
    assert not result.inverted
    np.testing.assert_array_equal(result.permutation, np.argsort(q))
    np.testing.assert_allclose(result.apply(target), reference, atol=1e-8)
    assert result.rotation.shape == (3, 3)
    assert result.translation.shape == (3,)
    assert result.permutation.dtype == np.uint32


def test_apply_reproduces_distance(rng):
    labels = ["a"] * 10 + ["b"] * 10
    reference, target = random_cluster(rng, 20), random_cluster(rng, 20)
    result = congrust.IterativeAlign().align(
        congrust.Structure(reference, labels), congrust.Structure(target, labels)
    )
    direct = np.linalg.norm(result.apply(target) - reference)
    assert abs(direct - result.distance) < 1e-9
    assert result.rmsd == pytest.approx(result.distance / np.sqrt(20))
    deviation = np.linalg.norm(result.apply(target) - reference, axis=1)
    assert result.max_deviation == pytest.approx(deviation.max(), abs=1e-12)


@pytest.mark.parametrize(
    "labels", [[0, 1], [0, 1, 2, 3], "abc", [0, "a", 1], [0.5, 1, 2], [0, 1, None]],
)
def test_invalid_labels_raise_error(labels, rng):
    with pytest.raises(congrust.Error):
        congrust.Structure(random_cluster(rng, 3), labels)


def test_different_label_counts_raise(rng):
    reference = congrust.Structure(random_cluster(rng, 4), ["a", "a", "a", "b"])
    target = congrust.Structure(random_cluster(rng, 4), ["a", "a", "b", "b"])
    with pytest.raises(congrust.Error, match="different label counts"):
        congrust.IterativeAlign().align(reference, target)


def test_nan_raises_error(rng):
    good = random_cluster(rng, 5)
    bad = good.copy()
    bad[2, 1] = np.nan
    aligner = congrust.IterativeAlign()
    with pytest.raises(congrust.Error):
        aligner.align(good, bad)
    with pytest.raises(congrust.Error):
        aligner.align(bad, good)


def test_wrong_shape_raises_error(rng):
    aligner = congrust.IterativeAlign()
    good = random_cluster(rng, 5)
    for bad in (rng.normal(size=(5, 2)), rng.normal(size=(2, 5, 3)), np.zeros((0, 3)), good[:4]):
        with pytest.raises(congrust.Error):
            aligner.align(good, bad)


def test_invalid_settings_raise_error():
    with pytest.raises(congrust.Error):
        congrust.IterativeAlign(max_iter=0)


def test_errors_are_value_errors():
    assert issubclass(congrust.Error, ValueError)


def test_bool_and_oversized_numbers_are_rejected(rng):
    x = random_cluster(rng, 5)
    aligner = congrust.IterativeAlign()
    with pytest.raises(congrust.Error):
        aligner.align_many(x, x[None], True)
    with pytest.raises(congrust.Error):
        aligner.pairwise(x[None], None, 2**70)
    with pytest.raises(congrust.Error):
        congrust.SphericalAlign(True)
    with pytest.raises(congrust.Error):
        congrust.SphericalAlign(lmax=True)
    with pytest.raises(congrust.Error):
        congrust.FrameAlign(cutoff_factor=True)


def test_iterative_settings_are_read_only():
    aligner = congrust.IterativeAlign(invert=False, max_iter=7)
    with pytest.raises(AttributeError):
        aligner.max_iter = 3  # type: ignore[misc]
    clone = pickle.loads(pickle.dumps(aligner))
    assert (clone.invert, clone.max_iter) == (False, 7)


def test_input_layouts_give_identical_results(rng):
    n = 12
    base32 = random_cluster(rng, n).astype(np.float32)
    reference = random_cluster(rng, n).astype(np.float32).astype(np.float64)
    target = base32.astype(np.float64)
    big = rng.normal(size=(2 * n, 3))
    big[::2] = target
    layouts = [
        target,
        base32,
        np.asfortranarray(target),
        big[::2],
        target.tolist(),
    ]
    aligner = congrust.IterativeAlign()
    results = [aligner.align(reference, layout) for layout in layouts]
    for r in results[1:]:
        assert r.distance == results[0].distance
        np.testing.assert_array_equal(r.permutation, results[0].permutation)


def test_out_of_range_coordinates_raise_error(rng):
    points = random_cluster(rng, 6) * 1e160
    with pytest.raises(congrust.Error, match="too large"):
        congrust.kabsch(points, points)


@pytest.mark.parametrize(
    "make",
    [
        lambda: congrust.IterativeAlign(),
        lambda: congrust.SphericalAlign(scale=1.0, lmax=8),
        lambda: congrust.FrameAlign(),
    ],
)
@pytest.mark.parametrize("n", [5, 20, 33])
def test_align_and_align_many_agree_for_any_label_order(make, n, rng):
    aligner = make()
    for first, second in (("e", "o"), ("o", "e")):
        labels = [first if i % 2 == 0 else second for i in range(n)]
        for _ in range(20):
            reference = congrust.Structure(random_cluster(rng, n), labels)
            target = congrust.Structure(random_cluster(rng, n), labels)
            single = aligner.align(reference, target)
            row = aligner.align_many(reference, [target])[0]
            assert single.distance == row.distance
            np.testing.assert_array_equal(single.rotation, row.rotation)
            np.testing.assert_array_equal(single.translation, row.translation)
            np.testing.assert_array_equal(single.permutation, row.permutation)


def _mirrored(rng, n=12):
    reference = random_cluster(rng, n)
    return reference, -reference


@pytest.mark.parametrize("make", [
    congrust.IterativeAlign, lambda: congrust.SphericalAlign(lmax=6), congrust.FrameAlign,
    congrust.BranchBoundAlign,
])
def test_default_never_inverts(make, rng):
    reference, target = _mirrored(rng)
    assert make().align(reference, target).inverted is False
    assert make().align_many(reference, [target]).inverted[0] == False  # noqa: E712


def test_periodic_and_motif_defaults_never_invert(rng):
    cell = np.array([8.0, 8.0, 8.0])
    reference = rng.uniform(0.0, 8.0, size=(10, 3))
    mirrored = np.mod(-reference, cell)
    a = congrust.Structure(reference, cell=cell)
    b = congrust.Structure(mirrored, cell=cell)
    assert congrust.PeriodicAlign().invert is False
    assert congrust.PeriodicAlign(symmetries=True).align(a, b).inverted is False
    motif = random_cluster(rng, 5)
    target = np.concatenate([-motif, random_cluster(rng, 4) + 20.0])
    assert congrust.MotifSearch().align(motif, target).inverted is False


def test_top_level_default_method(rng):
    reference = random_cluster(rng, 12)
    target = reference[rng.permutation(12)]
    result = congrust.align(reference, target)
    assert result.method in ("SphericalAlign", "FrameAlign")
    assert result.distance < 1e-8
    batch = congrust.align_many(reference, [target, target])
    assert batch.distance.shape == (2,) and (batch.distance < 1e-8).all()
    assert congrust.pairwise([reference, target]).distance.shape == (2, 2)
    stack = np.stack([reference, target])
    assert congrust.pairwise(stack, stack).distance.shape == (2, 2)
    assert congrust.pairwise([reference], stack).distance.shape == (1, 2)
    assert congrust.align(reference, target, method=congrust.IterativeAlign()).method == "IterativeAlign"
    cell = [9.0, 9.0, 9.0]
    positions = rng.uniform(0.0, 9.0, size=(10, 3))
    periodic = congrust.align(
        congrust.Structure(positions, cell=cell), congrust.Structure(positions[::-1], cell=cell)
    )
    assert periodic.periodic and periodic.method == "PeriodicAlign"
    with pytest.raises(congrust.Error):
        congrust.align(reference, target, method="spherical")  # type: ignore[arg-type]


def test_weights_reach_the_aligner(rng):
    labels = [0] * 6 + [1] * 6
    reference = random_cluster(rng, 12)
    target = random_cluster(rng, 12)
    plain = congrust.IterativeAlign().align(
        congrust.Structure(reference, labels), congrust.Structure(target, labels)
    )
    heavy = np.array([1.0] * 6 + [9.0] * 6)
    weighted = congrust.IterativeAlign().align(
        congrust.Structure(reference, labels, weights=heavy),
        congrust.Structure(target, labels, weights=heavy),
    )
    unit = congrust.IterativeAlign().align(
        congrust.Structure(reference, labels, weights=np.ones(12)),
        congrust.Structure(target, labels, weights=np.ones(12)),
    )
    assert unit.distance == pytest.approx(plain.distance)
    assert weighted.distance != pytest.approx(plain.distance)


@pytest.mark.parametrize("value", ["false", 1, None])
def test_boolean_options_reject_non_bool(value):
    with pytest.raises(congrust.Error, match="invert"):
        congrust.IterativeAlign(invert=value)
    with pytest.raises(congrust.Error, match="strict"):
        congrust.FrameAlign(strict=value)
    with pytest.raises(congrust.Error, match="inverted"):
        congrust.kabsch(np.eye(3), np.eye(3), inverted=value)
    with pytest.raises(congrust.Error, match="distances_only"):
        congrust.IterativeAlign().align_many(np.eye(3), [np.eye(3)], distances_only=value)
    assert congrust.IterativeAlign(invert=np.True_).invert is True  # type: ignore[arg-type]


def test_kabsch_rejects_labels_that_disagree(rng):
    points = random_cluster(rng, 4)
    labelled = congrust.Structure(points, ["A", "B", "A", "B"])
    swapped = congrust.Structure(points, ["B", "A", "A", "B"])
    with pytest.raises(congrust.Error, match="labels"):
        congrust.kabsch(labelled, swapped)
    with pytest.raises(congrust.Error, match="labels"):
        congrust.kabsch(labelled, congrust.Structure(points, [0, 1, 0, 1]))
    with pytest.raises(congrust.Error, match="shape"):
        congrust.kabsch(labelled, congrust.Structure(points[:3], ["A", "B", "A"]))
    assert congrust.kabsch(labelled, congrust.Structure(points, ["A", "B", "A", "B"])).distance < 1e-9
    assert congrust.kabsch(labelled, points).distance < 1e-9


def test_aligners_have_a_repr():
    assert repr(congrust.IterativeAlign(max_iter=7)) == "IterativeAlign(invert=False, max_iter=7)"
    assert repr(congrust.PeriodicAlign(symmetries=True, invert=True)).startswith(
        "PeriodicAlign(method='fourier', scale=None, symmetries=True, invert=True"
    )
    assert repr(congrust.MotifSearch(k_ref=3)) == (
        "MotifSearch(invert=False, k_ref=3, cutoff_factor=1.5, n_frames=8, n_per_centre=8, "
        "max_iter=50, strict=False, centres=None)"
    )
    assert repr(congrust.CommonSearch(0.5)).startswith(
        "CommonSearch(tolerance=0.5, method='frames', invert=False"
    )
    best = congrust.BestOf([congrust.IterativeAlign(), congrust.FrameAlign(strict=True)])
    assert repr(best) == (
        "BestOf([IterativeAlign(invert=False, max_iter=50), FrameAlign(invert=False, k_ref=4, "
        "cutoff_factor=1.2, n_frames=8, max_iter=50, strict=True)])"
    )
