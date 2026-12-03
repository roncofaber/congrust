import numpy as np
import pytest

import congrust

from conftest import random_cluster

HALVES = [list(range(15)), list(range(15, 30))]


def test_recovers_rotated_permuted_copy(scrambled_pair):
    reference, target, q = scrambled_pair
    result = congrust.IterativeAlign(groups=HALVES).align(reference, target)
    assert result.distance < 1e-8
    assert not result.inverted
    np.testing.assert_array_equal(result.permutation, np.argsort(q))
    np.testing.assert_allclose(result.apply(target), reference, atol=1e-8)
    assert result.rotation.shape == (3, 3)
    assert result.translation.shape == (3,)
    assert result.permutation.dtype == np.int32


def test_apply_reproduces_distance(rng):
    aligner = congrust.IterativeAlign(groups=[list(range(10)), list(range(10, 20))])
    reference, target = random_cluster(rng, 20), random_cluster(rng, 20)
    result = aligner.align(reference, target)
    direct = np.linalg.norm(result.apply(target) - reference)
    assert abs(direct - result.distance) < 1e-9
    assert result.rmsd == pytest.approx(result.distance / np.sqrt(20))
    deviation = np.linalg.norm(result.apply(target) - reference, axis=1)
    assert result.max_deviation == pytest.approx(deviation.max(), abs=1e-12)


@pytest.mark.parametrize(
    "groups",
    [[[0, 1], [1, 2]], [[0, 1]], [[0, 1, 2], []], [[0, 1, 5]], [[0, 1, -1]], [[0.5, 1, 2]]],
)
def test_invalid_groups_raise_value_error(groups, rng):
    structure = random_cluster(rng, 3)
    with pytest.raises(ValueError):
        congrust.IterativeAlign(groups=groups).align(structure, structure)


def test_groups_smaller_than_structure_raise(rng):
    structure = random_cluster(rng, 4)
    with pytest.raises(ValueError):
        congrust.IterativeAlign(groups=[[0, 1, 2]]).align(structure, structure)


def test_nan_raises_value_error(rng):
    good = random_cluster(rng, 5)
    bad = good.copy()
    bad[2, 1] = np.nan
    aligner = congrust.IterativeAlign()
    with pytest.raises(ValueError):
        aligner.align(good, bad)
    with pytest.raises(ValueError):
        aligner.align(bad, good)


def test_wrong_shape_raises_value_error(rng):
    aligner = congrust.IterativeAlign()
    good = random_cluster(rng, 5)
    for bad in (rng.normal(size=(5, 2)), rng.normal(size=(2, 5, 3)), np.zeros((0, 3)), good[:4]):
        with pytest.raises(ValueError):
            aligner.align(good, bad)


def test_invalid_settings_raise_value_error():
    with pytest.raises(ValueError):
        congrust.IterativeAlign(max_iter=0)


def test_bool_and_oversized_numbers_are_rejected(rng):
    x = random_cluster(rng, 5)
    aligner = congrust.IterativeAlign()
    with pytest.raises(ValueError):
        aligner.one_to_many(x, x[None], True)
    with pytest.raises(ValueError):
        aligner.all_pairs(x[None], 2**70)
    with pytest.raises(ValueError):
        congrust.SphericalAlign(True)
    with pytest.raises(ValueError):
        congrust.SphericalAlign(lmax=True)
    with pytest.raises(ValueError):
        congrust.FrameAlign(cutoff_factor=True)


@pytest.mark.parametrize("groups", [[], [[]], [[0, 0]], [[1]], 42, "01"])
@pytest.mark.parametrize(
    "make",
    [
        lambda g: congrust.IterativeAlign(groups=g),
        lambda g: congrust.SphericalAlign(lmax=2, groups=g),
        lambda g: congrust.FrameAlign(groups=g),
    ],
)
def test_groups_are_checked_at_construction(make, groups):
    with pytest.raises(ValueError):
        make(groups)


def test_iterative_settings_are_read_only():
    import pickle

    aligner = congrust.IterativeAlign(groups=[[0, 1], [2]], invert=False, max_iter=7)
    with pytest.raises(AttributeError):
        aligner.max_iter = 3
    clone = pickle.loads(pickle.dumps(aligner))
    assert (clone.groups, clone.invert, clone.max_iter) == ([[0, 1], [2]], False, 7)
    aligner.groups[0].append(9)
    aligner.groups.clear()
    assert aligner.groups == [[0, 1], [2]]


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


def test_out_of_range_coordinates_raise_value_error(rng):
    points = random_cluster(rng, 6) * 1e160
    with pytest.raises(ValueError, match="too large"):
        congrust.kabsch(points, points)


@pytest.mark.parametrize(
    "make",
    [
        lambda g: congrust.IterativeAlign(groups=g),
        lambda g: congrust.SphericalAlign(scale=1.0, lmax=8, groups=g),
        lambda g: congrust.FrameAlign(groups=g),
    ],
)
@pytest.mark.parametrize("n", [5, 20, 33])
def test_align_keeps_the_callers_group_order(make, n, rng):
    odd, even = list(range(1, n, 2)), list(range(0, n, 2))
    for groups in ([odd, even], [even[::-1], odd]):
        aligner = make(groups)
        for _ in range(40):
            reference, target = random_cluster(rng, n), random_cluster(rng, n)
            single = aligner.align(reference, target)
            row = aligner.one_to_many(reference, target[None])
            assert single.distance == row.distance[0]
            np.testing.assert_array_equal(single.rotation, row.rotation[0])
            np.testing.assert_array_equal(single.translation, row.translation[0])
            np.testing.assert_array_equal(single.permutation, row.permutation[0])
