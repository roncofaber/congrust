import copy
import pickle

import numpy as np
import pytest

import congrust

from conftest import random_cluster, random_rotation

N = 12


def make(**kw):
    return congrust.SphericalAlign(lmax=8, n_peaks=4, **kw)


def test_recovers_rotated_inverted_permuted_copy(rng):
    reference = random_cluster(rng, N)
    q = rng.permutation(N)
    moved = (-(reference @ random_rotation(rng).T) + np.array([1.0, -2.0, 3.0]))[q]
    result = make(invert=True).align(reference, moved)
    assert result.distance < 1e-8
    assert result.inverted
    np.testing.assert_allclose(result.apply(moved), reference, atol=1e-8)


def test_batch_shapes_and_distances_only(rng):
    references = np.stack([random_cluster(rng, N) for _ in range(2)])
    targets = np.stack([random_cluster(rng, N) for _ in range(3)])
    method = make()
    full = method.many_to_many(references, targets)
    assert full.distance.shape == (2, 3)
    assert full.rotation.shape == (2, 3, 3, 3)
    assert full.permutation.shape == (2, 3, N)
    only = method.many_to_many(references, targets, distances_only=True)
    assert only.rotation is None
    np.testing.assert_array_equal(only.distance, full.distance)
    assert method.one_to_many(references[0], targets).distance.shape == (3,)
    assert method.all_pairs(targets).distance.shape == (3, 3)


def test_thread_count_does_not_change_results(rng):
    structures = np.stack([random_cluster(rng, N) for _ in range(5)])
    method = make()
    one = method.all_pairs(structures, threads=1)
    four = method.all_pairs(structures, threads=4)
    for name in ("distance", "rotation", "translation", "inverted", "permutation"):
        np.testing.assert_array_equal(getattr(one, name), getattr(four, name))


def test_explicit_groups_and_atom_counts(rng):
    reference = random_cluster(rng, N)
    groups = [list(range(6)), list(range(6, N))]
    method = make(groups=groups)
    assert method.align(reference, reference).distance < 1e-8
    with pytest.raises(ValueError):
        method.align(reference[:8], reference[:8])
    free = make()
    assert free.align(reference[:8], reference[:8]).distance < 1e-8
    assert free.align(reference, reference).distance < 1e-8


@pytest.mark.parametrize("kw", [{"scale": 0}, {"lmax": 65}, {"n_peaks": 0}])
def test_invalid_settings(kw):
    with pytest.raises(ValueError):
        congrust.SphericalAlign(**kw)


def test_settings_are_read_only():
    method = make()
    assert method.scale == 0.8 and method.lmax == 8 and method.n_peaks == 4
    with pytest.raises(AttributeError):
        method.scale = 1.0


def test_n_refine_peaks_setting(rng):
    reference = random_cluster(rng, N)
    moved = reference @ random_rotation(rng).T
    off = make(n_refine_peaks=0).align(reference, moved).distance
    on = make().align(reference, moved).distance
    assert off < 1e-8 and abs(on - off) < 1e-8
    assert make().n_refine_peaks == 1
    with pytest.raises(ValueError):
        congrust.SphericalAlign(n_peaks=10, n_refine_peaks=11)


def test_pickle_and_deepcopy_keep_settings_and_results(rng):
    reference = random_cluster(rng, N)
    moved = reference[rng.permutation(N)] @ random_rotation(rng).T
    groups = [list(range(6)), list(range(6, N))]
    for method in (make(), make(groups=groups, n_refine_peaks=0, invert=False)):
        expected = method.align(reference, moved)
        for clone in (pickle.loads(pickle.dumps(method)), copy.deepcopy(method)):
            assert (clone.scale, clone.lmax, clone.groups, clone.invert) == (
                method.scale, method.lmax, method.groups, method.invert)
            assert (clone.n_peaks, clone.n_refine_peaks, clone.max_iter) == (
                method.n_peaks, method.n_refine_peaks, method.max_iter)
            got = clone.align(reference, moved)
            assert got.distance == expected.distance
            np.testing.assert_array_equal(got.rotation, expected.rotation)
            np.testing.assert_array_equal(got.permutation, expected.permutation)


def test_integer_settings_beyond_the_native_range_are_value_errors():
    for kw in ({"lmax": 2**70}, {"n_peaks": 2**70}, {"max_iter": 2**70}):
        with pytest.raises(ValueError):
            congrust.SphericalAlign(**kw)


def test_peak_and_iteration_counts_must_be_positive():
    for kw in ({"n_peaks": 0}, {"max_iter": 0}):
        with pytest.raises(ValueError, match="at least 1"):
            congrust.SphericalAlign(**kw)
