import copy
import pickle

import numpy as np
import pytest

import congrust

from conftest import random_cluster, random_rotation

N = 14
GROUPS = [list(range(6)), list(range(6, N))]


def make(**kw):
    return congrust.HarmonicAlign(lmax=8, n_peaks=4, **kw)


def spherical(**kw):
    return congrust.SphericalAlign(lmax=8, n_peaks=4, **kw)


def noisy_pair(rng):
    reference = random_cluster(rng, N)
    q = np.concatenate([rng.permutation(6), 6 + rng.permutation(N - 6)])
    moved = reference @ random_rotation(rng).T + rng.normal(scale=0.05, size=(N, 3))
    return reference, moved[q]


def test_distances_match_spherical_on_seeded_pairs():
    rng = np.random.default_rng(2024)
    harmonic, reference_method = make(groups=GROUPS), spherical(groups=GROUPS)
    for _ in range(50):
        reference, target = noisy_pair(rng)
        got = harmonic.align(reference, target)
        want = reference_method.align(reference, target)
        assert abs(got.distance - want.distance) < 1e-6


def test_recovers_rotated_inverted_permuted_copy(rng):
    reference = random_cluster(rng, N)
    q = rng.permutation(N)
    moved = (-(reference @ random_rotation(rng).T) + np.array([1.0, -2.0, 3.0]))[q]
    result = make().align(reference, moved)
    assert result.distance < 1e-8
    assert result.inverted
    np.testing.assert_allclose(result.apply(moved), reference, atol=1e-8)


def test_thread_count_does_not_change_results(rng):
    structures = np.stack([noisy_pair(rng)[1] for _ in range(5)])
    method = make(groups=GROUPS)
    one = method.all_pairs(structures, threads=1)
    four = method.all_pairs(structures, threads=4)
    for name in ("distance", "rotation", "translation", "inverted", "permutation"):
        np.testing.assert_array_equal(getattr(one, name), getattr(four, name))
    only = method.one_to_many(structures[0], structures, distances_only=True)
    assert only.rotation is None
    assert method.many_to_many(structures[:2], structures[:3]).distance.shape == (2, 3)


def test_settings_pickle_and_copy():
    method = make(groups=GROUPS, scale=1.1, invert=False, n_refine_peaks=2, points_per_sigma=7)
    assert method.points_per_sigma == 7
    assert congrust.HarmonicAlign().points_per_sigma >= 1
    for clone in (pickle.loads(pickle.dumps(method)), copy.deepcopy(method)):
        assert clone.groups == GROUPS
        assert (clone.scale, clone.lmax, clone.invert) == (1.1, 8, False)
        assert (clone.n_peaks, clone.n_refine_peaks, clone.points_per_sigma) == (4, 2, 7)
        assert clone.strict is False


@pytest.mark.parametrize(
    "kw",
    [
        {"scale": 0.0}, {"scale": float("nan")}, {"lmax": 65}, {"n_peaks": 0},
        {"n_refine_peaks": 11}, {"points_per_sigma": 0}, {"points_per_sigma": 10**6},
        {"max_iter": 0},
    ],
)
def test_bad_settings_raise_value_error(kw, rng):
    reference = random_cluster(rng, 5)
    with pytest.raises(ValueError):
        congrust.HarmonicAlign(**{"lmax": 6, **kw}).align(reference, reference)


def test_far_outlier_raises_instead_of_allocating(rng):
    reference = random_cluster(rng, 6)
    reference[0] = [1e9, 0.0, 0.0]
    with pytest.raises(ValueError, match="points_per_sigma|scale|far"):
        make().align(reference, reference)


def test_best_of_member(rng):
    reference, target = noisy_pair(rng)
    best = congrust.BestOf([make(groups=GROUPS), congrust.IterativeAlign()])
    alone = make(groups=GROUPS).align(reference, target)
    assert best.align(reference, target).distance <= alone.distance
    assert congrust.BestOf([make()]).align(reference, reference).distance < 1e-8
    pickle.loads(pickle.dumps(best))
    with pytest.raises(ValueError):
        congrust.BestOf([make(groups=GROUPS), spherical(groups=[list(range(N))])])
