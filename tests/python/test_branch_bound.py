import pickle

import numpy as np
import pytest

import congrust
from conftest import present, random_cluster, random_rotation

N = 12


def scrambled(rng, reference, groups):
    moved = reference @ random_rotation(rng).T + np.array([4.0, -2.0, 7.0])
    order = np.concatenate([rng.permutation(g) for g in groups])
    return moved[order]


def two_groups(positions):
    n = len(positions)
    return congrust.Structure(positions, [0] * (n // 2) + [1] * (n - n // 2))


def test_source_code_eight():
    assert congrust.SOURCES[8] == "branch_bound"


def test_exact_copy_is_certified(rng):
    reference = random_cluster(rng, N)
    target = scrambled(rng, reference, [np.arange(6), np.arange(6, 12)])
    method = congrust.BranchBoundAlign()
    result = method.align(two_groups(reference), two_groups(target))
    assert result.certified is True
    assert result.distance < 1e-6
    assert 0.0 <= present(result.lower_bound) <= result.distance
    np.testing.assert_allclose(result.apply(target), reference, atol=1e-6)


def test_budget_exhaustion_is_visible(rng):
    reference = random_cluster(rng, N)
    target = random_cluster(rng, N)
    method = congrust.BranchBoundAlign(max_cubes=3)
    reference, target = two_groups(reference), two_groups(target)
    result = method.align(reference, target)
    assert result.certified is False
    assert present(result.lower_bound) < result.distance
    with pytest.raises(congrust.Error, match="max_cubes"):
        congrust.BranchBoundAlign(max_cubes=3, strict=True).align(
            reference, target
        )


def test_best_of_keeps_certificate_when_heuristic_member_wins(rng):
    reference = random_cluster(rng, N)
    target = scrambled(rng, reference, [np.arange(N)])
    best = congrust.BestOf([congrust.SphericalAlign(lmax=8), congrust.BranchBoundAlign()])
    result = best.align(reference, target)
    assert result.source != "branch_bound"
    assert result.certified is True
    assert result.lower_bound is not None
    batch = best.align_many(reference, target[None])
    assert batch.certified.all()
    assert np.isfinite(batch.lower_bound).all()


def test_methods_without_bounds(rng):
    reference = random_cluster(rng, N)
    targets = np.stack([random_cluster(rng, N) for _ in range(3)])
    for method in (congrust.IterativeAlign(), congrust.BestOf([congrust.IterativeAlign()])):
        assert method.align(reference, targets[0]).lower_bound is None
        assert method.align(reference, targets[0]).certified is False
        batch = method.align_many(reference, targets)
        assert np.isnan(batch.lower_bound).all()
        assert not batch.certified.any()
        pairs = method.pairwise(targets)
        assert pairs.certified.diagonal().all()


@pytest.mark.parametrize("distances_only", [False, True])
def test_batch_bounds_and_threads(rng, distances_only):
    structures = np.stack([random_cluster(rng, 8) for _ in range(4)])
    method = congrust.BranchBoundAlign(max_cubes=40)
    one = method.pairwise(structures, threads=1, distances_only=distances_only)
    four = method.pairwise(structures, threads=4, distances_only=distances_only)
    np.testing.assert_array_equal(one.lower_bound, four.lower_bound)
    np.testing.assert_array_equal(one.certified, four.certified)
    np.testing.assert_array_equal(one.distance, four.distance)
    assert (one.lower_bound <= one.distance).all()
    assert one.certified.diagonal().all()
    names = ("principal_axes", "identity", "grid_peak", "grid_peak_refined", "branch_bound")
    allowed = {congrust.SOURCES.index(name) for name in names}
    assert set(np.unique(one.source)) <= allowed


def test_default_tolerances():
    method = congrust.BranchBoundAlign()
    assert (method.abs_tol, method.rel_tol, method.max_cubes) == (1e-6, 1e-2, 200_000)


def test_pickle_and_settings():
    method = congrust.BranchBoundAlign(
        invert=False, abs_tol=1e-4, rel_tol=1e-2, max_cubes=50,
        seed="iterative", max_iter=7, strict=True,
    )
    clone = pickle.loads(pickle.dumps(method))
    for name in ("invert", "abs_tol", "rel_tol", "max_cubes", "seed", "max_iter", "strict"):
        assert getattr(clone, name) == getattr(method, name)
    with pytest.raises(AttributeError):
        method.max_cubes = 1  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"abs_tol": -1.0}, {"rel_tol": float("nan")}, {"abs_tol": "x"}, {"max_cubes": 0},
        {"max_iter": 0}, {"seed": "random"}, {"max_cubes": 1.5},
    ],
)
def test_validation(kwargs):
    with pytest.raises(congrust.Error):
        congrust.BranchBoundAlign(**kwargs)


def test_best_of_with_branch_bound_pickles(rng):
    best = congrust.BestOf([congrust.SphericalAlign(lmax=6), congrust.BranchBoundAlign(max_cubes=77)])
    clone = pickle.loads(pickle.dumps(best))
    assert [type(m) for m in clone.methods] == [congrust.SphericalAlign, congrust.BranchBoundAlign]
    assert clone.methods[1].max_cubes == 77
    reference = random_cluster(rng, 8)
    target = reference @ random_rotation(rng).T
    a, b = best.align(reference, target), clone.align(reference, target)
    assert (a.distance, a.lower_bound, a.certified) == (b.distance, b.lower_bound, b.certified)
    assert clone.align_many(reference, target[None]).certified.all() == a.certified


def test_best_of_ignores_bound_that_misses_mirror_images(rng):
    reference = random_cluster(rng, 8)
    target = -reference
    best = congrust.BestOf(
        [congrust.BranchBoundAlign(invert=False), congrust.SphericalAlign(lmax=6, invert=True)]
    )
    result = best.align(reference, target)
    assert result.distance < 1e-6
    assert result.certified is False
    assert result.lower_bound is None
    batch = best.align_many(reference, target[None])
    assert np.isnan(batch.lower_bound).all()
    assert not batch.certified.any()
    assert np.isnan(best.pairwise(np.stack([reference, target])).lower_bound[0, 1])


def test_weights_are_rejected(rng):
    reference = random_cluster(rng, 6)
    with pytest.raises(congrust.Error, match="weights"):
        congrust.BranchBoundAlign().align(congrust.Structure(reference, weights=np.ones(6)), reference)
