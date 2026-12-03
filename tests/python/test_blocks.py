import itertools

import numpy as np
import pytest

import congrust

from conftest import random_cluster, random_rotation


def brute_force_total(cost):
    n_rows, n_cols = cost.shape
    if n_rows <= n_cols:
        return min(
            sum(cost[i, c] for i, c in enumerate(cols))
            for cols in itertools.permutations(range(n_cols), n_rows)
        )
    return min(
        sum(cost[r, j] for j, r in enumerate(rows))
        for rows in itertools.permutations(range(n_rows), n_cols)
    )


@pytest.mark.parametrize(
    "shape", [(1, 1), (2, 2), (3, 5), (5, 3), (6, 6), (4, 6), (6, 2), (6, 1)]
)
def test_linear_assignment_matches_bruteforce(shape, rng):
    for _ in range(5):
        cost = rng.uniform(-5, 5, size=shape)
        rows, cols = congrust.linear_assignment(cost)
        k = min(shape)
        assert len(rows) == len(cols) == k
        assert len(set(rows)) == k and len(set(cols)) == k
        assert np.all(np.diff(rows) > 0)
        assert cost[rows, cols].sum() == pytest.approx(brute_force_total(cost))


def test_linear_assignment_rejects_bad_cost():
    with pytest.raises(ValueError):
        congrust.linear_assignment(np.array([[1.0, np.nan], [2.0, 3.0]]))
    with pytest.raises(ValueError):
        congrust.linear_assignment(np.ones(4))
    with pytest.raises(ValueError):
        congrust.linear_assignment(np.array([[1e308, -1e308], [-1e308, 1e308]]))
    with pytest.raises(ValueError):
        congrust.linear_assignment([[object()]])


def test_kabsch_inverted(rng):
    reference = random_cluster(rng, 15)
    target = -(reference @ random_rotation(rng).T) + np.array([1.0, 2.0, 3.0])
    plain = congrust.kabsch(reference, target)
    flipped = congrust.kabsch(reference, target, inverted=True)
    assert not plain.inverted and plain.distance > 1e-3
    assert flipped.inverted and flipped.distance < 1e-8
    np.testing.assert_array_equal(flipped.permutation, np.arange(15))
    np.testing.assert_allclose(flipped.apply(target), reference, atol=1e-8)


def test_kabsch_rejects_mismatched_shapes(rng):
    with pytest.raises(ValueError):
        congrust.kabsch(random_cluster(rng, 4), random_cluster(rng, 5))


def test_groups_from_labels():
    groups = congrust.groups_from_labels(["O", "C", "O", "H", "C"])
    assert [g.tolist() for g in groups] == [[0, 2], [1, 4], [3]]
    assert all(g.dtype == np.int64 for g in groups)
    with pytest.raises(ValueError):
        congrust.groups_from_labels("OH2")


def test_ase_helpers():
    ase = pytest.importorskip("ase")
    from congrust import ase as cg_ase

    water = ase.Atoms("OH2", positions=[[0, 0, 0], [0.76, 0.59, 0], [-0.76, 0.59, 0]])
    assert cg_ase.positions(water).shape == (3, 3)
    assert cg_ase.positions([water, water]).shape == (2, 3, 3)
    assert [g.tolist() for g in cg_ase.groups_by_element(water)] == [[0], [1, 2]]
