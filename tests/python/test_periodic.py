import copy
import pickle

import numpy as np
import pytest

import congrust

CELL = np.array([8.0, 8.0, 8.0])
N = 32
GROUPS = [list(range(16)), list(range(16, 32))]


def min_image(a, b, cell=CELL):
    d = a - b
    return d - cell * np.round(d / cell)


def make_pair(rng, shift=(0.3, -1.1, 3.9), cell=CELL):
    reference = rng.uniform(0.0, 1.0, size=(N, 3)) * cell
    moved = np.mod(reference - np.asarray(shift), cell)
    order = np.concatenate([rng.permutation(16), 16 + rng.permutation(16)])
    return reference, moved[order]


@pytest.mark.parametrize("method", ["fourier", "branch_bound"])
def test_recovers_translation_and_permutation(rng, method):
    reference, target = make_pair(rng)
    aligner = congrust.PeriodicAlign(CELL, groups=GROUPS, method=method)
    result = aligner.align(reference, target)
    assert result.periodic and result.source in ("translation_peak", "branch_bound")
    assert result.distance < 1e-6
    np.testing.assert_allclose(result.cell, np.diag(CELL))
    moved = result.apply(target)
    assert moved.min() >= 0.0 and moved.max() < CELL.max()
    np.testing.assert_allclose(min_image(moved, reference), 0.0, atol=1e-6)
    np.testing.assert_allclose(aligner.apply(result, target), moved)
    for clone in (pickle.loads(pickle.dumps(result)), copy.deepcopy(result)):
        assert clone.periodic
        np.testing.assert_allclose(clone.apply(target), moved)
    if method == "branch_bound":
        assert result.certified and 0.0 <= result.lower_bound <= result.distance


def test_symmetry_image_needs_symmetries(rng):
    reference, _ = make_pair(rng)
    target = np.mod(np.stack([reference[:, 1], -reference[:, 0], reference[:, 2]], axis=1), CELL)
    off = congrust.PeriodicAlign(CELL, groups=GROUPS).align(reference, target)
    on = congrust.PeriodicAlign(CELL, groups=GROUPS, symmetries=True).align(reference, target)
    assert off.distance > 1.0
    assert on.distance < 1e-6
    np.testing.assert_allclose(min_image(on.apply(target), reference), 0.0, atol=1e-6)


def test_batches_apply_with_the_cell(rng):
    pairs = [make_pair(rng, shift=(s, 1.0, -s)) for s in (0.5, 2.0, 3.7)]
    references = np.stack([p[0] for p in pairs])
    targets = np.stack([p[1] for p in pairs])
    aligner = congrust.PeriodicAlign(CELL, groups=GROUPS)
    one = aligner.one_to_many(references[0], targets[:1])
    assert one.periodic
    np.testing.assert_allclose(min_image(one.apply(targets[:1])[0], references[0]), 0.0, atol=1e-6)
    many = aligner.many_to_many(references, targets)
    for i in range(3):
        np.testing.assert_allclose(
            min_image(many.apply(targets)[i, i], references[i]), 0.0, atol=1e-6
        )
    pairs_result = aligner.all_pairs(targets, threads=2)
    assert pairs_result.periodic and pairs_result.apply(targets).shape == (3, 3, N, 3)
    np.testing.assert_allclose(np.diag(pairs_result.distance), 0.0)


def test_misuse_of_a_periodic_result_is_an_error(rng):
    reference, target = make_pair(rng)
    aligner = congrust.PeriodicAlign(CELL, groups=GROUPS)
    plain = congrust.kabsch(reference, reference)
    assert not plain.periodic
    with pytest.raises(ValueError, match="not a periodic alignment"):
        aligner.apply(plain, target)
    with pytest.raises(ValueError, match="different cell"):
        congrust.PeriodicAlign(2 * CELL, groups=GROUPS).apply(aligner.align(reference, target), target)
    with pytest.raises(ValueError, match="atoms"):
        aligner.align(reference, target).apply(target[:3])


def test_best_of_rules(rng):
    reference, target = make_pair(rng)
    first = congrust.PeriodicAlign(CELL, groups=GROUPS)
    second = congrust.PeriodicAlign(CELL, groups=GROUPS, method="branch_bound")
    result = congrust.BestOf([first, second]).align(reference, target)
    assert result.periodic and result.certified
    np.testing.assert_allclose(min_image(result.apply(target), reference), 0.0, atol=1e-6)
    with pytest.raises(ValueError, match="mix"):
        congrust.BestOf([first, congrust.IterativeAlign(groups=GROUPS)])
    with pytest.raises(ValueError, match="cell"):
        congrust.BestOf([first, congrust.PeriodicAlign(2 * CELL, groups=GROUPS)])


def test_best_of_ignores_a_bound_that_does_not_cover_the_other_members(rng):
    reference, target = make_pair(rng)
    bounded = congrust.PeriodicAlign(CELL, groups=GROUPS, method="branch_bound", symmetries=True,
                                     invert=False)
    mirrored = congrust.PeriodicAlign(CELL, groups=GROUPS, symmetries=True, invert=True)
    assert congrust.BestOf([bounded]).align(reference, target).lower_bound is not None
    assert congrust.BestOf([bounded, mirrored]).align(reference, target).lower_bound is None


def test_pickle_and_validation():
    aligner = congrust.PeriodicAlign(CELL, groups=GROUPS, method="branch_bound", symmetries=True,
                                     scale=0.7, n_peaks=3)
    clone = pickle.loads(pickle.dumps(aligner))
    assert (clone.method, clone.symmetries, clone.scale, clone.n_peaks, clone.rel_tol) == (
        "branch_bound", True, 0.7, 3, 1e-2
    )
    np.testing.assert_allclose(clone.cell, np.diag(CELL))
    with pytest.raises(ValueError, match="orthorhombic"):
        congrust.PeriodicAlign([[8, 0, 0], [3, 8, 0], [0, 0, 8]])
    with pytest.raises(ValueError, match="method"):
        congrust.PeriodicAlign(CELL, method="grid")
