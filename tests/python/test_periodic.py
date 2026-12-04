import copy
import pickle

import numpy as np
import pytest

import congrust

CELL = np.array([8.0, 8.0, 8.0])
N = 32
LABELS = [0] * 16 + [1] * 16


def cs(positions, cell=CELL):
    return congrust.Structure(positions, LABELS, cell=cell)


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
    aligner = congrust.PeriodicAlign(method=method)
    result = aligner.align(cs(reference), cs(target))
    assert result.periodic and result.source in ("translation_peak", "branch_bound")
    assert result.distance < 1e-6
    np.testing.assert_allclose(result.cell, np.diag(CELL))
    moved = result.apply(target)
    assert moved.min() >= 0.0 and moved.max() < CELL.max()
    np.testing.assert_allclose(min_image(moved, reference), 0.0, atol=1e-6)
    for clone in (pickle.loads(pickle.dumps(result)), copy.deepcopy(result)):
        assert clone.periodic
        np.testing.assert_allclose(clone.apply(target), moved)
    if method == "branch_bound":
        assert result.certified and 0.0 <= result.lower_bound <= result.distance


def test_triclinic_cell_is_rejected():
    tri = np.array([[8.0, 0.0, 0.0], [2.0, 8.0, 0.0], [1.0, 1.0, 8.0]])
    pos = np.random.default_rng(0).uniform(0.0, 8.0, size=(N, 3))
    with pytest.raises(congrust.Error, match="orthorhombic"):
        congrust.PeriodicAlign().align(cs(pos, tri), cs(pos, tri))


def test_symmetry_image_needs_symmetries(rng):
    reference, _ = make_pair(rng)
    target = np.mod(np.stack([reference[:, 1], -reference[:, 0], reference[:, 2]], axis=1), CELL)
    off = congrust.PeriodicAlign().align(cs(reference), cs(target))
    on = congrust.PeriodicAlign(symmetries=True).align(cs(reference), cs(target))
    assert off.distance > 1.0
    assert on.distance < 1e-6
    np.testing.assert_allclose(min_image(on.apply(target), reference), 0.0, atol=1e-6)


def test_batches_apply_with_the_cell(rng):
    pairs = [make_pair(rng, shift=(s, 1.0, -s)) for s in (0.5, 2.0, 3.7)]
    references = np.stack([p[0] for p in pairs])
    targets = np.stack([p[1] for p in pairs])
    aligner = congrust.PeriodicAlign()
    ref_s = [cs(r) for r in references]
    tgt_s = [cs(t) for t in targets]
    one = aligner.align_many(ref_s[0], tgt_s[:1])
    assert one.periodic
    np.testing.assert_allclose(min_image(one.apply(targets[:1])[0], references[0]), 0.0, atol=1e-6)
    many = aligner.pairwise(ref_s, tgt_s)
    for i in range(3):
        np.testing.assert_allclose(
            min_image(many.apply(targets)[i, i], references[i]), 0.0, atol=1e-6
        )
    pairs_result = aligner.pairwise(tgt_s, threads=2)
    assert pairs_result.periodic and pairs_result.apply(targets).shape == (3, 3, N, 3)
    np.testing.assert_allclose(np.diag(pairs_result.distance), 0.0)


def test_misuse_of_a_periodic_result_is_an_error(rng):
    reference, target = make_pair(rng)
    aligner = congrust.PeriodicAlign()
    result = aligner.align(cs(reference), cs(target))
    with pytest.raises(congrust.Error, match="cell"):
        result.apply(congrust.Structure(target, LABELS, cell=2 * CELL))
    with pytest.raises(congrust.Error, match="atoms"):
        result.apply(target[:3])
    with pytest.raises(congrust.Error, match="cell"):
        aligner.align(cs(reference), cs(target, 2 * CELL))
    with pytest.raises(congrust.Error):
        aligner.align(congrust.Structure(reference, LABELS), congrust.Structure(target, LABELS))


def test_default_method_names_a_periodicity_disagreement(rng):
    reference, target = make_pair(rng)
    plain = congrust.Structure(reference, LABELS)
    for call in (
        lambda: congrust.align(reference, cs(target)),
        lambda: congrust.align_many(reference, [cs(target)]),
        lambda: congrust.pairwise([plain, cs(target)]),
    ):
        with pytest.raises(congrust.Error, match="disagree on periodicity"):
            call()


def test_best_of_rules(rng):
    reference, target = make_pair(rng)
    first = congrust.PeriodicAlign()
    second = congrust.PeriodicAlign(method="branch_bound")
    result = congrust.BestOf([first, second]).align(cs(reference), cs(target))
    assert result.periodic and result.certified
    np.testing.assert_allclose(min_image(result.apply(target), reference), 0.0, atol=1e-6)
    with pytest.raises(congrust.Error, match="mix"):
        congrust.BestOf([first, congrust.IterativeAlign()])


def test_best_of_ignores_a_bound_that_does_not_cover_the_other_members(rng):
    reference, target = make_pair(rng)
    bounded = congrust.PeriodicAlign(method="branch_bound", symmetries=True, invert=False)
    mirrored = congrust.PeriodicAlign(symmetries=True, invert=True)
    a, b = cs(reference), cs(target)
    assert congrust.BestOf([bounded]).align(a, b).lower_bound is not None
    assert congrust.BestOf([bounded, mirrored]).align(a, b).lower_bound is None


def test_pickle_and_validation():
    aligner = congrust.PeriodicAlign(method="branch_bound", symmetries=True, scale=0.7, n_peaks=3)
    clone = pickle.loads(pickle.dumps(aligner))
    assert (clone.method, clone.symmetries, clone.scale, clone.n_peaks, clone.rel_tol) == (
        "branch_bound", True, 0.7, 3, 1e-2
    )
    with pytest.raises(congrust.Error, match="method"):
        congrust.PeriodicAlign(method="grid")
