import pickle

import numpy as np
import pytest

import congrust

from conftest import random_rotation

COMMON = np.array(
    [
        [0.0, 0.0, 0.0],
        [1.6, 0.2, -0.3],
        [-0.4, 1.9, 0.5],
        [0.3, -0.8, 2.1],
        [-1.7, -1.1, -0.6],
    ]
)
SYMBOLS = ["A", "B", "B", "C", "A"]
CELL = np.diag([12.0, 12.5, 13.0])
TOL = 0.3


def far(rng, n, centre, low=6.0, high=9.0):
    out = []
    for _ in range(n):
        v = rng.normal(size=3)
        out.append(centre + v / np.linalg.norm(v) * rng.uniform(low, high))
    return np.array(out).reshape(-1, 3)


def pair(rng, n_extra_a=3, n_extra_b=4, inverted=False):
    """A holds the common part first; B holds it permuted after its extras."""
    sign = -1.0 if inverted else 1.0
    centre = np.array([1.0, -2.0, 3.0])
    a = np.concatenate([COMMON + centre, far(rng, n_extra_a, centre)])
    a_symbols = SYMBOLS + ["A", "B", "C", "A"][:n_extra_a]
    perm = rng.permutation(5)
    moved = sign * COMMON[perm] @ random_rotation(rng).T + np.array([4.0, 5.0, -6.0])
    b = np.concatenate([far(rng, n_extra_b, np.array([4.0, 5.0, -6.0])), moved])
    b_symbols = ["C", "B", "A", "B"][:n_extra_b] + [SYMBOLS[i] for i in perm]
    expected_b = n_extra_b + np.argsort(perm)
    return a, b, a_symbols, b_symbols, expected_b


@pytest.mark.parametrize("method", ["frames", "exact"])
@pytest.mark.parametrize("inverted", [False, True])
def test_planted_common_part(rng, method, inverted):
    a, b, sa, sb, expected_b = pair(rng, inverted=inverted)
    search = congrust.CommonSearch(TOL, method=method)
    result = search.align(a, b, sa, sb)
    assert result.n_matched == 5
    np.testing.assert_array_equal(result.pairs_a, np.arange(5))
    np.testing.assert_array_equal(result.pairs_b, expected_b)
    np.testing.assert_array_equal(result.unmatched_a, np.arange(5, len(a)))
    assert len(result.unmatched_b) == len(b) - 5
    assert result.pairs_a.dtype == np.int64 and result.unmatched_b.dtype == np.int64
    assert result.inverted == inverted
    assert result.rmsd < 1e-8
    assert result.tolerance == TOL
    assert result.images is None
    assert result.source in congrust.SOURCES
    np.testing.assert_allclose(result.apply(b)[result.pairs_b], a[result.pairs_a], atol=1e-8)
    if method == "exact":
        assert result.exact_completed and result.certified and result.upper_bound == 5
    else:
        assert not result.exact_completed and not result.certified
        assert result.upper_bound is None
        assert result.source == "frame"


def test_coordination_change(rng):
    centre = np.array([0.5, 0.5, 0.5])
    extra = np.array([2.5, -2.0, 1.0])
    a = np.concatenate([COMMON + centre, [extra + centre]])
    sa = SYMBOLS + ["C"]
    rot = random_rotation(rng)
    shift = np.array([3.0, -1.0, 2.0])
    b_common = COMMON[:4] @ rot.T + shift
    b_extra = (extra + [1.5, 0.0, 0.0]) @ rot.T + shift
    b = np.concatenate([b_common, [b_extra]])
    sb = SYMBOLS[:4] + ["C"]
    result = congrust.CommonSearch(TOL).align(a, b, sa, sb)
    np.testing.assert_array_equal(result.pairs_a, [0, 1, 2, 3])
    np.testing.assert_array_equal(result.pairs_b, [0, 1, 2, 3])
    np.testing.assert_array_equal(result.unmatched_a, [4, 5])
    np.testing.assert_array_equal(result.unmatched_b, [4])


def test_none_below_min_matched_or_without_shared_labels(rng):
    a, b, sa, sb, _ = pair(rng)
    assert congrust.CommonSearch(TOL, min_matched=6).align(a, b, sa, sb) is None
    assert congrust.CommonSearch(TOL).align(a, b, ["X"] * len(a), ["Y"] * len(b)) is None
    found = congrust.CommonSearch(TOL, min_matched=6).one_to_many(a, [b, a], sa, [sb, sa])
    assert found[0] is None and found[1].n_matched == len(a)


def test_periodic_common_part_across_boundary(rng):
    centre = np.array([0.2, 0.1, 12.8])
    a = COMMON.copy()
    b = (COMMON @ random_rotation(rng).T + centre) % np.diag(CELL)
    result = congrust.CommonSearch(TOL).align(a, b, SYMBOLS, SYMBOLS, cell=CELL)
    assert result.n_matched == 5 and result.rmsd < 1e-8
    assert result.images.shape == (5, 3) and np.abs(result.images).max() > 0
    assert result.periodic == "b"
    sign = -1.0 if result.inverted else 1.0
    unwrapped = b[result.pairs_b] + result.images @ CELL
    moved = sign * (unwrapped - result.matched_centroid) @ result.rotation.T + result.translation
    np.testing.assert_allclose(moved, a[result.pairs_a], atol=1e-8)
    with pytest.raises(ValueError, match="periodic"):
        result.apply(b)
    with pytest.raises(ValueError, match="cell"):
        congrust.CommonSearch(TOL, method="exact").align(a, b, SYMBOLS, SYMBOLS, cell=CELL)


def test_periodic_larger_first_names_a_and_applies_to_the_cluster(rng):
    centre = np.array([0.2, 0.1, 12.8])
    cluster = COMMON.copy()
    wrapped = (COMMON @ random_rotation(rng).T + centre) % np.diag(CELL)
    big = np.vstack([wrapped, [[6.0, 6.0, 6.0], [3.0, 9.0, 5.0]]])
    big_symbols = [*SYMBOLS, "X", "X"]
    result = congrust.CommonSearch(TOL).align(big, cluster, big_symbols, SYMBOLS, cell=CELL)
    assert result.n_matched == 5 and result.periodic == "a"
    assert result.images.shape == (5, 3) and np.abs(result.images).max() > 0
    sign = -1.0 if result.inverted else 1.0
    unwrapped = big[result.pairs_a] + result.images @ CELL
    moved = sign * (cluster[result.pairs_b] - result.matched_centroid) @ result.rotation.T
    np.testing.assert_allclose(moved + result.translation, unwrapped, atol=1e-8)
    np.testing.assert_allclose(result.apply(cluster)[result.pairs_b], unwrapped, atol=1e-8)
    assert congrust.CommonSearch(TOL).align(cluster, cluster, SYMBOLS, SYMBOLS).periodic is None


def test_one_to_many_ragged_and_thread_independent(rng):
    a, _, sa, _, _ = pair(rng)
    structures, labels = [], []
    for n_extra in (0, 3, 6, 1):
        _, b, _, sb, _ = pair(rng, n_extra_b=min(n_extra, 4))
        structures.append(b)
        labels.append(sb)
    structures.append(structures[0][:2])
    labels.append(labels[0][:2])
    search = congrust.CommonSearch(TOL, min_matched=3)
    one = search.one_to_many(a[:5], structures, SYMBOLS, labels, threads=1)
    four = search.one_to_many(a[:5], structures, SYMBOLS, labels, threads=4)
    assert len(one) == 5 and one[-1] is None
    for x, y in zip(one, four):
        if x is None:
            assert y is None
            continue
        assert x.distance == y.distance
        np.testing.assert_array_equal(x.pairs_a, y.pairs_a)
        np.testing.assert_array_equal(x.pairs_b, y.pairs_b)
        assert x.n_matched == 5
    single = search.align(a[:5], structures[1], SYMBOLS, labels[1])
    assert single.distance == one[1].distance
    for threads in (0, 1.5):
        with pytest.raises(ValueError):
            search.one_to_many(a[:5], structures, SYMBOLS, labels, threads=threads)
    with pytest.raises(ValueError):
        search.one_to_many(a[:5], structures, SYMBOLS, labels[:2])


def test_cells_rules(rng):
    structures = np.stack([COMMON @ random_rotation(rng).T + 5.0 for _ in range(3)])
    search = congrust.CommonSearch(TOL)
    with pytest.raises(ValueError, match="cells"):
        search.one_to_many(COMMON, structures, SYMBOLS, [SYMBOLS] * 3, cells=CELL)
    found = search.one_to_many(COMMON, structures, SYMBOLS, [SYMBOLS] * 3, cells=[CELL] * 3)
    diag = search.one_to_many(
        COMMON, structures[:2], SYMBOLS, [SYMBOLS] * 2, cells=[[12, 12.5, 13]] * 2
    )
    assert [r.distance for r in found[:2]] == [r.distance for r in diag]
    with pytest.raises(ValueError, match="cells"):
        search.one_to_many(COMMON, structures, SYMBOLS, [SYMBOLS] * 3, cells=[CELL])


def test_settings_pickle_and_read_only(rng):
    search = congrust.CommonSearch(
        0.25, method="exact", invert=False, k_ref=3, n_frames=5, max_pairs=7, min_matched=4,
        max_iter=9, max_nodes=11, max_expansions=13, strict=True, max_work=17,
    )
    clone = pickle.loads(pickle.dumps(search))
    for s in (search, clone):
        assert (s.tolerance, s.method, s.invert, s.k_ref, s.n_frames, s.max_pairs) == (
            0.25, "exact", False, 3, 5, 7,
        )
        assert (s.min_matched, s.max_iter, s.max_nodes, s.max_expansions, s.max_work, s.strict) == (
            4, 9, 11, 13, 17, True,
        )
    with pytest.raises(AttributeError):
        search.tolerance = 1.0
    defaults = congrust.CommonSearch(1.0)
    assert (defaults.method, defaults.invert, defaults.k_ref, defaults.n_frames) == (
        "frames", True, 4, 16,
    )
    assert (defaults.max_pairs, defaults.min_matched, defaults.max_iter) == (64, 3, 50)
    assert (defaults.max_nodes, defaults.max_expansions, defaults.strict) == (4000, 1_000_000, False)
    assert defaults.max_work is None
    assert congrust.CommonSearch(1.0, max_work=1e11).max_work == 100_000_000_000

    a, b, sa, sb, _ = pair(rng)
    result = congrust.CommonSearch(TOL).align(a, b, sa, sb)
    assert result.search_complete
    again = pickle.loads(pickle.dumps(result))
    assert again.distance == result.distance and again.source == result.source
    assert again.search_complete
    old = congrust.CommonAlignment.__new__(congrust.CommonAlignment)
    old.__setstate__(result.__getstate__()[:-1])
    assert old.search_complete
    np.testing.assert_array_equal(again.pairs_b, result.pairs_b)


def test_validation_errors(rng):
    with pytest.raises(TypeError):
        congrust.CommonSearch()
    for bad in (0.0, -1.0, float("nan"), float("inf"), "x", None):
        with pytest.raises(ValueError, match="tolerance"):
            congrust.CommonSearch(bad)
    for bad in ({"method": "bogus"}, {"min_matched": 0}, {"k_ref": 1}, {"n_frames": 0},
                {"max_pairs": 0}, {"max_iter": 0}, {"max_nodes": 0}, {"max_expansions": 0},
                {"max_work": 0}, {"max_work": 1.5}, {"max_work": float("nan")},
                {"max_work": float("inf")}):
        with pytest.raises(ValueError):
            congrust.CommonSearch(1.0, **bad)
    a, b, sa, sb, _ = pair(rng)
    search = congrust.CommonSearch(TOL)
    with pytest.raises(ValueError, match="both"):
        search.align(a, b, sa, None)
    with pytest.raises(ValueError, match="single string"):
        search.align(a, b, "ABC", sb)
    with pytest.raises(ValueError, match="labels"):
        search.align(a, b, sa[:-1], sb)
    with pytest.raises(ValueError, match="shape"):
        search.align(a[:, :2], b, sa, sb)
    with pytest.raises(ValueError):
        search.align(np.full((3, 3), np.nan), b[:3], ["A"] * 3, ["A"] * 3)


def test_work_limit_flags_result_or_raises_in_strict(rng):
    a, b, sa, sb, _ = pair(rng)
    result = congrust.CommonSearch(TOL, max_work=1).align(a, b, sa, sb)
    assert result is not None and not result.search_complete
    moved = result.apply(b)
    assert np.all(np.linalg.norm(moved[result.pairs_b] - a[result.pairs_a], axis=1) <= TOL)
    with pytest.raises(ValueError, match="max_work"):
        congrust.CommonSearch(TOL, max_work=1, strict=True).align(a, b, sa, sb)
    assert congrust.CommonSearch(TOL).align(a, b, sa, sb).search_complete


def test_clique_source_is_listed():
    assert congrust.SOURCES[7] == "clique"
