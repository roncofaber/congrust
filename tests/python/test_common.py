import pickle

import numpy as np
import pytest

import congrust
from conftest import present, random_rotation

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


def S(positions, labels=None, cell=None):
    return congrust.Structure(positions, labels, cell=cell)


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


def test_equal_sizes_keep_the_certificate_of_either_role_order():
    a = np.array([[3.97,0.989,1.218],[0.89,3.168,0.707],[1.658,2.848,0.425],[3.636,0.346,1.73],[1.419,3.614,2.672],[2.526,3.929,0.525],[0.785,2.915,2.302]])
    b = np.array([[1.045,-0.431,3.102],[1.192,1.714,4.227],[-2.015,-0.487,3.689],[-2.506,0.284,3.353],[2.904,3.11,2.05],[2.735,1.783,0.756],[1.645,0.122,2.928]])
    labels = ["a"] * len(a)
    search = congrust.CommonSearch(TOL, method="exact", max_expansions=3000, max_nodes=4000)
    result = present(search.align(S(a, labels), S(b, labels)))
    padded = present(search.align(S(np.vstack([a, [[100.0, 100.0, 100.0]]]), [*labels, "x"]), S(b, labels)))
    assert padded.exact_completed
    assert result.exact_completed and result.upper_bound == padded.upper_bound


@pytest.mark.parametrize("method", ["frames", "exact"])
@pytest.mark.parametrize("inverted", [False, True])
def test_planted_common_part(rng, method, inverted):
    a, b, sa, sb, expected_b = pair(rng, inverted=inverted)
    search = congrust.CommonSearch(TOL, method=method, invert=True)
    result = present(search.align(S(a, sa), S(b, sb)))
    assert result.n_matched == 5
    np.testing.assert_array_equal(result.pairs_a, np.arange(5))
    np.testing.assert_array_equal(result.pairs_b, expected_b)
    np.testing.assert_array_equal(result.unmatched_a, np.arange(5, len(a)))
    assert len(result.unmatched_b) == len(b) - 5
    assert result.pairs_a.dtype == np.uint32 and result.unmatched_b.dtype == np.uint32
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
    result = present(congrust.CommonSearch(TOL).align(S(a, sa), S(b, sb)))
    np.testing.assert_array_equal(result.pairs_a, [0, 1, 2, 3])
    np.testing.assert_array_equal(result.pairs_b, [0, 1, 2, 3])
    np.testing.assert_array_equal(result.unmatched_a, [4, 5])
    np.testing.assert_array_equal(result.unmatched_b, [4])


def test_none_below_min_matched_or_without_shared_labels(rng):
    a, b, sa, sb, _ = pair(rng)
    assert congrust.CommonSearch(TOL, min_matched=6).align(S(a, sa), S(b, sb)) is None
    assert congrust.CommonSearch(TOL).align(S(a, ["X"] * len(a)), S(b, ["Y"] * len(b))) is None
    found = congrust.CommonSearch(TOL, min_matched=6).align_many(S(a, sa), [S(b, sb), S(a, sa)])
    assert found[0] is None and present(found[1]).n_matched == len(a)


def test_periodic_common_part_across_boundary(rng):
    centre = np.array([0.2, 0.1, 12.8])
    a = COMMON.copy()
    b = (COMMON @ random_rotation(rng).T + centre) % np.diag(CELL)
    result = present(congrust.CommonSearch(TOL).align(S(a, SYMBOLS, CELL), S(b, SYMBOLS, CELL)))
    assert result.n_matched == 5 and result.rmsd < 1e-8
    assert present(result.images).shape == (5, 3) and np.abs(result.images).max() > 0
    assert result.periodic == "b"
    matched_a, matched_b = result.matched_positions(S(a, SYMBOLS, CELL), S(b, SYMBOLS, CELL))
    np.testing.assert_allclose(matched_b, matched_a, atol=1e-8)
    with pytest.raises(congrust.Error, match="periodic"):
        result.apply(b)
    with pytest.raises(congrust.Error, match="cell"):
        congrust.CommonSearch(TOL, method="exact").align(S(a, SYMBOLS, CELL), S(b, SYMBOLS, CELL))


def test_triclinic_common_part_across_boundary(rng):
    tri = np.array([[10.0, 0.0, 0.0], [3.0, 9.0, 0.0], [1.0, 2.0, 8.0]])
    placed = COMMON @ random_rotation(rng).T + np.array([0.3, 0.2, 0.1])
    b = ((placed @ np.linalg.inv(tri)) % 1.0) @ tri
    assert not np.allclose(b, placed)
    result = present(congrust.CommonSearch(TOL).align(S(COMMON, SYMBOLS), S(b, SYMBOLS, tri)))
    assert result.n_matched == 5 and result.rmsd < 1e-9 and result.periodic == "b"
    matched_a, matched_b = result.matched_positions(S(COMMON, SYMBOLS), S(b, SYMBOLS, tri))
    np.testing.assert_allclose(matched_b, matched_a, atol=1e-9)


def test_periodic_larger_first_names_a_and_applies_to_the_cluster(rng):
    centre = np.array([0.2, 0.1, 12.8])
    cluster = COMMON.copy()
    wrapped = (COMMON @ random_rotation(rng).T + centre) % np.diag(CELL)
    big = np.vstack([wrapped, [[6.0, 6.0, 6.0], [3.0, 9.0, 5.0]]])
    big_symbols = [*SYMBOLS, "X", "X"]
    result = present(congrust.CommonSearch(TOL).align(S(big, big_symbols, CELL), S(cluster, SYMBOLS, CELL)))
    assert result.n_matched == 5 and result.periodic == "a"
    assert present(result.images).shape == (5, 3) and np.abs(result.images).max() > 0
    matched_a, matched_b = result.matched_positions(S(big, big_symbols, CELL), S(cluster, SYMBOLS))
    np.testing.assert_allclose(matched_b, matched_a, atol=1e-8)
    np.testing.assert_allclose(result.apply(cluster)[result.pairs_b], matched_a, atol=1e-8)
    assert present(congrust.CommonSearch(TOL).align(S(cluster, SYMBOLS), S(cluster, SYMBOLS))).periodic is None


def test_align_many_ragged_and_thread_independent(rng):
    a, _, sa, _, _ = pair(rng)
    structures, labels = [], []
    for n_extra in (0, 3, 6, 1):
        _, b, _, sb, _ = pair(rng, n_extra_b=min(n_extra, 4))
        structures.append(b)
        labels.append(sb)
    structures.append(structures[0][:2])
    labels.append(labels[0][:2])
    search = congrust.CommonSearch(TOL, min_matched=3)
    items = [S(s, l) for s, l in zip(structures, labels)]
    one = search.align_many(S(a[:5], SYMBOLS), items, threads=1)
    four = search.align_many(S(a[:5], SYMBOLS), items, threads=4)
    assert len(one) == 5 and one[-1] is None
    for x, y in zip(one, four):
        if x is None:
            assert y is None
            continue
        assert y is not None
        assert x.distance == y.distance
        np.testing.assert_array_equal(x.pairs_a, y.pairs_a)
        np.testing.assert_array_equal(x.pairs_b, y.pairs_b)
        assert x.n_matched == 5
    single = present(search.align(S(a[:5], SYMBOLS), S(structures[1], labels[1])))
    assert single.distance == present(one[1]).distance
    for threads in (0, 1.5):
        with pytest.raises(congrust.Error):
            search.align_many(S(a[:5], SYMBOLS), items, threads=threads)  # type: ignore[arg-type]
    with pytest.raises(congrust.Error, match="structure 1"):
        search.align_many(S(a[:5], SYMBOLS), [items[0], S(structures[1])])


def test_cells_go_with_each_structure(rng):
    structures = [COMMON @ random_rotation(rng).T + 5.0 for _ in range(3)]
    search = congrust.CommonSearch(TOL)
    found = search.align_many(
        S(COMMON, SYMBOLS, CELL), [S(s, SYMBOLS, CELL) for s in structures]
    )
    diag = search.align_many(
        S(COMMON, SYMBOLS, [12, 12.5, 13]), [S(s, SYMBOLS, [12, 12.5, 13]) for s in structures[:2]]
    )
    assert [present(r).distance for r in found[:2]] == [present(r).distance for r in diag]
    with pytest.raises(congrust.Error, match="structure 1"):
        search.align_many(S(COMMON, SYMBOLS, CELL), [S(structures[0], SYMBOLS, CELL),
                                                      S(structures[1], SYMBOLS, 2 * CELL)])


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
        search.tolerance = 1.0  # type: ignore[misc]
    defaults = congrust.CommonSearch(1.0)
    assert (defaults.method, defaults.invert, defaults.k_ref, defaults.n_frames) == (
        "frames", False, 4, 16,
    )
    assert (defaults.max_pairs, defaults.min_matched, defaults.max_iter) == (64, 3, 50)
    assert (defaults.max_nodes, defaults.max_expansions, defaults.strict) == (4000, 1_000_000, False)
    assert defaults.max_work is None
    assert congrust.CommonSearch(1.0, max_work=1e11).max_work == 100_000_000_000

    a, b, sa, sb, _ = pair(rng)
    result = present(congrust.CommonSearch(TOL).align(S(a, sa), S(b, sb)))
    assert result.search_complete
    again = pickle.loads(pickle.dumps(result))
    assert again.distance == result.distance and again.source == result.source
    assert again.search_complete
    np.testing.assert_array_equal(again.pairs_b, result.pairs_b)


def test_validation_errors(rng):
    with pytest.raises(TypeError):
        congrust.CommonSearch()  # type: ignore[call-arg]
    for bad in (0.0, -1.0, float("nan"), float("inf"), "x", None):
        with pytest.raises(congrust.Error, match="tolerance"):
            congrust.CommonSearch(bad)  # type: ignore[arg-type]
    for kw in ({"method": "bogus"}, {"min_matched": 0}, {"k_ref": 1}, {"n_frames": 0},
                {"max_pairs": 0}, {"max_iter": 0}, {"max_nodes": 0}, {"max_expansions": 0},
                {"max_work": 0}, {"max_work": 1.5}, {"max_work": float("nan")},
                {"max_work": float("inf")}):
        with pytest.raises(congrust.Error):
            congrust.CommonSearch(1.0, **kw)  # type: ignore[arg-type]
    a, b, sa, sb, _ = pair(rng)
    search = congrust.CommonSearch(TOL)
    with pytest.raises(congrust.Error, match="has none"):
        search.align(S(a, sa), S(b, None))
    with pytest.raises(congrust.Error, match="label types differ"):
        search.align(S(a, [1] * len(a)), S(b, sb))
    with pytest.raises(congrust.Error, match="single string"):
        search.align(S(a, "ABC"), S(b, sb))
    with pytest.raises(congrust.Error, match="labels"):
        search.align(S(a, sa[:-1]), S(b, sb))
    with pytest.raises(congrust.Error, match="shape"):
        search.align(S(a[:, :2], sa), S(b, sb))
    with pytest.raises(congrust.Error):
        search.align(S(np.full((3, 3), np.nan), ["A"] * 3), S(b[:3], ["A"] * 3))


def test_work_limit_flags_result_or_raises_in_strict(rng):
    a, b, sa, sb, _ = pair(rng)
    result = present(congrust.CommonSearch(TOL, max_work=1).align(S(a, sa), S(b, sb)))
    assert result is not None and not result.search_complete
    moved = result.apply(b)
    assert np.all(np.linalg.norm(moved[result.pairs_b] - a[result.pairs_a], axis=1) <= TOL)
    with pytest.raises(congrust.Error, match="max_work"):
        congrust.CommonSearch(TOL, max_work=1, strict=True).align(S(a, sa), S(b, sb))
    assert present(congrust.CommonSearch(TOL).align(S(a, sa), S(b, sb))).search_complete


def test_clique_source_is_listed():
    assert congrust.SOURCES[7] == "clique"


def test_weights_are_rejected(rng):
    a, b, sa, sb, _ = pair(rng)
    weighted = congrust.Structure(a, sa, weights=np.ones(len(a)))
    with pytest.raises(congrust.Error, match="weights"):
        congrust.CommonSearch(TOL).align(weighted, S(b, sb))


def test_matched_positions_agree_with_the_pairs(rng):
    a, b, sa, sb, _ = pair(rng, inverted=True)
    result = present(congrust.CommonSearch(TOL, invert=True).align(S(a, sa), S(b, sb)))
    matched_a, matched_b = result.matched_positions(S(a, sa), S(b, sb))
    np.testing.assert_allclose(matched_a, a[result.pairs_a])
    np.testing.assert_allclose(matched_b, matched_a, atol=1e-8)
    with pytest.raises(congrust.Error, match="atoms"):
        result.matched_positions(S(a[:3], sa[:3]), S(b, sb))


def test_matched_positions_unwrap_the_periodic_side(rng):
    centre = np.array([0.2, 0.1, 12.8])
    b = (COMMON @ random_rotation(rng).T + centre) % np.diag(CELL)
    result = present(congrust.CommonSearch(TOL).align(S(COMMON, SYMBOLS), S(b, SYMBOLS, CELL)))
    assert result.periodic == "b" and present(result.images).any()
    matched_a, matched_b = result.matched_positions(S(COMMON, SYMBOLS), S(b, SYMBOLS, CELL))
    np.testing.assert_allclose(matched_b, matched_a, atol=1e-8)
    with pytest.raises(congrust.Error, match="cell"):
        result.matched_positions(S(COMMON, SYMBOLS), S(b, SYMBOLS))
    big = np.vstack([b, [[6.0, 6.0, 6.0]]])
    flipped = present(congrust.CommonSearch(TOL).align(S(big, [*SYMBOLS, "X"], CELL), S(COMMON, SYMBOLS)))
    assert flipped.periodic == "a"
    matched_a, matched_b = flipped.matched_positions(S(big, [*SYMBOLS, "X"], CELL), S(COMMON, SYMBOLS))
    np.testing.assert_allclose(matched_b, matched_a, atol=1e-8)


def test_atoms_inputs_match_structures(rng):
    ase = pytest.importorskip("ase")
    elements = ["H", "O", "O", "N", "H"]
    centre = np.array([0.2, 0.1, 12.8])
    b = (COMMON @ random_rotation(rng).T + centre) % np.diag(CELL)
    search = congrust.CommonSearch(TOL)
    expected = present(search.align(S(COMMON, elements), S(b, elements, CELL)))
    cluster = ase.Atoms(elements, positions=COMMON)
    box = ase.Atoms(elements, positions=b, cell=np.diag(CELL), pbc=True)
    for found in (present(search.align(cluster, box)), present(search.align_many(cluster, [box])[0])):
        assert found.n_matched == 5 and found.periodic == "b"
        assert found.distance == expected.distance
        np.testing.assert_array_equal(found.pairs_b, expected.pairs_b)
