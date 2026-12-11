import pickle
from typing import Any

import numpy as np
import pytest

import congrust
from conftest import random_rotation

MOTIF = np.array(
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


def S(positions, labels=None, cell=None):
    return congrust.Structure(positions, labels, cell=cell)


def plant(rng, centre, extras=(), extra_symbols=()):
    rot = random_rotation(rng)
    placed = MOTIF @ rot.T + np.asarray(centre)
    points = [placed]
    symbols = list(SYMBOLS)
    if len(extras):
        points.append(np.asarray(extras, dtype=float))
        symbols += list(extra_symbols)
    return np.concatenate(points), symbols


def far_extras(rng, n, centre, low=6.0, high=9.0):
    out = []
    for _ in range(n):
        v = rng.normal(size=3)
        out.append(centre + v / np.linalg.norm(v) * rng.uniform(low, high))
    return np.array(out)


def test_cluster_recovery(rng):
    centre = np.array([3.0, -2.0, 1.0])
    extras = far_extras(rng, 6, centre)
    target, symbols = plant(rng, centre, extras, ["A", "B", "C", "A", "B", "C"])
    result = congrust.MotifSearch().align(S(MOTIF, SYMBOLS), S(target, symbols))
    assert result.rmsd < 1e-8
    assert not result.swapped
    assert result.images is None
    assert result.permutation.dtype == np.uint32
    np.testing.assert_array_equal(result.permutation, np.arange(5))
    np.testing.assert_array_equal(result.unmatched, np.arange(5, 11))
    np.testing.assert_allclose(result.apply(target)[:5], MOTIF, atol=1e-8)
    np.testing.assert_allclose(result.matched_positions(S(target)), MOTIF, atol=1e-8)
    assert result.source in congrust.SOURCES


def test_missing_atom_inserted_anywhere(rng):
    centre = np.zeros(3)
    placed, _ = plant(rng, centre)
    extra = placed[0] + np.array([0.2, 3.4, -0.5])
    for index in range(6):
        points = np.insert(placed, index, extra, axis=0)
        symbols = np.insert(np.array(SYMBOLS), index, "B").tolist()
        result = congrust.MotifSearch().align(S(MOTIF, SYMBOLS), S(points, symbols))
        expected = np.array([i if i < index else i + 1 for i in range(5)])
        assert result.rmsd < 1e-8
        np.testing.assert_array_equal(result.permutation, expected)
        assert index in result.unmatched


def test_matched_positions_rejects_bad_cell(rng):
    centre = np.array([0.3, 12.3, 0.2])
    placed, symbols = plant(rng, centre)
    points = placed % np.diag(CELL)
    result = congrust.MotifSearch().align(S(MOTIF, SYMBOLS), S(points, symbols, CELL))
    assert result.images is not None
    with pytest.raises(congrust.Error, match="cell"):
        result.matched_positions(S(points))
    with pytest.raises(congrust.Error):
        result.matched_positions(S(points[:3], cell=CELL))


def test_periodic_straddling_boundary_and_swap(rng):
    centre = np.array([0.3, 12.3, 0.2])
    placed, symbols = plant(rng, centre)
    extras = np.array([[6.0, 6.0, 6.5], [5.0, 3.0, 9.0], [9.0, 8.0, 3.0]])
    points = np.concatenate([placed, extras]) % np.diag(CELL)
    symbols = symbols + ["A", "B", "C"]
    search = congrust.MotifSearch()
    result = search.align(S(MOTIF, SYMBOLS), S(points, symbols, CELL))
    assert result.rmsd < 1e-8
    assert result.images is not None and result.images.shape == (5, 3)
    assert result.images.any()
    np.testing.assert_allclose(
        result.matched_positions(S(points, cell=CELL)), MOTIF, atol=1e-8
    )
    with pytest.raises(congrust.Error):
        result.apply(points)

    diagonal = search.align(S(MOTIF, SYMBOLS), S(points, symbols, np.diag(CELL)))
    assert diagonal.distance == result.distance

    flipped = search.align(S(points, symbols), S(MOTIF, SYMBOLS))
    assert flipped.swapped
    boxed_first = search.align(S(points, symbols, CELL), S(MOTIF, SYMBOLS))
    assert boxed_first.swapped
    assert abs(boxed_first.distance - result.distance) < 1e-8
    np.testing.assert_array_equal(boxed_first.permutation, result.permutation)
    np.testing.assert_array_equal(boxed_first.images, result.images)


def test_triclinic_motif_across_boundary(rng):
    tri = np.array([[10.0, 0.0, 0.0], [3.0, 9.0, 0.0], [1.0, 2.0, 8.0]])
    motif = MOTIF[:4]
    placed = motif @ random_rotation(rng).T + np.array([0.3, 0.2, 0.1])
    frac = (placed @ np.linalg.inv(tri)) % 1.0
    wrapped = frac @ tri
    assert not np.allclose(wrapped, placed)
    far = np.array([[5.0, 4.0, 4.0], [7.0, 6.0, 5.0], [2.0, 5.0, 6.0]])
    box = np.vstack([wrapped, far @ tri / 10.0 + 3.0])
    labels = [*SYMBOLS[:4], "X", "X", "X"]
    match = congrust.MotifSearch().align(S(motif, SYMBOLS[:4]), S(box, labels, tri))
    assert match.rmsd < 1e-9
    np.testing.assert_allclose(match.matched_positions(S(box, labels, tri)), motif, atol=1e-9)


def test_swapped_matches_distance(rng):
    centre = np.array([1.0, 1.0, 1.0])
    target, symbols = plant(
        rng, centre, far_extras(rng, 4, centre), ["A", "B", "C", "A"]
    )
    search = congrust.MotifSearch()
    direct = search.align(S(MOTIF, SYMBOLS), S(target, symbols))
    flipped = search.align(S(target, symbols), S(MOTIF, SYMBOLS))
    assert flipped.swapped and not direct.swapped
    assert abs(flipped.distance - direct.distance) < 1e-8
    np.testing.assert_array_equal(flipped.permutation, direct.permutation)


def test_label_errors(rng):
    target, symbols = plant(rng, np.zeros(3))
    search = congrust.MotifSearch()
    with pytest.raises(ValueError, match='"Z" does not occur'):
        search.align(S(MOTIF, ["A", "B", "B", "C", "Z"]), S(target, symbols))
    with pytest.raises(ValueError, match='5 atoms with label "A"'):
        search.align(S(MOTIF, ["A", "A", "A", "A", "A"]), S(target, symbols))
    with pytest.raises(ValueError):
        search.align(S(MOTIF, SYMBOLS[:3]), S(target, symbols))
    with pytest.raises(ValueError):
        search.align(S(MOTIF, SYMBOLS), S(target, None))
    with pytest.raises(ValueError):
        search.align(S(MOTIF, [["A"]] * 5), S(target, symbols))
    numeric = search.align(S(MOTIF, [1, 2, 2, 3, 1]), S(target, [1, 2, 2, 3, 1]))
    assert numeric.rmsd < 1e-8
    unlabelled = search.align(S(MOTIF), S(target))
    assert unlabelled.rmsd < 1e-8


def test_find_all_three_copies(rng):
    copies, symbols = [], []
    for k in range(3):
        c = np.array([22.0 * k, 3.0 * k, -5.0 * k])
        placed, s = plant(rng, c)
        copies.append(placed)
        symbols += s
    points = np.concatenate(copies)
    search = congrust.MotifSearch()
    motif, structure = S(MOTIF, SYMBOLS), S(points, symbols)
    found = search.find_all(motif, structure, max_rmsd=1e-6)
    assert len(found) == 3
    assert all(f.rmsd < 1e-8 for f in found)
    matched = np.sort(np.concatenate([f.permutation for f in found]))
    np.testing.assert_array_equal(matched, np.arange(15))
    assert len(search.find_all(motif, structure, top_k=2)) == 2
    assert len(search.find_all(motif, structure, max_rmsd=float("inf"))) == 3
    with pytest.raises(ValueError):
        search.find_all(motif, structure)
    with pytest.raises(ValueError):
        search.find_all(motif, structure, top_k=1, max_overlap=2.0)


def test_find_all_source_ranks_have_no_gaps(rng):
    placed, symbols = plant(rng, np.zeros(3))
    points = np.concatenate([placed, rng.uniform(-3, 3, (25, 3))])
    labels = symbols + list(rng.choice(sorted(set(SYMBOLS)), 25))
    found = congrust.MotifSearch(centres=[0]).find_all(
        S(MOTIF, SYMBOLS), S(points, labels), top_k=30
    )
    by_centre: dict[int, list[int]] = {}
    for f in found:
        by_centre.setdefault(int(f.permutation[0]), []).append(f.source_rank)
    assert len(by_centre) > 1
    for ranks in by_centre.values():
        assert sorted(set(ranks)) == list(range(len(set(ranks))))


def test_align_many_ragged_and_thread_independent(rng):
    structures: list[Any] = []
    labels: list[Any] = []
    cells: list[Any] = []
    for n_extra in (0, 3, 6, 1):
        centre = np.array([1.0, 2.0, 3.0])
        extras = far_extras(rng, n_extra, centre)
        s = ["A", "B", "C"] * 2
        points, symbols = plant(rng, centre, extras, s[:n_extra])
        structures.append(points)
        labels.append(symbols)
        cells.append(None)
    placed, symbols = plant(rng, np.array([0.2, 0.1, 12.8]))
    structures.append(placed % np.diag(CELL))
    labels.append(symbols)
    cells.append(CELL)

    search = congrust.MotifSearch()
    items = [S(s, l, c) for s, l, c in zip(structures, labels, cells)]
    motif = S(MOTIF, SYMBOLS)
    one = search.align_many(motif, items, threads=1)
    four = search.align_many(motif, items, threads=4)
    assert len(one) == 5
    for a, b in zip(one, four):
        assert a.distance == b.distance
        np.testing.assert_array_equal(a.permutation, b.permutation)
        assert a.rmsd < 1e-8
    assert one[-1].images is not None and one[0].images is None
    for threads in (0, 1.5):
        with pytest.raises(ValueError):
            search.align_many(motif, items, threads=threads)  # type: ignore[arg-type]
    with pytest.raises(congrust.Error, match="structure 1"):
        search.align_many(motif, [items[0], S(structures[1], ["A"] * len(labels[1]))])


def test_settings_and_pickle(rng):
    search = congrust.MotifSearch(invert=False, k_ref=3, n_per_centre=2, strict=True)
    assert congrust.MotifSearch().n_per_centre == 8
    assert (search.invert, search.k_ref, search.n_per_centre, search.strict) == (
        False, 3, 2, True,
    )
    with pytest.raises(AttributeError):
        search.k_ref = 5  # type: ignore[misc]
    for bad in ({"k_ref": 1}, {"n_per_centre": 0}, {"cutoff_factor": 0.5}):
        with pytest.raises(ValueError):
            congrust.MotifSearch(**bad)
    for centres, cause in (([], "at least one"), ([1, 1], "more than once"), (["a"], "integer")):
        with pytest.raises(congrust.Error, match=cause):
            congrust.MotifSearch(centres=centres)  # type: ignore[arg-type]
    with pytest.raises(congrust.Error, match="out of range"):
        congrust.MotifSearch(centres=[0, 5]).align(S(MOTIF), S(rng.normal(size=(8, 3))))
    clone = pickle.loads(pickle.dumps(search))
    assert (clone.invert, clone.k_ref, clone.n_per_centre, clone.strict) == (
        False, 3, 2, True,
    )
    centred = congrust.MotifSearch(centres=[2, 0])
    assert pickle.loads(pickle.dumps(centred)).centres == (2, 0)

    target, symbols = plant(rng, np.zeros(3), far_extras(rng, 2, np.zeros(3)), ["A", "B"])
    result = congrust.MotifSearch().align(S(MOTIF, SYMBOLS), S(target, symbols))
    again = pickle.loads(pickle.dumps(result))
    assert again.distance == result.distance
    np.testing.assert_array_equal(again.permutation, result.permutation)


def test_cells_go_with_each_structure(rng):
    structures = [plant(rng, np.zeros(3))[0] for _ in range(2)]
    search = congrust.MotifSearch()
    motif = S(MOTIF, SYMBOLS)
    diagonals = search.align_many(motif, [S(s, SYMBOLS, [20, 20, 20]) for s in structures])
    full = search.align_many(motif, [S(s, SYMBOLS, np.diag([20, 20, 20])) for s in structures])
    for a, b in zip(diagonals, full):
        assert a.distance == b.distance
        np.testing.assert_array_equal(a.permutation, b.permutation)


def test_weights_are_rejected(rng):
    target, symbols = plant(rng, np.zeros(3))
    with pytest.raises(congrust.Error):
        congrust.MotifSearch().align(S(MOTIF, SYMBOLS), congrust.Structure(target, symbols, weights=np.ones(5)))


def test_collinear_motif_rotation_stays_orthogonal(rng):
    motif = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [3.0, 0.0, 0.0]])
    symbols = ["A", "B", "A"]
    off_axis = np.array([[1.0, 2.0, 0.5], [-1.5, 1.0, -2.0]])
    for delta in (1.5e-6, 1e-5, 1e-7):
        angle = np.pi - delta
        c, s = np.cos(angle), np.sin(angle)
        spin = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        target = np.concatenate([motif @ spin.T + [2.0, -1.0, 4.0], off_axis + 6.0])
        result = congrust.MotifSearch().align(S(motif, symbols), S(target, symbols + ["C", "C"]))
        rot = np.asarray(result.rotation)
        assert np.abs(rot.T @ rot - np.eye(3)).max() < 1e-12
        assert abs(np.linalg.det(rot) - 1.0) < 1e-12
        moved = result.apply(target)
        np.testing.assert_allclose(
            np.linalg.norm(moved[3] - moved[4]), np.linalg.norm(off_axis[0] - off_axis[1]),
            atol=1e-10,
        )


def test_fallback_beats_grown_basis_unless_strict(rng):
    motif = np.vstack([[[i, 0.0, 0.0] for i in range(5)], [[5.0, 0.7, 0.3]]])
    noisy = motif @ random_rotation(rng).T + [5.0, 1.0, 2.0] + rng.normal(0, 0.3, motif.shape)
    target = np.vstack([noisy, rng.uniform(-6, 6, (9, 3)) + [5.0, 1.0, 2.0]])
    lax = congrust.MotifSearch().align(congrust.Structure(motif), congrust.Structure(target))
    strict = congrust.MotifSearch(strict=True).align(
        congrust.Structure(motif), congrust.Structure(target)
    )
    assert (lax.source, strict.source) == ("fallback", "frame")
    assert lax.distance < strict.distance


def test_atoms_inputs_match_structures(rng):
    ase = pytest.importorskip("ase")
    elements = ["H", "O", "O", "N", "H"]
    placed = (MOTIF @ random_rotation(rng).T + np.array([0.3, 12.3, 0.2])) % np.diag(CELL)
    box = np.concatenate([placed, [[6.0, 6.0, 6.5], [5.0, 3.0, 9.0]]])
    names = [*elements, "H", "O"]
    search = congrust.MotifSearch()
    expected = search.align(S(MOTIF, elements), S(box, names, CELL))
    motif_atoms = ase.Atoms(elements, positions=MOTIF)
    box_atoms = ase.Atoms(names, positions=box, cell=np.diag(CELL), pbc=True)
    for found in (
        search.align(motif_atoms, box_atoms), search.align_many(motif_atoms, [box_atoms])[0],
    ):
        assert found.periodic == "b" and found.distance == expected.distance
        np.testing.assert_array_equal(found.permutation, expected.permutation)


def test_default_radius_scores_a_displaced_outer_atom(rng):
    motif = np.array(
        [[0, 0, 0], [1.0, 0, 0], [0, 1.1, 0], [0, 0, 1.2], [-0.9, -0.4, 0.3], [0.3, -1.6, -0.8]]
    )
    r_max = np.linalg.norm(motif, axis=1).max()
    outer = motif[5] / np.linalg.norm(motif[5])
    extra = np.array([[-1.2, 1.2, -1.0], [1.3, 1.0, 1.1]])
    filler = np.array([[8, 8, 8], [9, 7, 8], [-8, -8, -8]], dtype=float)
    for _ in range(5):
        planted = motif + rng.normal(scale=0.02, size=motif.shape)
        planted[5] = outer * r_max * 1.3
        target = np.vstack([planted, extra, filler])
        order = rng.permutation(len(target))
        shuffled = (target @ random_rotation(rng).T)[order]
        result = congrust.MotifSearch().align(S(motif), S(shuffled))
        np.testing.assert_array_equal(order[result.permutation], np.arange(6))


def test_second_centre_finds_a_displaced_central_atom():
    rng = np.random.default_rng(0)
    chosen: list[Any] = []
    while len(chosen) < 40:
        p = rng.uniform(-3.5, 3.5, 3)
        if all(np.linalg.norm(p - q) >= 2.0 for q in chosen):
            chosen.append(p)
    host = np.array(chosen)
    labels = rng.integers(0, 2, len(host))
    nn = np.sort(np.linalg.norm(host[:, None] - host[None], axis=2), 1)[:, 1].mean()
    c = int(np.argmin(np.linalg.norm(host, axis=1)))
    planted = np.argsort(((host - host[c]) ** 2).sum(1))[:13][rng.permutation(13)]
    shift = rng.normal(size=3)
    distorted = host.copy()
    distorted[c] += 0.5 * nn * shift / np.linalg.norm(shift)
    distorted += rng.normal(size=host.shape) * 0.01
    motif = host[planted] @ random_rotation(rng).T + rng.normal(size=3)
    c0, c1 = np.argsort(np.linalg.norm(motif - motif.mean(0), axis=1), kind="stable")[:2]
    m, h = S(motif, labels[planted]), S(distorted, labels)

    def run(centres=None):
        return congrust.MotifSearch(invert=True, centres=centres).align(m, h)

    default, first, second, both = run(), run([c0]), run([c1]), run([c0, c1])
    assert set(default.permutation) != set(planted)
    assert set(both.permutation) == set(planted)
    assert (first.distance, list(first.permutation)) == (default.distance, list(default.permutation))
    assert both.distance == min(default.distance, second.distance)
    found = congrust.MotifSearch(invert=True, centres=[c0, c1]).find_all(m, h, top_k=1)
    assert set(found[0].permutation) == set(planted)
