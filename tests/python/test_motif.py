import pickle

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
    result = congrust.MotifSearch().align(MOTIF, target, SYMBOLS, symbols)
    assert result.rmsd < 1e-8
    assert not result.swapped
    assert result.images is None
    assert result.permutation.dtype == np.int64
    np.testing.assert_array_equal(result.permutation, np.arange(5))
    np.testing.assert_array_equal(result.unmatched, np.arange(5, 11))
    np.testing.assert_allclose(result.apply(target)[:5], MOTIF, atol=1e-8)
    np.testing.assert_allclose(result.matched_positions(target), MOTIF, atol=1e-8)
    assert result.source in congrust.SOURCES


def test_missing_atom_inserted_anywhere(rng):
    centre = np.zeros(3)
    placed, _ = plant(rng, centre)
    extra = placed[0] + np.array([0.2, 3.4, -0.5])
    for index in range(6):
        points = np.insert(placed, index, extra, axis=0)
        symbols = np.insert(np.array(SYMBOLS), index, "B").tolist()
        result = congrust.MotifSearch().align(MOTIF, points, SYMBOLS, symbols)
        expected = np.array([i if i < index else i + 1 for i in range(5)])
        assert result.rmsd < 1e-8
        np.testing.assert_array_equal(result.permutation, expected)
        assert index in result.unmatched


def test_matched_positions_rejects_bad_cell(rng):
    centre = np.array([0.3, 12.3, 0.2])
    placed, symbols = plant(rng, centre)
    points = placed % np.diag(CELL)
    result = congrust.MotifSearch().align(MOTIF, points, SYMBOLS, symbols, cell=CELL)
    assert result.images is not None
    for bad in (np.zeros((3, 3)), np.array([np.nan, 10.0, 10.0])):
        with pytest.raises(ValueError):
            result.matched_positions(points, cell=bad)


def test_periodic_straddling_boundary_and_swap(rng):
    centre = np.array([0.3, 12.3, 0.2])
    placed, symbols = plant(rng, centre)
    extras = np.array([[6.0, 6.0, 6.5], [5.0, 3.0, 9.0], [9.0, 8.0, 3.0]])
    points = np.concatenate([placed, extras]) % np.diag(CELL)
    symbols = symbols + ["A", "B", "C"]
    search = congrust.MotifSearch()
    result = search.align(MOTIF, points, SYMBOLS, symbols, cell=CELL)
    assert result.rmsd < 1e-8
    assert result.images is not None and result.images.shape == (5, 3)
    assert result.images.any()
    np.testing.assert_allclose(
        result.matched_positions(points, cell=CELL), MOTIF, atol=1e-8
    )
    with pytest.raises(ValueError):
        result.apply(points)
    with pytest.raises(ValueError):
        result.matched_positions(points)

    diagonal = search.align(MOTIF, points, SYMBOLS, symbols, cell=np.diag(CELL))
    assert diagonal.distance == result.distance

    flipped = search.align(points, MOTIF, symbols, SYMBOLS)
    assert flipped.swapped
    boxed_first = search.align(points, MOTIF, symbols, SYMBOLS, cell=CELL)
    assert boxed_first.swapped
    assert abs(boxed_first.distance - result.distance) < 1e-8
    np.testing.assert_array_equal(boxed_first.permutation, result.permutation)
    np.testing.assert_array_equal(boxed_first.images, result.images)


def test_swapped_matches_distance(rng):
    centre = np.array([1.0, 1.0, 1.0])
    target, symbols = plant(
        rng, centre, far_extras(rng, 4, centre), ["A", "B", "C", "A"]
    )
    search = congrust.MotifSearch()
    direct = search.align(MOTIF, target, SYMBOLS, symbols)
    flipped = search.align(target, MOTIF, symbols, SYMBOLS)
    assert flipped.swapped and not direct.swapped
    assert abs(flipped.distance - direct.distance) < 1e-8
    np.testing.assert_array_equal(flipped.permutation, direct.permutation)


def test_label_errors(rng):
    target, symbols = plant(rng, np.zeros(3))
    search = congrust.MotifSearch()
    with pytest.raises(ValueError, match='"Z" does not occur'):
        search.align(MOTIF, target, ["A", "B", "B", "C", "Z"], symbols)
    with pytest.raises(ValueError, match='5 atoms with label "A"'):
        search.align(MOTIF, target, ["A", "A", "A", "A", "A"], symbols)
    with pytest.raises(ValueError, match="not a single string"):
        search.align(MOTIF, target, "ABBCA", symbols)
    with pytest.raises(ValueError):
        search.align(MOTIF, target, SYMBOLS[:3], symbols)
    with pytest.raises(ValueError):
        search.align(MOTIF, target, SYMBOLS, None)
    with pytest.raises(ValueError):
        search.align(MOTIF, target, [["A"]] * 5, symbols)
    numeric = search.align(MOTIF, target, [1, 2, 2, 3, 1], ["1", "2", "2", "3", "1"])
    assert numeric.rmsd < 1e-8
    unlabelled = search.align(MOTIF, target)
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
    found = search.find_all(MOTIF, points, SYMBOLS, symbols, max_rmsd=1e-6)
    assert len(found) == 3
    assert all(f.rmsd < 1e-8 for f in found)
    matched = np.sort(np.concatenate([f.permutation for f in found]))
    np.testing.assert_array_equal(matched, np.arange(15))
    assert len(search.find_all(MOTIF, points, SYMBOLS, symbols, top_k=2)) == 2
    with pytest.raises(ValueError):
        search.find_all(MOTIF, points, SYMBOLS, symbols)
    with pytest.raises(ValueError):
        search.find_all(MOTIF, points, SYMBOLS, symbols, top_k=1, max_overlap=2.0)


def test_one_to_many_ragged_and_thread_independent(rng):
    structures, labels, cells = [], [], []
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
    one = search.one_to_many(MOTIF, structures, SYMBOLS, labels, cells, threads=1)
    four = search.one_to_many(MOTIF, structures, SYMBOLS, labels, cells, threads=4)
    assert len(one) == 5
    for a, b in zip(one, four):
        assert a.distance == b.distance
        np.testing.assert_array_equal(a.permutation, b.permutation)
        assert a.rmsd < 1e-8
    assert one[-1].images is not None and one[0].images is None
    for threads in (0, 1.5):
        with pytest.raises(ValueError):
            search.one_to_many(MOTIF, structures, SYMBOLS, labels, cells, threads=threads)
    with pytest.raises(ValueError):
        search.one_to_many(MOTIF, structures, SYMBOLS, labels, cells[:2])


def test_settings_and_pickle(rng):
    search = congrust.MotifSearch(invert=False, k_ref=3, n_per_centre=2, strict=True)
    assert congrust.MotifSearch().n_per_centre == 8
    assert (search.invert, search.k_ref, search.n_per_centre, search.strict) == (
        False, 3, 2, True,
    )
    with pytest.raises(AttributeError):
        search.k_ref = 5
    for bad in ({"k_ref": 1}, {"n_per_centre": 0}, {"cutoff_factor": 0.5}):
        with pytest.raises(ValueError):
            congrust.MotifSearch(**bad)
    clone = pickle.loads(pickle.dumps(search))
    assert (clone.invert, clone.k_ref, clone.n_per_centre, clone.strict) == (
        False, 3, 2, True,
    )

    target, symbols = plant(rng, np.zeros(3), far_extras(rng, 2, np.zeros(3)), ["A", "B"])
    result = congrust.MotifSearch().align(MOTIF, target, SYMBOLS, symbols)
    again = pickle.loads(pickle.dumps(result))
    assert again.distance == result.distance
    np.testing.assert_array_equal(again.permutation, result.permutation)


def test_cells_rejects_a_single_two_dimensional_array(rng):
    structures = np.stack([plant(rng, np.zeros(3))[0] for _ in range(3)])
    search = congrust.MotifSearch()
    with pytest.raises(ValueError, match="cells"):
        search.one_to_many(MOTIF, structures, SYMBOLS, [SYMBOLS] * 3, cells=CELL)
    found = search.one_to_many(MOTIF, structures, SYMBOLS, [SYMBOLS] * 3, cells=[CELL] * 3)
    assert len(found) == 3


def test_cells_accepts_per_structure_diagonals(rng):
    structures = np.stack([plant(rng, np.zeros(3))[0] for _ in range(2)])
    search = congrust.MotifSearch()
    diagonals = search.one_to_many(MOTIF, structures, SYMBOLS, [SYMBOLS] * 2, cells=[[20, 20, 20]] * 2)
    full = search.one_to_many(MOTIF, structures, SYMBOLS, [SYMBOLS] * 2, cells=[np.diag([20, 20, 20])] * 2)
    for a, b in zip(diagonals, full):
        assert a.distance == b.distance
        np.testing.assert_array_equal(a.permutation, b.permutation)


def test_collinear_motif_rotation_stays_orthogonal(rng):
    motif = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [3.0, 0.0, 0.0]])
    symbols = ["A", "B", "A"]
    off_axis = np.array([[1.0, 2.0, 0.5], [-1.5, 1.0, -2.0]])
    for delta in (1.5e-6, 1e-5, 1e-7):
        angle = np.pi - delta
        c, s = np.cos(angle), np.sin(angle)
        spin = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        target = np.concatenate([motif @ spin.T + [2.0, -1.0, 4.0], off_axis + 6.0])
        result = congrust.MotifSearch().align(motif, target, symbols, symbols + ["C", "C"])
        rot = np.asarray(result.rotation)
        assert np.abs(rot.T @ rot - np.eye(3)).max() < 1e-12
        assert abs(np.linalg.det(rot) - 1.0) < 1e-12
        moved = result.apply(target)
        np.testing.assert_allclose(
            np.linalg.norm(moved[3] - moved[4]), np.linalg.norm(off_axis[0] - off_axis[1]),
            atol=1e-10,
        )


def test_ase_submodule_is_available_after_import():
    assert congrust.ase.motif_inputs is not None


def test_ase_motif_inputs():
    ase = pytest.importorskip("ase")
    from congrust import ase as congrust_ase

    atoms = ase.Atoms("CH2", positions=MOTIF[:3])
    positions, symbols, cell = congrust_ase.motif_inputs(atoms)
    np.testing.assert_array_equal(positions, MOTIF[:3])
    assert symbols == ["C", "H", "H"] and cell is None
    atoms.set_cell(CELL)
    atoms.set_pbc(True)
    cell = congrust_ase.motif_inputs(atoms)[2]
    np.testing.assert_array_equal(cell, CELL)
    atoms.set_pbc([True, False, False])
    with pytest.raises(ValueError):
        congrust_ase.motif_inputs(atoms)
