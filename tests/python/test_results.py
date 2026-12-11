import copy
import dataclasses
import pickle
from typing import Any

import numpy as np
import pytest

import congrust
from conftest import present, random_rotation


def make(rng, inverted=False, cell=None, n=6, rotation=None):
    target = rng.uniform(0.0, 4.0, size=(n, 3))
    permutation = rng.permutation(n)
    rotation = random_rotation(rng) if rotation is None else rotation
    translation = rng.normal(size=3)
    sign = -1.0 if inverted else 1.0
    reference = sign * target[permutation] @ rotation.T + translation
    if cell is not None:
        reference = reference % np.diag(cell)
    alignment = congrust.Alignment(
        0.0, 0.0, 0.0, rotation, translation, inverted, permutation, cell=cell,
        method="IterativeAlign",
    )
    return alignment, reference, target


def mod_cell_error(a, b, cell):
    d = a - b
    length = np.diag(cell)
    return np.abs(d - length * np.round(d / length)).max()


@pytest.mark.parametrize("inverted", [False, True])
def test_apply_and_inverse_round_trip(rng, inverted):
    alignment, reference, target = make(rng, inverted)
    np.testing.assert_allclose(alignment.apply(target), reference, atol=1e-12)
    inverse = alignment.inverse()
    assert inverse.permutation.dtype == np.uint32
    np.testing.assert_allclose(inverse.apply(reference), target, atol=1e-12)
    np.testing.assert_allclose(inverse.inverse().apply(target), reference, atol=1e-12)
    np.testing.assert_allclose(inverse.rotation, alignment.rotation.T)
    assert inverse.inverted == inverted


@pytest.mark.parametrize("inverted", [False, True])
def test_periodic_apply_wraps_and_inverse_round_trips_modulo_cell(rng, inverted):
    cell = np.diag([5.0, 5.0, 5.0])
    quarter_turn = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])
    alignment, reference, target = make(rng, inverted, cell, rotation=quarter_turn)
    moved = alignment.apply(target)
    assert (moved >= 0).all() and (moved < np.diag(cell)).all()
    assert mod_cell_error(moved, reference, cell) < 1e-12
    inverse = alignment.inverse()
    assert (inverse.translation >= -np.diag(cell) / 2).all()
    assert (inverse.translation < np.diag(cell) / 2).all()
    assert mod_cell_error(inverse.apply(reference), target, cell) < 1e-12
    twice = inverse.inverse()
    np.testing.assert_allclose(twice.rotation, alignment.rotation, atol=1e-12)
    np.testing.assert_array_equal(twice.permutation, alignment.permutation)
    assert mod_cell_error(twice.translation, alignment.translation, cell) < 1e-12


def test_periodic_rotation_must_be_a_cell_symmetry_for_inverse_to_round_trip(rng):
    # a general rotation does not commute with wrapping: only cell symmetries round-trip
    cell = np.diag([5.0, 5.0, 5.0])
    alignment, reference, target = make(rng, False, cell)
    assert mod_cell_error(alignment.inverse().apply(reference), target, cell) > 1e-3


def test_constructors_reject_a_repeated_permutation_index(rng):
    alignment, _, _ = make(rng)
    with pytest.raises(congrust.Error, match="permutation"):
        dataclasses.replace(alignment, permutation=[0, 0, 1, 2, 3, 4])
    batch, _ = make_batch(rng)
    permutation = batch.permutation.copy()
    permutation[1, 1] = permutation[1, 0]
    with pytest.raises(congrust.Error, match="permutation"):
        dataclasses.replace(batch, permutation=permutation)


def test_alignment_is_frozen_and_read_only(rng):
    alignment, _, _ = make(rng)
    with pytest.raises(dataclasses.FrozenInstanceError):
        alignment.distance = 1.0
    for array in (alignment.rotation, alignment.translation, alignment.permutation):
        with pytest.raises(ValueError):
            array[...] = 0


def test_apply_checks_the_target(rng):
    alignment, _, target = make(rng)
    with pytest.raises(congrust.Error):
        alignment.apply(target[:-1])


def test_apply_keeps_structure_kind_and_reorders_labels(rng):
    alignment, reference, target = make(rng)
    labels = list("abcdef")
    structure = congrust.Structure(target, labels, np.arange(1.0, 7.0))
    moved = alignment.apply(structure)
    assert isinstance(moved, congrust.Structure)
    np.testing.assert_allclose(moved.positions, reference, atol=1e-12)
    np.testing.assert_array_equal(moved.labels, np.array(labels)[alignment.permutation])
    np.testing.assert_array_equal(moved.weights, np.arange(1.0, 7.0)[alignment.permutation])


def test_apply_on_atoms_returns_a_reordered_copy(rng):
    ase = pytest.importorskip("ase")
    alignment, reference, target = make(rng, cell=np.diag([9.0, 9.0, 9.0]))
    atoms = ase.Atoms(
        "C2N2O2", positions=target, cell=[9.0, 9.0, 9.0], pbc=True, info={"tag": "kept"},
        tags=[10, 11, 12, 13, 14, 15],
    )
    before = atoms.positions.copy()
    moved = alignment.apply(atoms)
    assert isinstance(moved, ase.Atoms) and moved is not atoms
    np.testing.assert_array_equal(atoms.positions, before)
    np.testing.assert_allclose(moved.positions, alignment.apply(target), atol=1e-12)
    assert moved.get_chemical_symbols() == [atoms.get_chemical_symbols()[i] for i in alignment.permutation]
    np.testing.assert_array_equal(moved.get_tags(), atoms.get_tags()[alignment.permutation])
    assert moved.info == {"tag": "kept"}
    assert moved.pbc.all()
    np.testing.assert_array_equal(moved.cell[:], atoms.cell[:])


def make_batch(rng, shape=(3,), n=5):
    items = []
    for _ in range(int(np.prod(shape))):
        a, _, _ = make(rng, n=n)
        items.append(a)
    stack = lambda name: np.stack([getattr(a, name) for a in items]).reshape(*shape, *getattr(items[0], name).shape)
    batch = congrust.Alignments(
        distance=np.arange(len(items), dtype=float).reshape(shape),
        rmsd=np.zeros(shape), max_deviation=np.zeros(shape),
        inverted=np.zeros(shape, bool), source=np.ones(shape, np.uint8),
        lower_bound=np.full(shape, np.nan), certified=np.zeros(shape, bool),
        method=np.full(shape, "FrameAlign"), rotation=stack("rotation"),
        translation=stack("translation"), permutation=stack("permutation"),
    )
    return batch, items


def test_alignments_indexing_iteration_and_dtypes(rng):
    batch, items = make_batch(rng)
    assert batch.shape == (3,) and len(batch) == 3
    assert batch.permutation.dtype == np.uint32
    rows = list(batch)
    assert all(isinstance(r, congrust.Alignment) for r in rows)
    np.testing.assert_array_equal(rows[1].permutation, items[1].permutation)
    assert rows[2].distance == 2.0 and rows[2].lower_bound is None and rows[2].source == "identity"
    assert batch[-1].distance == 2.0
    assert isinstance(batch[:2], congrust.Alignments) and batch[:2].shape == (2,)
    with pytest.raises(IndexError):
        batch[3]
    with pytest.raises(ValueError):
        batch.rotation[0] = 0


def test_alignments_two_dimensional_indexing(rng):
    batch, _ = make_batch(rng, (2, 3))
    assert len(batch) == 2 and batch[1].shape == (3,)
    assert batch[1, 2].distance == 5.0


def test_alignments_apply_stack_and_sequences_agree(rng):
    batch, items = make_batch(rng, (3,))
    targets = rng.normal(size=(3, 5, 3))
    stacked = batch.apply(targets)
    assert stacked.shape == (3, 5, 3)
    for i, item in enumerate(items):
        np.testing.assert_allclose(stacked[i], item.apply(targets[i]), atol=1e-12)
    structures = batch.apply([congrust.Structure(t) for t in targets])
    np.testing.assert_allclose([s.positions for s in structures], stacked, atol=1e-12)
    pair, _ = make_batch(rng, (2, 3))
    assert pair.apply(targets).shape == (2, 3, 5, 3)
    assert len(pair.apply([congrust.Structure(t) for t in targets])[1]) == 3
    with pytest.raises(congrust.Error):
        batch.apply(targets[:2])


def test_distances_only_alignments_refuse_full_access():
    shape = (2,)
    batch = congrust.Alignments(
        np.zeros(shape), np.zeros(shape), np.zeros(shape), None, np.zeros(shape, np.uint8),
        np.full(shape, np.nan), np.zeros(shape, bool),
    )
    assert batch.rotation is None
    with pytest.raises(congrust.Error):
        batch[0]
    with pytest.raises(congrust.Error):
        batch.apply(np.zeros((2, 3, 3)))


def test_match_types_are_frozen_and_apply(rng):
    rotation = random_rotation(rng)
    points = rng.normal(size=(6, 3))
    motif = congrust.MotifMatch(
        0.0, 0.0, 0.0, rotation, [1.0, 2.0, 3.0], np.zeros(3), False, [2, 0], [1, 3, 4, 5], None,
        False,
    )
    np.testing.assert_allclose(
        motif.apply(points), points @ rotation.T + [1.0, 2.0, 3.0], atol=1e-12
    )
    np.testing.assert_allclose(motif.matched_positions(points), motif.apply(points)[[2, 0]])
    with pytest.raises(dataclasses.FrozenInstanceError):
        motif.distance = 1.0  # type: ignore[misc]
    periodic = dataclasses.replace(motif, images=np.zeros((2, 3), int), periodic="b")
    with pytest.raises(congrust.Error):
        periodic.apply(points)
    common = congrust.CommonMatch(
        0.0, 0.0, 0.0, rotation, np.zeros(3), np.zeros(3), True, [0, 1], [1, 0], [], [2],
        None, None, 0.1, upper_bound=2,
    )
    assert common.certified and common.n_matched == 2
    np.testing.assert_allclose(common.apply(points), -points @ rotation.T, atol=1e-12)
    with pytest.raises(ValueError):
        common.pairs_a[0] = 1


def test_apply_on_atoms_ignores_constraints_and_partial_pbc():
    ase = pytest.importorskip("ase")
    from ase.constraints import FixAtoms

    atoms = ase.Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]], pbc=[True, False, True],
                      cell=[3.0, 3.0, 3.0])
    atoms.set_constraint(FixAtoms([0]))
    shift = congrust.Alignment(0.0, 0.0, 0.0, np.eye(3), [5.0, 0.0, 0.0], False, [0, 1])
    moved = shift.apply(atoms)
    np.testing.assert_allclose(moved.positions, [[5, 0, 0], [6, 0, 0]])
    assert len(moved.constraints) == 1


def test_periodic_apply_rejects_a_different_cell(rng):
    alignment, _, target = make(rng, cell=np.diag([5.0, 5.0, 5.0]))
    with pytest.raises(congrust.Error, match="cell"):
        alignment.apply(congrust.Structure(target, cell=[6.0, 5.0, 5.0]))
    alignment.apply(congrust.Structure(target, cell=[5.0, 5.0, 5.0]))


def test_alignments_validates_source_and_targets():
    def build(shape, source):
        args = (np.zeros(shape), np.zeros(shape), np.zeros(shape), None)
        return congrust.Alignments(*args, source, np.full(shape, np.nan), np.zeros(shape, bool))

    assert build((2,), [1, 1]).source.tolist() == [1, 1]
    assert build((0,), []).source.shape == (0,)
    for source in ([300, 1], [-1, 1], [10, 1]):
        with pytest.raises(congrust.Error, match="source"):
            build((2,), source)
    batch, _ = make_batch(np.random.default_rng(1), (2,))
    with pytest.raises(congrust.Error):
        batch.apply(5)


@pytest.mark.parametrize("field", ["inverted", "certified"])
def test_alignments_flag_arrays_must_be_bool(field):
    batch, _ = make_batch(np.random.default_rng(1), (2,))
    values = {f: getattr(batch, f) for f in ("distance", "rmsd", "max_deviation", "inverted", "source", "lower_bound", "certified", "method", "rotation", "translation", "permutation")}
    values[field] = [0, 2]
    with pytest.raises(congrust.Error, match="bool"):
        congrust.Alignments(**values)


def test_pickle_and_deepcopy_round_trip(rng):
    batch, _ = make_batch(rng, (2,))
    alignment, _, _ = make(rng, cell=np.diag([5.0, 5.0, 5.0]))
    structure = congrust.Structure(np.zeros((2, 3)), ["a", "b"], [1.0, 2.0], [3.0, 3.0, 3.0])
    for obj in (structure, alignment, batch):
        for clone in (pickle.loads(pickle.dumps(obj)), copy.deepcopy(obj)):
            assert type(clone) is type(obj)
            for f in dataclasses.fields(obj):
                a, b = getattr(obj, f.name), getattr(clone, f.name)
                if isinstance(a, np.ndarray):
                    np.testing.assert_array_equal(a, b)
                    assert not b.flags.writeable and b.dtype == a.dtype
                else:
                    assert a == b or (a != a and b != b)


def test_results_from_the_extension_are_read_only_views(rng):
    reference = rng.normal(size=(8, 3))
    batch = congrust.IterativeAlign().align_many(reference, [reference, reference + 1.0])
    single = congrust.IterativeAlign().align(reference, reference)
    arrays = [
        single.rotation, single.permutation, batch.distance, present(batch.rotation),
        present(batch.permutation),
    ]
    for a in arrays:
        base = a.base if a.base is not None else a
        assert not a.flags.writeable and not base.flags.writeable
    assert not batch[1].rotation.flags.writeable


def test_apply_accepts_generators_and_empty_batches(rng):
    reference = rng.normal(size=(5, 3))
    targets = [reference + rng.normal(size=3) for _ in range(3)]
    batch = congrust.IterativeAlign().align_many(reference, targets)
    expected = batch.apply(np.array(targets))
    from_structures = batch.apply(congrust.Structure(t) for t in targets)
    assert all(isinstance(s, congrust.Structure) for s in from_structures)
    np.testing.assert_allclose(np.array([s.positions for s in from_structures]), expected)
    np.testing.assert_allclose(np.array(batch.apply(t for t in targets)), expected)
    empty = congrust.IterativeAlign().align_many(reference, []).apply([])
    assert empty.shape == (0, 5, 3)
    s = congrust.Structure(reference)
    assert congrust.IterativeAlign().pairwise([s, s], others=[]).apply([]) == [[], []]


def test_basic_indexing_returns_read_only_views(rng):
    reference = rng.normal(size=(6, 3))
    targets = [reference + i for i in range(5)]
    batch = congrust.IterativeAlign().align_many(reference, targets)
    part = batch[1:4]
    assert isinstance(part, congrust.Alignments)
    for name in ("distance", "rotation", "permutation", "method_code"):
        a, b = getattr(part, name), getattr(batch, name)
        assert np.shares_memory(a, b)
        assert not a.flags.writeable
    pairs = congrust.IterativeAlign().pairwise(targets[:3], targets[:4])
    row = pairs[1]
    assert np.shares_memory(row.distance, pairs.distance)
    picked = batch[[0, 2]]
    assert not np.shares_memory(picked.distance, batch.distance)
    np.testing.assert_array_equal(picked.distance, batch.distance[[0, 2]])


def test_method_is_stored_as_codes_and_names(rng):
    reference = rng.normal(size=(6, 3))
    targets = [reference + i for i in range(5)]
    batch = congrust.IterativeAlign().align_many(reference, targets, distances_only=True)
    assert present(batch.method_code).dtype == np.uint8 and present(batch.method_code).nbytes == 5
    assert batch.method_names == ("IterativeAlign",)
    assert list(present(batch.method)) == ["IterativeAlign"] * 5
    part = batch[1:3]
    assert np.shares_memory(part.method_code, batch.method_code)
    assert list(part.method) == ["IterativeAlign"] * 2
    clone = pickle.loads(pickle.dumps(batch))
    assert clone.method_names == batch.method_names
    assert list(present(clone.method)) == list(present(batch.method))
    np.testing.assert_array_equal(clone.method_code, batch.method_code)
    built = congrust.Alignments(
        distance=np.zeros(3), rmsd=np.zeros(3), max_deviation=np.zeros(3), inverted=None,
        source=np.zeros(3, np.uint8), lower_bound=np.zeros(3), certified=np.zeros(3, bool),
        method=np.array(["b", "a", "b"]),
    )
    assert list(present(built.method)) == ["b", "a", "b"] and present(built.method_code).dtype == np.uint8
    with pytest.raises(congrust.Error, match="method"):
        congrust.Alignments(
            distance=np.zeros(1), rmsd=np.zeros(1), max_deviation=np.zeros(1), inverted=None,
            source=np.zeros(1, np.uint8), lower_bound=np.zeros(1), certified=np.zeros(1, bool),
            method=np.array(["a"]), method_code=np.zeros(1, np.uint8), method_names=("a",),
        )


@pytest.mark.parametrize(
    "extra",
    [
        {"method": np.array(["a"]), "method_names": ("a",)},
        {"method_names": ("a",)},
        {"method_code": np.zeros(1, np.uint8)},
    ],
)
def test_alignments_reject_contradictory_method_arguments(extra):
    with pytest.raises(congrust.Error, match="method"):
        congrust.Alignments(
            distance=np.zeros(1), rmsd=np.zeros(1), max_deviation=np.zeros(1), inverted=None,
            source=np.zeros(1, np.uint8), lower_bound=np.zeros(1), certified=np.zeros(1, bool),
            **extra,
        )


def test_values_compare_by_value_and_do_not_hash(rng):
    positions = rng.normal(size=(3, 3))
    s = congrust.Structure(positions, ["a", "b", "a"], weights=[1.0, 2.0, 1.0], cell=[4.0, 4.0, 4.0])
    assert s == pickle.loads(pickle.dumps(s))
    assert s != congrust.Structure(positions + 1e-12, ["a", "b", "a"], weights=[1.0, 2.0, 1.0], cell=[4.0, 4.0, 4.0])
    assert congrust.Structure(positions) != congrust.Structure(positions, ["a", "b", "a"])
    assert congrust.Structure(positions) != "structure"
    with pytest.raises(TypeError):
        hash(s)
    alignment, _, _ = make(rng)
    assert alignment == pickle.loads(pickle.dumps(alignment))
    assert alignment != dataclasses.replace(alignment, source_rank=3)
    unbounded = dataclasses.replace(alignment, max_deviation=float("nan"))
    assert unbounded == pickle.loads(pickle.dumps(unbounded))
    batch = congrust.IterativeAlign().pairwise(rng.normal(size=(3, 5, 3)))
    assert np.isnan(batch.lower_bound).any()
    assert batch == pickle.loads(pickle.dumps(batch))
    assert batch != batch[:2]
    motif = congrust.MotifMatch(
        0.0, 0.0, 0.0, np.eye(3), np.zeros(3), np.zeros(3), False, [1, 0], [2], None, False
    )
    assert motif == pickle.loads(pickle.dumps(motif))
    assert motif != dataclasses.replace(motif, inverted=True)
    common = congrust.CommonMatch(
        0.0, 0.0, 0.0, np.eye(3), np.zeros(3), np.zeros(3), False, [0], [1], [], [0], None, None, 0.1
    )
    assert common == pickle.loads(pickle.dumps(common))
    assert common != dataclasses.replace(common, tolerance=0.2)


@pytest.mark.parametrize(
    "changes",
    [
        {"permutation": [1, 1]},
        {"permutation": [2, 0]},
        {"unmatched": [0, 3]},
        {"images": np.zeros((3, 3), int)},
        {"permutation": [[1, 0]]},
        {"images": np.zeros((2, 3))},
    ],
)
def test_motif_match_rejects_inconsistent_indices(changes):
    fields: dict[str, Any] = dict(
        distance=0.0, rmsd=0.0, max_deviation=0.0, rotation=np.eye(3), translation=np.zeros(3),
        matched_centroid=np.zeros(3), inverted=False, permutation=[1, 0], unmatched=[2],
        images=None, swapped=False,
    )
    congrust.MotifMatch(**fields)
    with pytest.raises(congrust.Error):
        congrust.MotifMatch(**{**fields, **changes})


@pytest.mark.parametrize(
    "changes",
    [
        {"pairs_b": [1, 1]},
        {"unmatched_a": [1]},
        {"unmatched_b": [3]},
        {"images": np.zeros((3, 3), int), "periodic": "a"},
    ],
)
def test_common_match_rejects_inconsistent_indices(changes):
    fields: dict[str, Any] = dict(
        distance=0.0, rmsd=0.0, max_deviation=0.0, rotation=np.eye(3), translation=np.zeros(3),
        matched_centroid=np.zeros(3), inverted=False, pairs_a=[0, 1], pairs_b=[1, 0],
        unmatched_a=[2], unmatched_b=[], images=None, periodic=None, tolerance=0.1,
    )
    congrust.CommonMatch(**fields)
    with pytest.raises(congrust.Error):
        congrust.CommonMatch(**{**fields, **changes})


def test_match_apply_accepts_partially_periodic_atoms():
    ase = pytest.importorskip("ase")
    atoms = ase.Atoms(
        "H3", positions=[[0, 0, 0], [1, 0, 0], [0, 2, 0]], cell=[3.0, 3.0, 3.0],
        pbc=[True, False, True],
    )
    shift = [5.0, 0.0, 0.0]
    motif = congrust.MotifMatch(
        0.0, 0.0, 0.0, np.eye(3), shift, np.zeros(3), False, [0, 1], [2], None, False
    )
    common = congrust.CommonMatch(
        0.0, 0.0, 0.0, np.eye(3), shift, np.zeros(3), False, [0, 1], [0, 1], [2], [2], None, None, 0.1
    )
    for match in (motif, common):
        moved = match.apply(atoms)
        np.testing.assert_allclose(moved.positions, atoms.positions + shift)
        assert moved.pbc.tolist() == [True, False, True]


def test_constructors_check_permutation_bound():
    base: dict[str, Any] = dict(
        distance=0.0, rmsd=0.0, max_deviation=0.0, rotation=np.eye(3), translation=np.zeros(3),
        inverted=False,
    )
    with pytest.raises(congrust.Error, match="permutation"):
        congrust.Alignment(**base, permutation=[99, 0])


def test_alignment_cell_comparison_is_symmetric():
    edge = 1.000105e-4
    pair = (np.eye(3) * 10.0, np.eye(3) * (10.0 + edge))
    for own, other in (pair, pair[::-1]):
        alignment = congrust.Alignment(
            0.0, 0.0, 0.0, np.eye(3), np.zeros(3), False, [0, 1], cell=own
        )
        alignment.apply(congrust.Structure(np.zeros((2, 3)), cell=other))


def test_apply_on_atoms_validates_positions_and_pbc():
    ase = pytest.importorskip("ase")
    alignment = congrust.Alignment(
        0.0, 0.0, 0.0, np.eye(3), np.zeros(3), False, [0, 1], cell=np.eye(3) * 5.0
    )
    nan = ase.Atoms("H2", positions=[[0, 0, 0], [np.nan, 0, 0]])
    with pytest.raises(congrust.Error, match="NaN"):
        alignment.apply(nan)
    mixed = ase.Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]], cell=[9, 9, 9], pbc=[True, False, True])
    with pytest.raises(congrust.Error, match="partially periodic"):
        alignment.apply(mixed)


def test_alignments_scalar_index_edges_and_equality(rng):
    reference = rng.normal(size=(8, 3))
    batch = congrust.IterativeAlign().align_many(reference, [reference, reference + 1.0])
    assert not batch[np.array(0)].rotation.flags.writeable
    for flag in (True, np.True_):
        with pytest.raises(congrust.Error, match="boolean"):
            batch[flag]
    kw = dict(
        distance=np.zeros(3), rmsd=np.zeros(3), max_deviation=np.zeros(3), inverted=None,
        source=np.zeros(3, np.uint8), lower_bound=np.zeros(3), certified=np.zeros(3, bool),
    )
    by_name = congrust.Alignments(**kw, method=np.array(["b", "a", "b"]))
    by_code = congrust.Alignments(
        **kw, method_code=np.array([0, 1, 0], np.uint8), method_names=("b", "a")
    )
    assert by_name == by_code
