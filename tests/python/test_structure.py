import copy
import dataclasses
import pickle
import subprocess
import sys

import numpy as np
import pytest

import congrust
from conftest import present
from congrust._structure import as_structure

POSITIONS = np.arange(12.0).reshape(4, 3)


def test_error_is_a_value_error():
    assert issubclass(congrust.Error, ValueError)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"positions": np.zeros((4, 2))},
        {"positions": np.zeros(3)},
        {"positions": np.zeros((0, 3))},
        {"positions": [[np.nan, 0, 0]]},
        {"positions": [[np.inf, 0, 0]]},
        {"positions": POSITIONS, "labels": ["a", "b", "c"]},
        {"positions": POSITIONS, "labels": ["a", "b", 1, 2]},
        {"positions": POSITIONS, "labels": "abcd"},
        {"positions": POSITIONS, "labels": [1.5, 2.5, 3.5, 4.5]},
        {"positions": POSITIONS, "weights": [1.0, 2.0, 3.0]},
        {"positions": POSITIONS, "weights": [1.0, 0.0, 1.0, 1.0]},
        {"positions": POSITIONS, "weights": [1.0, -1.0, 1.0, 1.0]},
        {"positions": POSITIONS, "weights": [1.0, np.nan, 1.0, 1.0]},
        {"positions": POSITIONS, "cell": np.ones((2, 2))},
        {"positions": POSITIONS, "cell": [[1.0, 0.5, 0.0], [2.0, 1.0, 0.0], [3.0, 1.5, 0.0]]},
        {"positions": POSITIONS, "cell": [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 1.0]]},
        {"positions": POSITIONS, "cell": [1.0, 0.0, 1.0]},
    ],
)
def test_invalid_structure_raises_error(kwargs):
    with pytest.raises(congrust.Error):
        congrust.Structure(**kwargs)


@pytest.mark.parametrize(
    "labels",
    [["a", "b", "a", "b"], np.array(["a", "b", "a", "b"]), [1, 2, 1, 2], np.array([1, 2, 1, 2], dtype=np.int32),
     np.array([1, 2, 1, 2], dtype=np.uint8)],
)
def test_labels_all_str_or_all_int(labels):
    s = congrust.Structure(POSITIONS, labels)
    assert present(s.labels).dtype.kind in "Uiu" and len(present(s.labels)) == 4


def test_triclinic_cell_is_kept():
    tri = np.array([[10.0, 0.0, 0.0], [3.0, 9.0, 0.0], [1.0, 2.0, 8.0]])
    np.testing.assert_array_equal(congrust.Structure(POSITIONS, cell=tri).cell, tri)


def test_cell_diagonal_is_stored_as_matrix():
    s = congrust.Structure(POSITIONS, cell=[2.0, 3.0, 4.0])
    np.testing.assert_array_equal(s.cell, np.diag([2.0, 3.0, 4.0]))


def test_structure_is_immutable_and_copies_input():
    source = POSITIONS.copy()
    s = congrust.Structure(source, ["a", "b", "a", "b"], [1.0, 2.0, 1.0, 2.0], np.eye(3))
    source[0, 0] = 99.0
    assert s.positions[0, 0] == 0.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.positions = source  # type: ignore[misc]
    for name in ("positions", "labels", "weights", "cell"):
        with pytest.raises(ValueError):
            getattr(s, name)[0] = getattr(s, name)[1]


def test_as_structure_accepts_arrays_and_structures():
    s = congrust.Structure(POSITIONS)
    assert as_structure(s) is s
    assert as_structure(POSITIONS.tolist()).labels is None
    with pytest.raises(congrust.Error, match="target"):
        as_structure(np.zeros((3, 2)), "target")


def test_congrust_does_not_import_ase():
    code = "import sys, congrust; congrust.Structure([[0, 0, 0]]); assert 'ase' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


class TestFromAse:
    ase = pytest.importorskip("ase")

    def atoms(self, **kwargs):
        return self.ase.Atoms("OH2", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], **kwargs)

    def test_errors_name_the_input(self):
        with pytest.raises(congrust.Error, match="ase.Atoms"):
            congrust.Structure.from_ase(None)  # type: ignore[arg-type]
        bad = self.atoms()
        bad.positions[0, 0] = np.nan
        with pytest.raises(congrust.Error, match=r"^targets\[1\]: .*NaN"):
            as_structure(bad, "targets[1]")

    def test_symbols_cell_and_masses(self):
        atoms = self.atoms(cell=[3.0, 4.0, 5.0], pbc=True)
        s = congrust.Structure.from_ase(atoms)
        assert list(present(s.labels)) == ["O", "H", "H"]
        np.testing.assert_array_equal(s.cell, np.diag([3.0, 4.0, 5.0]))
        assert s.weights is None
        np.testing.assert_array_equal(
            congrust.Structure.from_ase(atoms, weights="masses").weights, atoms.get_masses()
        )
        np.testing.assert_array_equal(
            congrust.Structure.from_ase(atoms, weights=[1, 2, 3]).weights, [1.0, 2.0, 3.0]
        )
        assert as_structure(atoms).cell is not None

    def test_cell_only_with_full_pbc(self):
        assert congrust.Structure.from_ase(self.atoms(cell=[3.0, 4.0, 5.0])).cell is None
        with pytest.raises(congrust.Error, match="partially periodic"):
            congrust.Structure.from_ase(self.atoms(cell=[3.0, 4.0, 5.0], pbc=[True, False, True]))

    def test_unknown_weights_string(self):
        with pytest.raises(congrust.Error):
            congrust.Structure.from_ase(self.atoms(), weights="mass")


def test_structure_has_slots_and_round_trips():
    s = congrust.Structure(POSITIONS, ["a", "b", "a", "b"], cell=[5.0, 5.0, 5.0])
    assert not hasattr(s, "__dict__")
    assert [f.name for f in dataclasses.fields(s)] == ["positions", "labels", "weights", "cell"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.labels = None  # type: ignore[misc]
    for t in (pickle.loads(pickle.dumps(s)), copy.deepcopy(s), dataclasses.replace(s, weights=np.ones(4))):
        assert list(present(t.labels)) == ["a", "b", "a", "b"]
        assert present(t._codes)[1] == ["a", "b"]
        assert not t.positions.flags.writeable
    assert congrust.Structure(POSITIONS)._codes is None


@pytest.mark.parametrize("make", [
    lambda: congrust.Structure([[1 + 2j, 0, 0], [0, 1, 0]]),  # type: ignore[arg-type]
    lambda: congrust.Structure(POSITIONS, weights=np.ones(4, dtype=complex)),
    lambda: congrust.Structure(POSITIONS, cell=np.eye(3) * (1 + 1j)),
    lambda: congrust.Structure([[2**1100, 0, 0], [0, 0, 0]]),
    lambda: congrust.linear_assignment(np.eye(2, dtype=complex)),
    lambda: congrust.IterativeAlign().align_many(POSITIONS, [POSITIONS + 1j]),
    lambda: congrust.kabsch(POSITIONS, POSITIONS.astype(complex)),
    lambda: congrust.SphericalAlign(scale=np.complex128(0.8 + 2j)),  # type: ignore[arg-type]
])
def test_complex_and_overflowing_numbers_raise_error(make):
    with pytest.raises(congrust.Error):
        make()
