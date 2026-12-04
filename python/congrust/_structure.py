"""The structure input type and conversion of the accepted input kinds."""

from __future__ import annotations

import sys
from dataclasses import dataclass, fields

import numpy as np

from ._errors import Error

__all__ = ["Structure"]


def _readonly(a):
    a.setflags(write=False)
    return a


def _real_array(x, name, expected="a numeric array", copy=True):
    """`x` as a float64 array; complex input and values too large for a float raise `Error`."""
    try:
        complex_input = np.iscomplexobj(x)
    except (TypeError, ValueError):
        complex_input = False
    if complex_input:
        raise Error(f"{name} must be real, got complex values")
    try:
        return np.array(x, dtype=np.float64) if copy else np.asarray(x, dtype=np.float64)
    except OverflowError:
        raise Error(f"{name} contains a value too large for a float") from None
    except (TypeError, ValueError) as e:
        raise Error(f"{name} must be {expected}: {e}") from None


def _flag(value, name):
    if not isinstance(value, (bool, np.bool_)):
        raise Error(f"{name} must be a bool, got {value!r}")
    return bool(value)


def _positions(x, name="positions"):
    a = _real_array(x, name)
    if a.ndim != 2 or a.shape[1] != 3:
        raise Error(f"{name} must have shape (n, 3), got {a.shape}")
    if a.shape[0] == 0:
        raise Error(f"{name} is empty")
    if not np.isfinite(a).all():
        raise Error(f"{name} contains NaN or infinity")
    return a


def _lattice_array(cell, name="cell"):
    a = _real_array(cell, name)
    if a.shape == (3,):
        a = np.diag(a)
    if a.shape != (3, 3):
        raise Error(f"{name} must be a (3, 3) array of lattice rows or a length-3 diagonal, got shape {a.shape}")
    if not np.isfinite(a).all():
        raise Error(f"{name} contains NaN or infinity")
    lengths = np.linalg.norm(a, axis=1)
    if not (lengths > 0).all() or abs(np.linalg.det(a)) <= 1e-12 * lengths.prod():
        raise Error(f"{name} must be a non-singular lattice")
    return a


def _cell_array(cell, name="cell"):
    a = _lattice_array(cell, name)
    diagonal = np.diag(a)
    if not (diagonal > 0).all():
        raise Error(f"{name} must have positive lengths on its diagonal")
    if np.abs(a - np.diag(diagonal)).max() > 1e-9 * diagonal.max():
        raise Error(f"{name} must be orthorhombic (zero off-diagonal entries)")
    return a


def _label_array(labels, n):
    if isinstance(labels, (str, bytes)):
        raise Error("labels must be a sequence of labels, not a single string")
    try:
        items = list(labels)
    except TypeError:
        raise Error(f"labels must be a sequence of str or int, got {labels!r}") from None
    if len(items) != n:
        raise Error(f"labels has {len(items)} entries for {n} atoms")
    if all(isinstance(i, (str, np.str_)) for i in items):
        return np.array([str(i) for i in items], dtype=str)
    if all(isinstance(i, (int, np.integer)) and not isinstance(i, (bool, np.bool_)) for i in items):
        try:
            return np.array(items, dtype=np.int64)
        except OverflowError:
            raise Error("integer labels must fit in 64 bits") from None
    raise Error("labels must be all str or all int (no mixing, no other types)")


def _encode_labels(labels):
    """Per-atom indices in order of first appearance and the distinct labels, as the extension takes them."""
    seen = {}
    ids = np.fromiter(
        (seen.setdefault(x, len(seen)) for x in labels.tolist()), dtype=np.uint32, count=len(labels)
    )
    return _readonly(ids), list(seen)


def _weight_array(weights, n):
    a = _real_array(weights, "weights")
    if a.shape != (n,):
        raise Error(f"weights must have shape ({n},), got {a.shape}")
    if not (np.isfinite(a).all() and (a > 0).all()):
        raise Error("weights must be positive and finite")
    return a


class _Reducible:
    """Pickles and copies through the constructor so that arrays come back read-only."""

    __slots__ = ()

    def __reduce__(self):
        return (type(self), tuple(getattr(self, f.name) for f in fields(self)))


class _Cached(_Reducible):
    """Holds the label encoding computed once per structure; a base class so that slots on the dataclass stay possible."""

    __slots__ = ("_codes",)


@dataclass(frozen=True, slots=True, eq=False)
class Structure(_Cached):
    """Atomic positions with optional per-atom labels, weights and a periodic cell.

    `positions` is an (n, 3) array in the unit of the caller. `labels` is a length-n sequence of
    all-str or all-int values: atoms only pair within equal labels. `weights` is a length-n array of
    positive finite values (constant within a label for the aligners). `cell` is a (3, 3) array
    of lattice rows or a length-3 diagonal, stored as (3, 3); any non-singular lattice is
    accepted, but `PeriodicAlign` needs an orthorhombic one.
    All arrays are copied and read-only.
    """

    positions: np.ndarray
    labels: np.ndarray | None = None
    weights: np.ndarray | None = None
    cell: np.ndarray | None = None

    def __post_init__(self):
        object.__setattr__(self, "_codes", None)
        positions = _positions(self.positions)
        n = len(positions)
        object.__setattr__(self, "positions", _readonly(positions))
        if self.labels is not None:
            labels = _readonly(_label_array(self.labels, n))
            object.__setattr__(self, "labels", labels)
            object.__setattr__(self, "_codes", _encode_labels(labels))
        if self.weights is not None:
            object.__setattr__(self, "weights", _readonly(_weight_array(self.weights, n)))
        if self.cell is not None:
            object.__setattr__(self, "cell", _readonly(_lattice_array(self.cell)))

    def __len__(self):
        return len(self.positions)

    def __repr__(self):
        extras = [
            name for name in ("labels", "weights", "cell") if getattr(self, name) is not None
        ]
        return f"Structure(n={len(self)}, {', '.join(extras) if extras else 'positions only'})"

    @classmethod
    def from_ase(cls, atoms, weights=None) -> Structure:
        """A structure from an `ase.Atoms`.

        Chemical symbols become labels. The cell is taken only when `pbc` is all true (none when
        all false; mixed `pbc` raises). `weights` is `None`, `"masses"` or an array.
        """
        pbc = np.asarray(atoms.get_pbc())
        if pbc.all():
            cell = np.asarray(atoms.get_cell()[:], dtype=np.float64)
        elif not pbc.any():
            cell = None
        else:
            raise Error(f"partially periodic structures are not supported (pbc={pbc.tolist()})")
        if isinstance(weights, str):
            if weights != "masses":
                raise Error(f'weights must be None, "masses" or an array, got {weights!r}')
            weights = atoms.get_masses()
        return cls(
            np.asarray(atoms.get_positions(), dtype=np.float64),
            np.array(atoms.get_chemical_symbols(), dtype=str),
            weights,
            cell,
        )


def _is_atoms(x) -> bool:
    ase = sys.modules.get("ase")
    return ase is not None and isinstance(x, getattr(ase, "Atoms", ()))


def as_structure(x, name="structure") -> Structure:
    """A `Structure` from a `Structure`, an (n, 3) array-like or an `ase.Atoms`."""
    if isinstance(x, Structure):
        return x
    if _is_atoms(x):
        return Structure.from_ase(x)
    try:
        return Structure(x)
    except Error as e:
        raise Error(f"{name}: {e}") from None
