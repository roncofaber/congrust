"""The structure input type and conversion of the accepted input kinds."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any, Protocol, TypeGuard, Union, cast

import numpy as np
from numpy.typing import ArrayLike

from ._errors import Error

__all__ = ["AtomsLike", "Structure", "StructureLike"]


class AtomsLike(Protocol):
    """The part of `ase.Atoms` that is read."""

    def get_positions(self) -> Any: ...

    def get_pbc(self) -> Any: ...

    def get_cell(self) -> Any: ...

    def get_chemical_symbols(self) -> list[str]: ...

    def get_masses(self) -> Any: ...


def _readonly(a):
    a.setflags(write=False)
    return a


def _real_array(x, name, expected="a numeric array", copy=True, hint=""):
    """`x` as a float64 array; complex input and values too large for a float raise `Error`."""
    try:
        raw = np.asarray(x)
    except (TypeError, ValueError):
        raw = None
    if raw is not None and raw.dtype.kind == "c":
        raise Error(f"{name} must be real, got complex values{hint}")
    try:
        if raw is None:
            raw = x
        return np.array(raw, dtype=np.float64) if copy else np.asarray(raw, dtype=np.float64)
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


def _same(a, b):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)) or a.shape != b.shape:
            return False
        if (a.dtype.kind == "U") != (b.dtype.kind == "U"):
            return False
        return bool(np.array_equal(a, b, equal_nan=a.dtype.kind in "fc" and b.dtype.kind in "fc"))
    if isinstance(a, float) and isinstance(b, float) and a != a and b != b:
        return True
    return bool(a == b)


_ATOMS_READS = ("get_positions", "get_pbc", "get_cell", "get_chemical_symbols")


def _atoms_cell(atoms):
    """The cell of an `ase.Atoms` when `pbc` is all true, None when all false; mixed `pbc` raises `Error`."""
    pbc = np.asarray(atoms.get_pbc())
    if pbc.all():
        return np.asarray(atoms.get_cell()[:], dtype=np.float64)
    if pbc.any():
        raise Error(f"partially periodic structures are not supported (pbc={pbc.tolist()})")
    return None


class _Reducible:
    """Pickles and copies through the constructor so that arrays come back read-only, and compares by value."""

    __slots__ = ()
    __hash__ = None  # type: ignore[assignment]

    def __reduce__(self):
        return (type(self), tuple(getattr(self, f.name) for f in fields(self)))

    def __eq__(self, other):
        if type(other) is not type(self):
            return NotImplemented
        return all(_same(getattr(self, f.name), getattr(other, f.name)) for f in fields(self))


class _Cached(_Reducible):
    """Holds the label encoding computed once per structure; a base class so that slots on the dataclass stay possible."""

    __slots__ = ("_codes",)

    _codes: tuple[np.ndarray, list[Any]] | None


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

    if TYPE_CHECKING:

        def __init__(
            self, positions: ArrayLike, labels: Sequence[str] | Sequence[int] | ArrayLike | None = None,
            weights: ArrayLike | None = None, cell: ArrayLike | None = None,
        ) -> None: ...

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

    def __len__(self) -> int:
        return len(self.positions)

    def __repr__(self) -> str:
        extras = [
            name for name in ("labels", "weights", "cell") if getattr(self, name) is not None
        ]
        return f"Structure(n={len(self)}, {', '.join(extras) if extras else 'positions only'})"

    @classmethod
    def from_ase(cls, atoms: AtomsLike, weights: Any = None) -> Structure:
        """A structure from an `ase.Atoms`.

        Chemical symbols become labels. The cell is taken only when `pbc` is all true (none when
        all false; mixed `pbc` raises). `weights` is `None`, `"masses"` or an array.
        """
        if not all(callable(getattr(atoms, m, None)) for m in _ATOMS_READS):
            raise Error(f"atoms must be an ase.Atoms, got {type(atoms).__name__}")
        cell = _atoms_cell(atoms)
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


StructureLike = Union[Structure, ArrayLike, AtomsLike]


def _is_atoms(x: Any) -> TypeGuard[AtomsLike]:
    ase = sys.modules.get("ase")
    return ase is not None and isinstance(x, getattr(ase, "Atoms", ()))


def as_structure(x: StructureLike, name: str = "structure") -> Structure:
    """A `Structure` from a `Structure`, an (n, 3) array-like or an `ase.Atoms`."""
    if isinstance(x, Structure):
        return x
    try:
        if _is_atoms(x):
            return Structure.from_ase(cast(AtomsLike, x))
        return Structure(cast(Any, x))
    except Error as e:
        raise Error(f"{name}: {e}") from None
