"""Immutable result types."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import MISSING, dataclass, fields
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike

from ._errors import Error
from ._structure import (
    Structure,
    StructureLike,
    _atoms_cell,
    _flag,
    _is_atoms,
    _lattice_array,
    _positions,
    _readonly,
    _real_array,
    _Reducible,
    _same,
    as_structure,
)

__all__ = ["Alignment", "Alignments", "CommonMatch", "MotifMatch", "SOURCES"]

SOURCES = (
    "principal_axes", "identity", "grid_peak", "grid_peak_refined", "frame", "fallback",
    "direct", "clique", "branch_bound", "translation_peak",
)
FALLBACK = SOURCES.index("fallback")


def _array(x, name, dtype, shape=None, trailing=None):
    if np.dtype(dtype) == np.float64:
        a = _real_array(x, name, "a float64 array")
    else:
        try:
            a = np.array(x, dtype=dtype)
        except (TypeError, ValueError, OverflowError) as e:
            raise Error(f"{name} must be a {np.dtype(dtype).name} array: {e}") from None
    if shape is not None and a.shape != shape:
        raise Error(f"{name} must have shape {shape}, got {a.shape}")
    if trailing is not None and a.shape[a.ndim - len(trailing):] != trailing:
        raise Error(f"{name} must end in shape {trailing}, got {a.shape}")
    return _readonly(a)


def _bools(x, name, shape):
    try:
        raw = np.asarray(x)
    except (TypeError, ValueError) as e:
        raise Error(f"{name} must be a bool array: {e}") from None
    if raw.size and raw.dtype != np.bool_:
        raise Error(f"{name} must be a bool array")
    return _array(raw if raw.size else raw.astype(bool), name, bool, shape)


def _integers(x, name, dtype):
    """`x` as an integer array that fits `dtype`; floats and bools raise `Error` instead of being cast."""
    try:
        raw = np.asarray(x)
    except (TypeError, ValueError):
        raise Error(f"{name} must be an integer array") from None
    if raw.size and raw.dtype.kind not in "iu":
        raise Error(f"{name} must be an integer array")
    info = np.iinfo(dtype)
    if raw.size and (raw.min() < info.min or raw.max() > info.max):
        raise Error(f"{name} contains an index out of range")
    return raw


def _indices(x, name):
    return _array(_integers(x, name, np.uint32), name, np.uint32)


def _cells_agree(a, b):
    return bool((np.abs(a - b) <= 1e-8 + 1e-5 * np.maximum(np.abs(a), np.abs(b))).all())


def _check_bound(a, bound, name):
    if a.size and a.max() >= bound:
        raise Error(f"{name} contains the index {a.max()} but only {bound} atoms are available")


def _put(obj, **values):
    for key, value in values.items():
        object.__setattr__(obj, key, value)


def _source(name):
    if name not in SOURCES:
        raise Error(f"source must be one of {SOURCES}, got {name!r}")
    return name


def _trusted(cls, **values):
    """An instance built from arrays the extension just produced, without validation or copies."""
    obj = object.__new__(cls)
    for f in fields(cls):
        if f.name not in values:
            if f.default is MISSING:
                raise Error(f"internal error: {cls.__name__} was built without the field {f.name}")
            values[f.name] = f.default
    _put(obj, **values)
    return obj


def _restore(cls, values):
    return cls(**values)


def _frozen(a, shape=None):
    a.setflags(write=False)
    return a if shape is None else a.reshape(shape)


def _transform(rotation, translation, inverted, permutation, points, cell):
    """Absolute transform, broadcasting over leading dimensions of the alignment arrays."""
    n = permutation.shape[-1]
    if points.shape[-2] != n:
        raise Error(f"target has {points.shape[-2]} atoms, expected {n}")
    index = permutation.astype(np.intp)
    if index.size and index.max() >= n:
        raise Error(f"permutation contains the index {index.max()} for {n} atoms")
    picked = np.take_along_axis(points, index[..., None], axis=-2)
    sign = np.where(inverted, -1.0, 1.0)[..., None, None]
    out = sign * (picked @ np.swapaxes(rotation, -1, -2)) + translation[..., None, :]
    if cell is not None:
        if _is_positive_diagonal(cell):
            length = np.diagonal(cell)
            f = out / length
            f = f - np.floor(f)
            f = np.where(f >= 1.0, 0.0, f)
            out = f * length
        else:
            f = out @ np.linalg.inv(cell)
            f = f - np.floor(f)
            f = np.where(f >= 1.0, 0.0, f)
            out = f @ cell
    return out


def _is_positive_diagonal(cell):
    return not (cell - np.diag(np.diagonal(cell))).any() and (np.diagonal(cell) > 0).all()


def _atom_count(x, name):
    return len(x) if _is_atoms(x) else len(as_structure(x, name).positions)


def _check_split(taken, rest, taken_name, rest_name):
    for a, name in ((taken, taken_name), (rest, rest_name)):
        if a.ndim != 1:
            raise Error(f"{name} must be 1-D, got shape {a.shape}")
    together = np.sort(np.concatenate([taken, rest]).astype(np.int64))
    if not (together == np.arange(together.size)).all():
        raise Error(f"{taken_name} and {rest_name} must together list every atom index exactly once")


def _check_images(images, count, name):
    if images is not None and (images.ndim != 2 or len(images) != count):
        raise Error(f"images must have shape ({count}, 3), one row per {name}, got {images.shape}")


def _check_permutation(permutation):
    n = permutation.shape[-1]
    if not (np.sort(permutation, axis=-1) == np.arange(n)).all():
        raise Error(f"permutation must hold each index 0 to {n - 1} exactly once")


def _apply_one(transform, x, permutation, name="target"):
    """Applies `transform(points)` to an array, `Structure` or `Atoms`, keeping the kind."""
    if isinstance(x, Structure):
        moved = transform(x.positions)
        return Structure(
            moved,
            None if x.labels is None else x.labels[permutation],
            None if x.weights is None else x.weights[permutation],
            x.cell,
        )
    if _is_atoms(x):
        moved = transform(_positions(x.get_positions(), name))
        out = x[permutation.astype(np.intp)]
        out.set_positions(moved, apply_constraint=False)
        return out
    return transform(as_structure(x, name).positions)


@dataclass(frozen=True, slots=True, eq=False)
class Alignment(_Reducible):
    """Result of aligning one target onto one reference.

    `aligned = s * target[permutation] @ rotation.T + translation`, with `s = -1` if `inverted`;
    periodic results (`cell` is not None) wrap the result into the cell. `distance` is
    `sqrt(sum w_i |d_i|^2)`, `rmsd = sqrt(sum w_i |d_i|^2 / sum w_i)` and `max_deviation` the largest
    single-atom deviation (minimum image when periodic). `source` and `source_rank` name the
    winning start (one of `SOURCES`, rank -1 when not applicable); `method` is the class name of
    the method that produced the result (the winning member for `BestOf`). `lower_bound` is a
    proven lower bound on `distance` or None, and `certified` says `distance` is within the
    method's tolerance of it. All arrays are read-only.
    """

    distance: float
    rmsd: float
    max_deviation: float
    rotation: np.ndarray
    translation: np.ndarray
    inverted: bool
    permutation: np.ndarray
    source: str = "identity"
    source_rank: int = -1
    lower_bound: float | None = None
    certified: bool = False
    method: str = ""
    cell: np.ndarray | None = None

    if TYPE_CHECKING:

        def __init__(
            self, distance: float, rmsd: float, max_deviation: float, rotation: ArrayLike,
            translation: ArrayLike, inverted: bool, permutation: ArrayLike,
            source: str = "identity", source_rank: int = -1, lower_bound: float | None = None,
            certified: bool = False, method: str = "", cell: ArrayLike | None = None,
        ) -> None: ...

    def __post_init__(self):
        _put(
            self,
            distance=float(self.distance),
            rmsd=float(self.rmsd),
            max_deviation=float(self.max_deviation),
            rotation=_array(self.rotation, "rotation", np.float64, (3, 3)),
            translation=_array(self.translation, "translation", np.float64, (3,)),
            inverted=_flag(self.inverted, "inverted"),
            permutation=_indices(self.permutation, "permutation"),
            source=_source(self.source),
            source_rank=int(self.source_rank),
            lower_bound=None if self.lower_bound is None else float(self.lower_bound),
            certified=_flag(self.certified, "certified"),
            method=str(self.method),
            cell=None if self.cell is None else _readonly(_lattice_array(self.cell)),
        )
        if self.permutation.ndim != 1:
            raise Error(f"permutation must be 1-D, got shape {self.permutation.shape}")
        _check_bound(self.permutation, self.permutation.size, "permutation")
        _check_permutation(self.permutation)

    @classmethod
    def _from_core(cls, distance, rmsd, max_deviation, rotation, translation, inverted,
                   permutation, source, source_rank, lower_bound, certified, method, cell):
        return _trusted(
            cls, distance=distance, rmsd=rmsd, max_deviation=max_deviation,
            rotation=_frozen(rotation), translation=_frozen(translation), inverted=inverted,
            permutation=_frozen(permutation), source=source, source_rank=source_rank,
            lower_bound=lower_bound, certified=certified, method=method,
            cell=None if cell is None else _frozen(np.array(cell, dtype=np.float64)),
        )

    @property
    def periodic(self) -> bool:
        return self.cell is not None

    def apply(self, x: StructureLike) -> Any:
        """Moves `x` (an (n, 3) array, a `Structure` or an `ase.Atoms`) onto the reference.

        The result is of the kind given: an array, a `Structure` with positions, labels and
        weights in the aligned order, or an `Atoms` copy with every per-atom array reordered
        and info, cell and pbc kept. The input is not modified.
        """
        def move(points):
            return _transform(
                self.rotation, self.translation, np.bool_(self.inverted), self.permutation,
                points, self.cell,
            )
        if self.cell is not None:
            other = x.cell if isinstance(x, Structure) else _atoms_cell(x) if _is_atoms(x) else None
            if other is not None and not _cells_agree(other, self.cell):
                raise Error("the target's cell differs from the cell of this periodic alignment")
        return _apply_one(move, x, self.permutation)

    def inverse(self) -> Alignment:
        """The alignment of the reference onto the target that undoes this one.

        Rotation is transposed, inversion kept, `translation = -s R^T t` (wrapped along each cell
        vector when periodic) and the permutation inverted; the metrics are those of the original.
        """
        r, t = self.rotation, self.translation
        s = -1.0 if self.inverted else 1.0
        translation = -s * (r[0] * t[0] + r[1] * t[1] + r[2] * t[2])
        if self.cell is not None:
            if _is_positive_diagonal(self.cell):
                length = np.diagonal(self.cell)
                f = translation / length
                f = f - np.floor(f + 0.5)
                f = np.where(f >= 0.5, f - 1.0, f)
                translation = f * length
            else:
                f = translation @ np.linalg.inv(self.cell)
                f = f - np.floor(f + 0.5)
                f = np.where(f >= 0.5, f - 1.0, f)
                translation = f @ self.cell
        inverse = np.empty_like(self.permutation)
        inverse[self.permutation] = np.arange(self.permutation.size, dtype=np.uint32)
        return Alignment(
            self.distance, self.rmsd, self.max_deviation, r.T, translation, self.inverted,
            inverse, self.source, self.source_rank, self.lower_bound, self.certified,
            self.method, self.cell,
        )

    def __repr__(self) -> str:
        return f"Alignment(distance={self.distance:.6g}, inverted={self.inverted}, method={self.method!r})"


@dataclass(frozen=True, slots=True, eq=False)
class Alignments(_Reducible):
    """Results of aligning many targets, one array per field with leading shape `shape`.

    `shape` is `(B,)` for `align_many` and `(A, B)` (references by targets) for `pairwise`.
    `source` holds uint8 codes into `SOURCES`; `method_code` holds uint8 codes into `method_names` and
    `method` builds the array of class names on access;
    `lower_bound` is NaN where no bound is proven. `rotation`, `translation`, `permutation` (uint32),
    and `source_rank` are None for distances-only runs, which hold `distance`, `rmsd`,
    `max_deviation`, `source` and the certificate only; a full result costs about
    `(12 * 8 + 4 * n_atoms)` bytes per pair on top. Indexing with integers returns an
    `Alignment` (a row of a 2-D result is an `Alignments`), iteration runs over the first axis.
    Integer and slice indices return read-only views that keep the parent's arrays alive; use
    fancy indexing for an independent result. `method` builds the names array on every access, so
    in a loop bind it once (`names = batch.method`).
    """

    distance: np.ndarray
    rmsd: np.ndarray
    max_deviation: np.ndarray
    inverted: np.ndarray | None
    source: np.ndarray
    lower_bound: np.ndarray
    certified: np.ndarray
    rotation: np.ndarray | None = None
    translation: np.ndarray | None = None
    permutation: np.ndarray | None = None
    source_rank: np.ndarray | None = None
    cell: np.ndarray | None = None
    method_code: np.ndarray | None = None
    method_names: tuple = ()

    def __init__(self, distance, rmsd, max_deviation, inverted, source, lower_bound, certified,
                 method=None, rotation=None, translation=None, permutation=None,
                 source_rank=None, cell=None, method_code=None, method_names=()):
        named = len(method_names) > 0
        if method is not None and (method_code is not None or named):
            raise Error("pass either method or method_code with method_names, not both")
        if method is None and (
            (named and method_code is None)
            or (method_code is not None and not named and np.size(method_code))
        ):
            raise Error("method_code and method_names must be given together")
        _put(
            self, distance=distance, rmsd=rmsd, max_deviation=max_deviation, inverted=inverted,
            source=source, lower_bound=lower_bound, certified=certified, rotation=rotation,
            translation=translation, permutation=permutation, source_rank=source_rank,
            cell=cell, method_code=method_code, method_names=method_names,
        )
        self._validate(method)

    def __eq__(self, other):
        if type(other) is not type(self):
            return NotImplemented
        return all(
            _same(getattr(self, f.name), getattr(other, f.name))
            for f in fields(self) if f.name not in ("method_code", "method_names")
        ) and _same(self.method, other.method)

    def __reduce__(self):
        return (_restore, (type(self), {f.name: getattr(self, f.name) for f in fields(self)}))

    def _validate(self, method):
        distance = _array(self.distance, "distance", np.float64)
        shape = distance.shape
        if not 1 <= len(shape) <= 2:
            raise Error(f"results must have 1 or 2 leading dimensions, got shape {shape}")
        vals = {"distance": distance}
        try:
            raw_source = np.asarray(self.source)
        except (TypeError, ValueError) as e:
            raise Error(f"source must be an integer array: {e}") from None
        if raw_source.size and (
            raw_source.dtype.kind not in "iu"
            or raw_source.min() < 0
            or raw_source.max() >= len(SOURCES)
        ):
            raise Error(f"source must hold integer codes 0 to {len(SOURCES) - 1}")
        for name in ("rmsd", "max_deviation", "lower_bound"):
            vals[name] = _array(getattr(self, name), name, np.float64, shape)
        vals["certified"] = _bools(self.certified, "certified", shape)
        vals["source"] = _array(raw_source, "source", np.uint8, shape)
        if method is not None:
            names, codes = np.unique(_array(method, "method", str, shape), return_inverse=True)
            if len(names) > 256:
                raise Error("method holds more than 256 distinct names")
            vals["method_names"] = tuple(map(str, names))
            vals["method_code"] = _readonly(codes.reshape(shape).astype(np.uint8))
        elif self.method_code is not None:
            names = self.method_names
            if isinstance(names, str) or not all(isinstance(n, str) for n in names):
                raise Error("method_names must be a sequence of str")
            vals["method_names"] = tuple(names)
            code = _array(self.method_code, "method_code", np.uint8, shape)
            if code.size and int(code.max()) >= len(names):
                raise Error(f"method_code must hold codes 0 to {len(names) - 1}")
            vals["method_code"] = code
        else:
            vals["method_names"] = ()
        full = self.rotation is not None
        if full != (self.translation is not None) or full != (self.permutation is not None) \
                or full != (self.inverted is not None):
            raise Error("rotation, translation, inverted and permutation come together")
        if full:
            vals["rotation"] = _array(self.rotation, "rotation", np.float64, shape + (3, 3))
            vals["translation"] = _array(self.translation, "translation", np.float64, shape + (3,))
            vals["inverted"] = _bools(self.inverted, "inverted", shape)
            permutation = _indices(self.permutation, "permutation")
            if permutation.ndim == 0 or permutation.shape[:-1] != shape:
                raise Error(f"permutation must have shape {shape} + (n,), got {permutation.shape}")
            _check_bound(permutation, permutation.shape[-1], "permutation")
            _check_permutation(permutation)
            vals["permutation"] = permutation
        if self.source_rank is not None:
            vals["source_rank"] = _array(self.source_rank, "source_rank", np.int32, shape)
        if self.cell is not None:
            vals["cell"] = _readonly(_lattice_array(self.cell))
        _put(self, **vals)

    @classmethod
    def _from_core(cls, cell, **arrays):
        cell = None if cell is None else _frozen(np.array(cell, dtype=np.float64))
        return _trusted(cls, cell=cell, **arrays)

    @property
    def shape(self) -> tuple:
        return self.distance.shape

    @property
    def method(self) -> np.ndarray | None:
        """Class name of the method behind each pair, built from `method_code` on every access (bind it once in loops)."""
        if self.method_code is None:
            return None
        return _frozen(np.array(self.method_names, dtype=str)[self.method_code])

    @property
    def periodic(self) -> bool:
        return self.cell is not None

    @property
    def fallbacks(self) -> int:
        """Number of pairs whose winning start was a fallback."""
        return int(np.count_nonzero(self.source == FALLBACK))

    def __len__(self) -> int:
        return self.shape[0]

    def __iter__(self) -> Iterator[Any]:
        for i in range(len(self)):
            yield self[i]

    def __getitem__(self, index: Any) -> Any:
        keys = index if isinstance(index, tuple) else (index,)
        if any(k is Ellipsis or k is None for k in keys):
            raise Error("only integer, slice and array indices are supported")
        if any(isinstance(k, (bool, np.bool_)) for k in keys):
            raise Error("a boolean scalar is not a valid index")
        try:
            probe = np.empty(self.shape, dtype=bool)[index]
        except IndexError as e:
            raise IndexError(str(e)) from None
        if probe.ndim == 0:
            if self.rotation is None:
                raise Error("indexing a single result needs a full result, not distances_only")
            def pick(a):
                value = a[index]
                return _frozen(value) if isinstance(value, np.ndarray) else value

            bound = pick(self.lower_bound)
            return _trusted(
                Alignment,
                distance=float(pick(self.distance)), rmsd=float(pick(self.rmsd)),
                max_deviation=float(pick(self.max_deviation)), rotation=pick(self.rotation),
                translation=pick(self.translation), inverted=bool(pick(self.inverted)),
                permutation=pick(self.permutation), source=SOURCES[pick(self.source)],
                source_rank=-1 if self.source_rank is None else int(pick(self.source_rank)),
                lower_bound=None if np.isnan(bound) else float(bound),
                certified=bool(pick(self.certified)),
                method="" if self.method_code is None else self.method_names[pick(self.method_code)],
                cell=self.cell,
            )
        values = {
            f.name: None if getattr(self, f.name) is None
            or f.name in ("cell", "method_names") else getattr(self, f.name)[index]
            for f in fields(self)
        }
        values["cell"] = self.cell
        values["method_names"] = self.method_names
        if all(isinstance(k, (int, np.integer, slice)) and not isinstance(k, bool) for k in keys):
            return _trusted(Alignments, **values)
        return Alignments(**values)

    def apply(self, targets: Any) -> Any:
        """Moves each target with its alignment, as `Alignment.apply`.

        `targets` is an (m, n, 3) array (gives an array of shape `shape + (n, 3)`) or a sequence of
        structure inputs, one per column (gives nested lists of the kind given: `Structure` or
        `Atoms`). For a `(A, B)` result `targets` has `B` entries and entry `b` is moved by every
        alignment of column `b`.
        """
        if self.rotation is None or self.permutation is None:
            raise Error("apply needs a full result, not distances_only")
        n_targets = self.shape[-1]
        n_atoms = self.permutation.shape[-1]
        if not isinstance(targets, np.ndarray):
            if isinstance(targets, (str, bytes)):
                raise Error("targets must be an (m, n, 3) array or a sequence of structures")
            try:
                targets = list(targets)
            except TypeError:
                raise Error("targets must be an (m, n, 3) array or a sequence of structures") from None
            if not targets:
                if n_targets:
                    raise Error(f"targets has 0 entries, expected {n_targets}")
                if len(self.shape) == 1:
                    return np.empty((0, n_atoms, 3))
                return [[] for _ in range(self.shape[0])]
        kinds = not isinstance(targets, np.ndarray) and any(
            isinstance(t, Structure) or _is_atoms(t) for t in targets
        )
        if not kinds:
            stack = _real_array(
                targets, "targets", "an (m, n, 3) array or a sequence of structures", copy=False
            )
            if stack.shape != (n_targets, n_atoms, 3):
                raise Error(
                    f"targets must have shape ({n_targets}, {n_atoms}, 3), got {stack.shape}"
                )
            if not np.isfinite(stack).all():
                raise Error("targets contain NaN or infinity")
            return _transform(
                self.rotation, self.translation, self.inverted, self.permutation,
                stack if len(self.shape) == 1 else stack[None], self.cell,
            )
        targets = list(targets)
        if len(targets) != n_targets:
            raise Error(f"targets has {len(targets)} entries, expected {n_targets}")
        if len(self.shape) == 1:
            return [self[b].apply(t) for b, t in enumerate(targets)]
        return [[self[a, b].apply(t) for b, t in enumerate(targets)] for a in range(self.shape[0])]

    def __repr__(self) -> str:
        return f"Alignments(shape={self.shape})"


def _images(x):
    return _array(_integers(x, "images", np.int32), "images", np.int32, trailing=(3,))


def _side(periodic):
    if periodic not in (None, "a", "b"):
        raise Error(f"periodic must be None, 'a' or 'b', got {periodic!r}")
    return periodic


@dataclass(frozen=True, slots=True, eq=False)
class MotifMatch(_Reducible):
    """Result of matching a smaller structure (the motif) inside a larger one.

    The motif is the reference and the larger structure is moved onto it; `swapped` is true when
    the first argument was the larger one. With `target_u` the target positions unwrapped by
    `images` (the raw positions for a cluster), `aligned[i] = s * target_u[permutation[i]] @
    rotation.T + translation`, `s = -1` if `inverted`. `permutation` holds, for every motif atom, its
    match in the larger structure; `unmatched` lists the other atoms of the larger structure.
    `images` is None for a cluster, else an integer (n_motif, 3) array. `periodic` names the
    argument whose cell was used (`'a'`, `'b'` or None); the motif's own cell is never used.
    The metrics are over the matched atoms. `matched_centroid` is the centroid of the matched atoms
    of the larger structure (unwrapped), before the motion.
    """

    distance: float
    rmsd: float
    max_deviation: float
    rotation: np.ndarray
    translation: np.ndarray
    matched_centroid: np.ndarray
    inverted: bool
    permutation: np.ndarray
    unmatched: np.ndarray
    images: np.ndarray | None
    swapped: bool
    periodic: str | None = None
    source: str = "direct"
    source_rank: int = -1

    if TYPE_CHECKING:

        def __init__(
            self, distance: float, rmsd: float, max_deviation: float, rotation: ArrayLike,
            translation: ArrayLike, matched_centroid: ArrayLike, inverted: bool,
            permutation: ArrayLike, unmatched: ArrayLike, images: ArrayLike | None, swapped: bool,
            periodic: str | None = None, source: str = "direct", source_rank: int = -1,
        ) -> None: ...

    def __post_init__(self):
        _put(
            self,
            distance=float(self.distance),
            rmsd=float(self.rmsd),
            max_deviation=float(self.max_deviation),
            rotation=_array(self.rotation, "rotation", np.float64, (3, 3)),
            translation=_array(self.translation, "translation", np.float64, (3,)),
            matched_centroid=_array(self.matched_centroid, "matched_centroid", np.float64, (3,)),
            inverted=_flag(self.inverted, "inverted"),
            permutation=_indices(self.permutation, "permutation"),
            unmatched=_indices(self.unmatched, "unmatched"),
            images=None if self.images is None else _images(self.images),
            swapped=_flag(self.swapped, "swapped"),
            periodic=_side(self.periodic),
            source=_source(self.source),
            source_rank=int(self.source_rank),
        )
        _check_split(self.permutation, self.unmatched, "permutation", "unmatched")
        _check_images(self.images, len(self.permutation), "motif atom")

    def apply(self, x: StructureLike) -> Any:
        """Moves every atom of the larger structure; not defined for periodic matches."""
        if self.images is not None:
            raise Error("apply is not defined for a periodic match, use matched_positions")
        return _apply_one(self._move, x, np.arange(_atom_count(x, "target")))

    def _move(self, points):
        sign = -1.0 if self.inverted else 1.0
        return sign * (points @ self.rotation.T) + self.translation

    def matched_positions(self, structure: StructureLike) -> np.ndarray:
        """The aligned matched atoms in motif order, unwrapped by `images` when periodic.

        A periodic match needs a `structure` that carries its cell.
        """
        structure = as_structure(structure)
        if len(self.permutation) and self.permutation.max() >= len(structure):
            raise Error(
                f"structure has {len(structure)} atoms but the match uses index "
                f"{self.permutation.max()}"
            )
        picked = structure.positions[self.permutation]
        if self.images is not None:
            if structure.cell is None:
                raise Error("a periodic match needs a structure with a cell to unwrap its atoms")
            picked = picked + self.images @ structure.cell
        return self._move(picked)

    def __repr__(self) -> str:
        return (f"MotifMatch(n_matched={len(self.permutation)}, rmsd={self.rmsd:.6g}, "
                f"inverted={self.inverted}, source={self.source!r})")


@dataclass(frozen=True, slots=True, eq=False)
class CommonMatch(_Reducible):
    """Largest common part of two structures A and B.

    Matched atoms are `pairs_a[k]` and `pairs_b[k]`; B is moved onto A with `s * b @ rotation.T +
    translation` (`s = -1` if `inverted`), the atoms of the periodic side unwrapped by `images`.
    `periodic` names that side (`'a'`, `'b'` or None). `tolerance` is the match tolerance;
    `distance`, `rmsd` and `max_deviation` are over the matched pairs. `upper_bound` is a proven bound on
    the size of the common part and `certified` says the match reaches it; `exact_completed` and
    `search_complete` report whether the exact and frames searches ran to the end.
    `matched_centroid` is the centroid of the matched B atoms (unwrapped), before the motion.
    """

    distance: float
    rmsd: float
    max_deviation: float
    rotation: np.ndarray
    translation: np.ndarray
    matched_centroid: np.ndarray
    inverted: bool
    pairs_a: np.ndarray
    pairs_b: np.ndarray
    unmatched_a: np.ndarray
    unmatched_b: np.ndarray
    images: np.ndarray | None
    periodic: str | None
    tolerance: float
    source: str = "direct"
    source_rank: int = -1
    upper_bound: int | None = None
    exact_completed: bool = False
    search_complete: bool = True

    if TYPE_CHECKING:

        def __init__(
            self, distance: float, rmsd: float, max_deviation: float, rotation: ArrayLike,
            translation: ArrayLike, matched_centroid: ArrayLike, inverted: bool,
            pairs_a: ArrayLike, pairs_b: ArrayLike, unmatched_a: ArrayLike,
            unmatched_b: ArrayLike, images: ArrayLike | None, periodic: str | None,
            tolerance: float, source: str = "direct", source_rank: int = -1,
            upper_bound: int | None = None, exact_completed: bool = False,
            search_complete: bool = True,
        ) -> None: ...

    def __post_init__(self):
        _put(
            self,
            distance=float(self.distance),
            rmsd=float(self.rmsd),
            max_deviation=float(self.max_deviation),
            rotation=_array(self.rotation, "rotation", np.float64, (3, 3)),
            translation=_array(self.translation, "translation", np.float64, (3,)),
            matched_centroid=_array(self.matched_centroid, "matched_centroid", np.float64, (3,)),
            inverted=_flag(self.inverted, "inverted"),
            pairs_a=_indices(self.pairs_a, "pairs_a"),
            pairs_b=_indices(self.pairs_b, "pairs_b"),
            unmatched_a=_indices(self.unmatched_a, "unmatched_a"),
            unmatched_b=_indices(self.unmatched_b, "unmatched_b"),
            images=None if self.images is None else _images(self.images),
            periodic=_side(self.periodic),
            tolerance=float(self.tolerance),
            source=_source(self.source),
            source_rank=int(self.source_rank),
            upper_bound=None if self.upper_bound is None else int(self.upper_bound),
            exact_completed=_flag(self.exact_completed, "exact_completed"),
            search_complete=_flag(self.search_complete, "search_complete"),
        )
        if len(self.pairs_a) != len(self.pairs_b):
            raise Error("pairs_a and pairs_b must have the same length")
        _check_split(self.pairs_a, self.unmatched_a, "pairs_a", "unmatched_a")
        _check_split(self.pairs_b, self.unmatched_b, "pairs_b", "unmatched_b")
        _check_images(self.images, len(self.pairs_a), "matched pair")

    @property
    def n_matched(self) -> int:
        return len(self.pairs_a)

    @property
    def certified(self) -> bool:
        return self.upper_bound is not None and self.upper_bound == len(self.pairs_a)

    def apply(self, b: StructureLike) -> Any:
        """Moves every atom of B; not defined when B is the periodic structure."""
        if self.periodic == "b":
            raise Error("apply is not defined when b is the periodic structure, use matched_positions")
        return _apply_one(self._move, b, np.arange(_atom_count(b, "b")), "b")

    def _move(self, points):
        sign = -1.0 if self.inverted else 1.0
        return sign * (points @ self.rotation.T) + self.translation

    def matched_positions(self, a: StructureLike, b: StructureLike) -> tuple[np.ndarray, np.ndarray]:
        """The matched atoms in pair order as `(a_matched, b_aligned)`: the atoms of A and the atoms of B moved onto A.

        The periodic side is unwrapped by `images` and needs its structure to carry the cell.
        """
        a, b = as_structure(a, "a"), as_structure(b, "b")
        for name, structure, pairs in (("a", a, self.pairs_a), ("b", b, self.pairs_b)):
            if len(pairs) and pairs.max() >= len(structure):
                raise Error(
                    f"{name} has {len(structure)} atoms but the match uses index {pairs.max()}"
                )
        matched_a, matched_b = a.positions[self.pairs_a], b.positions[self.pairs_b]
        if self.images is not None and self.periodic is not None:
            side = a if self.periodic == "a" else b
            if side.cell is None:
                raise Error(
                    f"a periodic match needs {self.periodic} with a cell to unwrap its atoms"
                )
            if self.periodic == "a":
                matched_a = matched_a + self.images @ side.cell
            else:
                matched_b = matched_b + self.images @ side.cell
        return matched_a, self._move(matched_b)

    def __repr__(self) -> str:
        return (f"CommonMatch(n_matched={self.n_matched}, rmsd={self.rmsd:.6g}, "
                f"inverted={self.inverted}, source={self.source!r})")
