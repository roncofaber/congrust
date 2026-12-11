"""Alignment of atomic structures."""

from __future__ import annotations

import functools
import operator
import sys
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _core
from ._errors import Error
from ._results import (
    SOURCES,
    Alignment,
    Alignments,
    CommonMatch,
    MotifMatch,
    _frozen,
)
from ._structure import (
    Structure,
    StructureLike,
    _flag,
    _is_atoms,
    _real_array,
    as_structure,
)

__all__ = [
    "Aligner",
    "Alignment",
    "Alignments",
    "BestOf",
    "BranchBoundAlign",
    "CommonMatch",
    "CommonSearch",
    "Error",
    "FrameAlign",
    "IterativeAlign",
    "MotifMatch",
    "MotifSearch",
    "PeriodicAlign",
    "SOURCES",
    "SphericalAlign",
    "Structure",
    "StructureLike",
    "align",
    "align_many",
    "kabsch",
    "linear_assignment",
    "pairwise",
    "rotation",
]

__version__ = _core.__version__

_MAX_COST = 1e150


def _threads(threads):
    return None if threads is None else _count(threads, "threads", 1)


def _finite_points(a, name):
    if a.ndim != 2 or a.shape[1] != 3 or a.shape[0] == 0:
        raise Error(f"{name} must have shape (n, 3) with n > 0, got {a.shape}")
    if not np.isfinite(a).all():
        raise Error(f"{name} contains NaN or infinity")
    return a


def _pack(x, name):
    """The raw form of one structure input that the extension reads."""
    if isinstance(x, np.ndarray) and x.dtype == np.float64:
        return (np.ascontiguousarray(_finite_points(x, name)), None, None, None)
    s = as_structure(x, name)
    return (
        np.ascontiguousarray(s.positions),
        s._codes,
        None if s.weights is None else np.ascontiguousarray(s.weights),
        None if s.cell is None else s.cell.tolist(),
    )


def _stack(items, name):
    a = np.ascontiguousarray(
        _real_array(items, name, "a sequence of structures or an (m, n, 3) array", copy=False)
    )
    if a.ndim != 3 or a.shape[2] != 3 or (a.shape[0] and a.shape[1] == 0):
        raise Error(f"{name} must be an (m, n, 3) array, got shape {a.shape}")
    bad = np.flatnonzero(~np.isfinite(a).all(axis=(1, 2)))
    if bad.size:
        raise Error(f"{name}[{bad[0]}] contains NaN or infinity")
    return a


def _pack_many(items, name):
    """The raw forms of a sequence of structure inputs or of an (m, n, 3) array."""
    if isinstance(items, np.ndarray):
        return _stack(items, name)
    if isinstance(items, (str, bytes)):
        raise Error(f"{name} must be a sequence of structures or an (m, n, 3) array")
    try:
        items = list(items)
    except TypeError:
        raise Error(f"{name} must be a sequence of structures or an (m, n, 3) array") from None
    if items and not any(isinstance(i, Structure) or _is_atoms(i) for i in items):
        try:
            stacked = _real_array(items, name, copy=False)
        except Error:
            stacked = None
        if stacked is not None and stacked.ndim == 3 and stacked.shape[2] == 3:
            return _stack(stacked, name)
    packed = [_pack(item, f"{name}[{i}]") for i, item in enumerate(items)]
    return [(p[0].copy() if p[0].base is not None else p[0], *p[1:]) for p in packed]


def _atoms_of(rows):
    if not len(rows):
        return 0
    return rows.shape[1] if isinstance(rows, np.ndarray) else len(rows[0][0])


def _listed(items, name):
    if isinstance(items, np.ndarray):
        return items
    if isinstance(items, (str, bytes)):
        raise Error(f"{name} must be a sequence of structures or an (m, n, 3) array")
    try:
        return list(items)
    except TypeError:
        raise Error(f"{name} must be a sequence of structures or an (m, n, 3) array") from None


def _cell_flags(items, name):
    """The items with each converted structure kept, and whether each carries a cell; an invalid item raises `Error` naming its index."""
    if isinstance(items, np.ndarray):
        stack = _stack(items, name)
        return stack, [False] * len(stack)
    flags = []
    converted = []
    for i, x in enumerate(items):
        label = f"{name}[{i}]"
        if isinstance(x, Structure):
            flags.append(x.cell is not None)
            converted.append(x)
        elif isinstance(x, np.ndarray) and x.dtype == np.float64:
            _finite_points(x, label)
            flags.append(False)
            converted.append(x)
        else:
            s = as_structure(x, label)
            flags.append(s.cell is not None)
            converted.append(s)
    return converted, flags


def _alignment(raw) -> Alignment:
    ((distance, rmsd, max_deviation, inverted, source, rank, lower_bound, certified),
     (rotation, translation, permutation), method, cell) = raw
    return Alignment._from_core(
        distance, rmsd, max_deviation, rotation, translation, inverted, permutation,
        SOURCES[source], rank, lower_bound, certified, method, cell,
    )


def _alignments(raw, shape, n_atoms, distances_only) -> Alignments:
    (distance, rmsd, max_deviation, source, lower_bound, certified, codes), full, table, cell = raw
    common = dict(
        distance=_frozen(distance, shape), rmsd=_frozen(rmsd, shape),
        max_deviation=_frozen(max_deviation, shape), source=_frozen(source, shape),
        lower_bound=_frozen(lower_bound, shape), certified=_frozen(certified, shape),
        method_code=_frozen(np.asarray(codes, dtype=np.uint8), shape), method_names=tuple(table),
    )
    if full is None:
        if distances_only:
            return Alignments._from_core(cell, inverted=None, **common)
        full = (np.empty(0), np.empty(0), np.empty(0, bool), np.empty(0, np.uint32), np.empty(0, np.int32))
    rotation, translation, inverted, permutation, rank = full
    return Alignments._from_core(
        cell, inverted=_frozen(inverted, shape), rotation=_frozen(rotation, (*shape, 3, 3)),
        translation=_frozen(translation, (*shape, 3)),
        permutation=_frozen(permutation, (*shape, n_atoms)), source_rank=_frozen(rank, shape),
        **common,
    )


class _Settings:
    """A `repr` that lists the settings named in `_settings`."""

    _settings: tuple[str, ...] = ()

    def __repr__(self) -> str:
        values = ", ".join(f"{name}={getattr(self, name)!r}" for name in self._settings)
        return f"{type(self).__name__}({values})"


class _Aligner(_Settings):
    """The three verbs shared by the alignment methods."""

    _core: Any

    def align(self, reference: StructureLike, target: StructureLike) -> Alignment:
        """Align `target` onto `reference`; each is a `Structure`, an (n, 3) array or an `ase.Atoms`.

        Atoms pair only within equal labels. Arrays are read without holding the GIL, so they
        must not be modified from another thread while the call runs.
        """
        return _alignment(
            self._core.align(_pack(reference, "reference"), _pack(target, "target"))
        )

    def align_many(
        self, reference: StructureLike, targets: Sequence[StructureLike] | NDArray[np.float64],
        threads: int | None = None, distances_only: bool = False,
    ) -> Alignments:
        """Align every structure of `targets` onto `reference`, giving results of shape `(len(targets),)`.

        `targets` is a sequence of structure inputs or an (m, n, 3) array. Structures of the same
        composition may list their atoms in different orders; `permutation` indexes each
        caller's arrays. Results do not depend on `threads`. `distances_only=True` keeps only the
        distances, metrics, sources and certificates (a full result adds about
        `12 * 8 + 4 * n_atoms` bytes per pair). An invalid target raises `Error` naming its index.
        Arrays are read without holding the GIL, so they must not be modified from another thread
        while the call runs. Zero targets give empty results.
        """
        distances_only = _flag(distances_only, "distances_only")
        packed = _pack(reference, "reference")
        raw = self._core.align_many(
            packed, _pack_many(targets, "targets"), _threads(threads), distances_only
        )
        shape = (len(raw[0][0]),)
        return _alignments(raw, shape, len(packed[0]), distances_only)

    def pairwise(
        self, structures: Sequence[StructureLike] | NDArray[np.float64],
        others: Sequence[StructureLike] | NDArray[np.float64] | None = None,
        threads: int | None = None, distances_only: bool = False,
    ) -> Alignments:
        """Align structures against each other.

        Without `others` the result has shape `(n, n)`, cell `(i, j)` aligning structure `j` onto
        structure `i`, with an exact zero on the diagonal; each pair is aligned once for
        symmetric methods, and for `FrameAlign` (and a `BestOf` containing one) both directions
        are aligned and the lower distance kept, which costs twice as much. With `others` the
        shape is `(len(structures), len(others))` and cell `(i, j)` aligns `others[j]` onto
        `structures[i]`. The first structure sets the label layout of the call. An invalid
        structure raises `Error` naming its index (`others[j]` for the second set). Other
        arguments are as in `align_many`.
        """
        distances_only = _flag(distances_only, "distances_only")
        rows = _pack_many(structures, "structures")
        columns = None if others is None else _pack_many(others, "others")
        raw = self._core.pairwise(rows, columns, _threads(threads), distances_only)
        n = len(rows)
        shape = (n, n if columns is None else len(columns))
        layout = rows if len(rows) or columns is None else columns
        return _alignments(raw, shape, _atoms_of(layout), distances_only)


class IterativeAlign(_Aligner):
    """Alignment by principal-axis starts refined with alternating assignment and rotation fits.

    Atoms are only matched within equal labels of the structures. `invert` also tries mirror
    images; `max_iter` is the maximum number of rounds of alternating assignment and rotation
    fits per start. Settings are fixed at construction.
    """

    def __init__(self, invert: bool = False, max_iter: int = 50):
        self._core = _core.Iterative(_flag(invert, "invert"), _count(max_iter, "max_iter", 1))

    _settings = ("invert", "max_iter")

    def __reduce__(self):
        return (IterativeAlign, (self.invert, self.max_iter))

    @property
    def invert(self) -> bool:
        return self._core.invert

    @property
    def max_iter(self) -> int:
        return self._core.max_iter


class SphericalAlign(_Aligner):
    """Global alignment by Gaussian overlap over a grid of rotations, with every peak refined.

    `scale` is the absolute Gaussian width sigma (positive), in the length units of the
    coordinates; the overlap kernel is `exp(-|a - b|**2 / (4 * scale**2))`. `lmax` is the
    harmonic cutoff (0 to 64), which sets the rotation grid; memory grows as `lmax**4`.
    `n_peaks` is the number of grid peaks used as starting rotations for permutational
    refinement (alternating assignment and Kabsch fits); `n_refine_peaks` is how many of
    the best peaks first get a local refinement off the grid by quasi-Newton (BFGS) steps on the
    overlap (0 to `n_peaks`; 0 turns it off). Atoms pair only within equal labels of the structures.
    The rotation grid is built once at construction and shared by all structures. Settings are
    fixed at construction.

    If the grid has no peak the method falls back to an identity start, reported as source
    `fallback`; with `strict=True` it raises `Error` instead.
    """

    def __init__(self, scale: float = 0.8, lmax: int = 10, invert: bool = False,
                 n_peaks: int = 10, n_refine_peaks: int = 1, max_iter: int = 50,
                 strict: bool = False):
        self._core = _core.Spherical(
            _real(scale, "scale"), _count(lmax, "lmax", 0), _flag(invert, "invert"),
            _count(n_peaks, "n_peaks", 1), _count(n_refine_peaks, "n_refine_peaks", 0),
            _count(max_iter, "max_iter", 1), _flag(strict, "strict"),
        )

    _settings = ("scale", "lmax", "invert", "n_peaks", "n_refine_peaks", "max_iter", "strict")

    def __reduce__(self):
        return (SphericalAlign, (
            self.scale, self.lmax, self.invert, self.n_peaks, self.n_refine_peaks,
            self.max_iter, self.strict,
        ))

    @property
    def scale(self) -> float:
        return self._core.scale

    @property
    def lmax(self) -> int:
        return self._core.lmax

    @property
    def invert(self) -> bool:
        return self._core.invert

    @property
    def n_peaks(self) -> int:
        return self._core.n_peaks

    @property
    def n_refine_peaks(self) -> int:
        return self._core.n_refine_peaks

    @property
    def max_iter(self) -> int:
        return self._core.max_iter

    @property
    def strict(self) -> bool:
        return self._core.strict


class FrameAlign(_Aligner):
    """Alignment from local atomic frames, each candidate refined by assignment and rotation fits.

    Reference frames come from ordered non-collinear pairs among the `k_ref` atoms nearest the
    reference centroid. When those hold fewer than `min(3, k_ref * (k_ref - 1) / 2)` pairs whose
    angle at the centroid has a sine of at least 0.5, a second search runs from a longer basis and
    its result is kept only if it fits better (see docs/methods.md). Target atom pairs within
    `cutoff_factor` times the largest reference basis radius of the target centroid, matching in
    group, give candidate rotations (and mirrored ones when `invert`); the best `n_frames` by
    Hausdorff distance of a greedy label-wise assignment are refined. When the k_ref basis has a
    candidate the result is never worse than its single pass; when it has none, the longer basis
    result is used instead of the principal-axis fallback.
    Settings are fixed at construction.

    For each ordered reference pair only the 64 target pairs whose two distances to the
    centroid and mutual distance deviate least from the reference pair are scored (an exact
    copy has zero deviation, so it is always among them), each by one group-wise assignment.
    The cost is therefore about `k_ref * (k_ref - 1) * 64` assignments, twice that with
    `invert`, however many atoms there are, and each assignment grows quadratically with the
    number of atoms; only `n_frames` candidates are refined. If the cutoff leaves too few
    target atoms to form any pair, the `k_ref` target atoms nearest the centroid in each label
    of the reference basis are used instead.

    `FrameAlign` on its own is weaker than `SphericalAlign` on thermally distorted
    structures, because its candidates come from a few atoms; it is meant as a complement
    inside `BestOf`, where it recovers exact or nearly exact copies cheaply. It is not
    symmetric, see `pairwise`.

    The method falls back to principal-axis starts, reported as source `fallback`, only when
    no frame can be built: the reference has fewer than two atoms away from its centroid, or
    all its frame pairs are collinear with it (and no longer basis helps), or the target has no
    usable atom pair in the matching labels. With `strict=True` that raises `Error` instead. Atoms
    within 1e-8 length units of a centre are not used for frames; coordinates are expected in units
    like Angstrom, and much smaller units (metres) make the frame methods fall back.
    """

    def __init__(self, invert: bool = False, k_ref: int = 4, cutoff_factor: float = 1.2,
                 n_frames: int = 8, max_iter: int = 50, strict: bool = False):
        self._core = _core.Frame(
            _count(k_ref, "k_ref", 2), _real(cutoff_factor, "cutoff_factor"),
            _count(n_frames, "n_frames", 1), _flag(invert, "invert"), _count(max_iter, "max_iter", 1),
            _flag(strict, "strict"),
        )

    _settings = ("invert", "k_ref", "cutoff_factor", "n_frames", "max_iter", "strict")

    def __reduce__(self):
        return (FrameAlign, (
            self.invert, self.k_ref, self.cutoff_factor, self.n_frames, self.max_iter,
            self.strict,
        ))

    @property
    def invert(self) -> bool:
        return self._core.invert

    @property
    def k_ref(self) -> int:
        return self._core.k_ref

    @property
    def cutoff_factor(self) -> float:
        return self._core.cutoff_factor

    @property
    def n_frames(self) -> int:
        return self._core.n_frames

    @property
    def max_iter(self) -> int:
        return self._core.max_iter

    @property
    def strict(self) -> bool:
        return self._core.strict


class BranchBoundAlign(_Aligner):
    """Global alignment with a certificate, by branch and bound over the rotation ball.

    Searches rotations (and mirror images when `invert`) with best-first branch and bound;
    atoms are matched optimally within equal labels at every rotation.
    The result carries a proven lower bound on the best distance (`lower_bound`) and is
    `certified` when that bound is within `abs_tol + rel_tol * distance` of the distance
    found, so the distance is the global minimum up to that tolerance. When `max_cubes`
    bound evaluations are used up first the best alignment so far is returned with
    `certified=False` and the remaining gap visible in `lower_bound`; with `strict=True` that
    raises `Error` instead.

    `max_cubes` counts every cube bound computed, including the root cubes (two with `invert`,
    one without); near-tied alignments or very noisy pairs may need a larger `max_cubes` to
    certify. `seed` selects the starting alignment: `"spherical"` (grid peaks of a spherical
    alignment and principal-axis starts), `"iterative"` (principal-axis starts only) or
    `"none"`. A better seed only saves work. `max_iter` bounds the rounds of alternating
    assignment and rotation fits when polishing. Cost grows quickly with the number of atoms
    and the tolerance; settings are fixed at construction. Results do not depend on the number of
    threads. Alignments found by the search report source `branch_bound`.
    """

    def __init__(self, invert: bool = False, abs_tol: float = 1e-6, rel_tol: float = 1e-2,
                 max_cubes: int = 200_000, seed: str = "spherical", max_iter: int = 50,
                 strict: bool = False):
        if not isinstance(seed, str):
            raise Error(f"seed must be a string, got {seed!r}")
        self._core = _core.BranchBound(
            _flag(invert, "invert"), _real(abs_tol, "abs_tol"), _real(rel_tol, "rel_tol"),
            _count(max_cubes, "max_cubes", 1), seed, _count(max_iter, "max_iter", 1),
            _flag(strict, "strict"),
        )

    _settings = ("invert", "abs_tol", "rel_tol", "max_cubes", "seed", "max_iter", "strict")

    def __reduce__(self):
        return (BranchBoundAlign, (
            self.invert, self.abs_tol, self.rel_tol, self.max_cubes, self.seed,
            self.max_iter, self.strict,
        ))

    @property
    def invert(self) -> bool:
        return self._core.invert

    @property
    def abs_tol(self) -> float:
        return self._core.abs_tol

    @property
    def rel_tol(self) -> float:
        return self._core.rel_tol

    @property
    def max_cubes(self) -> int:
        return self._core.max_cubes

    @property
    def seed(self) -> str:
        return self._core.seed

    @property
    def max_iter(self) -> int:
        return self._core.max_iter

    @property
    def strict(self) -> bool:
        return self._core.strict


class PeriodicAlign(_Aligner):
    """Alignment of two configurations of one orthorhombic periodic system.

    Both structures must carry the same cell (a `Structure` with `cell`, or an `ase.Atoms` with
    all `pbc` true); only orthorhombic cells are supported (a triclinic `Structure` raises
    `Error`) and both structures are wrapped into it. The alignment is a translation, with
    `symmetries=True` also one of the lattice symmetry operations (with `invert`, which needs
    `symmetries=True`, 48 for a cubic cell, 16 for a tetragonal one and 8 for an orthorhombic one;
    without it only the proper rotations, half as many), and a
    permutation within equal labels. It minimises the minimum-image distance, and the result satisfies
    ``aligned = wrap(s * target[permutation] @ rotation.T + translation)`` with ``s = -1`` if
    ``inverted``, compared with the reference by minimum image. The result carries its cell and
    its `apply` wraps into it.

    `method="fourier"` (default) finds translation peaks of a Gaussian-smoothed density overlap on
    an FFT grid (`n_peaks` candidates over all operations, `scale` the Gaussian width, default a third
    of the mean atomic spacing) and refines each by alternating assignment and translation updates
    (`max_iter` rounds); winners report source `translation_peak`. `method="branch_bound"` then
    searches fractional translations with proven bounds: the result carries `lower_bound` and is
    `certified` when that bound is within `abs_tol + rel_tol * distance` of the distance found; when
    `max_cubes` bound evaluations are used up first it returns the best alignment so far
    uncertified, or raises `Error` with `strict=True`. Without `symmetries` the bound covers
    translations only. Results do not depend on the number of threads; settings are fixed at
    construction. The reported translation is wrapped to [-L/2, L/2) along each cell vector.

    The Fourier search is a heuristic and can miss the global optimum on unrelated configurations:
    on 64-atom pairs with no planted match it was within about 5% of the best distance but above a
    reference method on about a third of the pairs, and more `n_peaks` or `max_iter` did not help.
    Use `method="branch_bound"`, or a `BestOf` containing it, for such pairs. Branch and bound
    costs about 1 s per pair at 64 atoms and about 19 s at 256 atoms, and over 10 minutes per pair
    at 256 atoms with `symmetries=True` at the default `max_cubes`; lower `max_cubes` to bound
    the time at the price of uncertified results.

    Memory: each prepared structure keeps its structure factors, about 577 bytes per atom per group
    (36,041 complex modes per group at 1000 atoms), and a batch call keeps every structure prepared
    at once, so `n_structures * n_atoms * n_labels * 577` bytes. Each worker thread also holds an FFT
    grid (up to about 400 MB for a very large cell or small `scale`). A failed allocation raises
    `MemoryError`; a cell too large for the default `scale` raises `Error` asking for a larger one.
    """

    def __init__(self, method: str = "fourier", scale: float | None = None,
                 symmetries: bool = False, invert: bool = False, n_peaks: int = 8,
                 max_iter: int = 50, abs_tol: float = 1e-6, rel_tol: float = 1e-2,
                 max_cubes: int = 200_000, strict: bool = False):
        if not isinstance(method, str):
            raise Error(f"method must be a string, got {method!r}")
        symmetries, invert = _flag(symmetries, "symmetries"), _flag(invert, "invert")
        if invert and not symmetries:
            raise Error("invert needs symmetries=True: mirror images are lattice operations")
        self._core = _core.Periodic(
            method, None if scale is None else _real(scale, "scale"), symmetries,
            invert, _count(n_peaks, "n_peaks", 1), _count(max_iter, "max_iter", 1),
            _real(abs_tol, "abs_tol"), _real(rel_tol, "rel_tol"),
            _count(max_cubes, "max_cubes", 1), _flag(strict, "strict"),
        )

    _settings = (
        "method", "scale", "symmetries", "invert", "n_peaks", "max_iter", "abs_tol", "rel_tol",
        "max_cubes", "strict",
    )

    def __reduce__(self):
        return (PeriodicAlign, (
            self.method, self.scale, self.symmetries, self.invert, self.n_peaks,
            self.max_iter, self.abs_tol, self.rel_tol, self.max_cubes, self.strict,
        ))

    @property
    def method(self) -> str:
        return self._core.method_name

    @property
    def scale(self) -> float | None:
        return self._core.scale

    @property
    def symmetries(self) -> bool:
        return self._core.symmetries

    @property
    def invert(self) -> bool:
        return self._core.invert

    @property
    def n_peaks(self) -> int:
        return self._core.n_peaks

    @property
    def max_iter(self) -> int:
        return self._core.max_iter

    @property
    def abs_tol(self) -> float:
        return self._core.abs_tol

    @property
    def rel_tol(self) -> float:
        return self._core.rel_tol

    @property
    def max_cubes(self) -> int:
        return self._core.max_cubes

    @property
    def strict(self) -> bool:
        return self._core.strict


_MEMBER_KINDS = (IterativeAlign, SphericalAlign, FrameAlign, BranchBoundAlign, PeriodicAlign)


def _names(kinds):
    names = [k.__name__ for k in kinds]
    return f"{', '.join(names[:-1])} or {names[-1]}"


class BestOf(_Aligner):
    """Runs several methods and keeps the lowest distance for each pair.

    `methods` is a non-empty sequence of `IterativeAlign`, `SphericalAlign`,
    `FrameAlign`, `BranchBoundAlign` or `PeriodicAlign` objects. Periodic members
    cannot be mixed with the others, and the cell comes from the structures aligned, which must all
    carry one; results are then periodic and their `apply` wraps into it. Exact ties go to the
    earlier method. `source` is that of the winning method. With a `BranchBoundAlign` member the result keeps its proven `lower_bound`
    (the largest among such members) whichever member wins, and is `certified` when that
    bound is within the tolerance of any bounding member at the winning distance. A
    `BranchBoundAlign` with `invert=False` does not search mirror images, so its bound is
    ignored (no bound, not certified) when any member of the `BestOf` has `invert=True`. The same
    holds for `PeriodicAlign`, whose mirror images need `symmetries=True`: its bound is ignored when it
    does not search mirror images (`invert=False`) while another member does, or when it does not
    search lattice symmetry operations (`symmetries=False`) while another member does.
    Members are read when the object is built; the result's `method` names the winning member.
    """

    def __init__(
        self,
        methods: Sequence[
            IterativeAlign | SphericalAlign | FrameAlign | BranchBoundAlign | PeriodicAlign
        ],
    ):
        if isinstance(methods, (str, bytes)):
            raise Error("methods must be a sequence of alignment methods")
        try:
            methods = tuple(methods)
        except TypeError:
            raise Error("methods must be a sequence of alignment methods") from None
        for m in methods:
            if not isinstance(m, _MEMBER_KINDS):
                raise Error(
                    f"methods must be {_names(_MEMBER_KINDS)} objects, got {type(m).__name__}"
                )
        if not methods:
            raise Error("methods must not be empty")
        self._methods = methods
        self._core = _core.Best([m._core for m in methods])

    def __reduce__(self):
        return (BestOf, (list(self._methods),))

    def __repr__(self) -> str:
        return f"BestOf([{', '.join(map(repr, self._methods))}])"

    @property
    def methods(self) -> tuple[IterativeAlign | SphericalAlign | FrameAlign | BranchBoundAlign | PeriodicAlign, ...]:
        return self._methods


def _count(value, name, minimum):
    if isinstance(value, (bool, np.bool_)):
        raise Error(f"{name} must be an integer, got {value!r}")
    try:
        n = operator.index(value)
    except TypeError:
        raise Error(f"{name} must be an integer, got {value!r}") from None
    if n < minimum:
        raise Error(f"{name} must be at least {minimum}, got {n}")
    if n > sys.maxsize:
        raise Error(f"{name} must be at most {sys.maxsize}, got {n}")
    return n


def _work(value):
    if value is None:
        return None
    if isinstance(value, (float, np.floating)):
        if not (np.isfinite(value) and float(value).is_integer()):
            raise Error(f"max_work must be an integer, got {value!r}")
        value = int(value)
    return _count(value, "max_work", 1)


def kabsch(reference: StructureLike, target: StructureLike, inverted: bool = False) -> Alignment:
    """Best rotation for atoms already in matching order.

    Labels are otherwise unused: atoms pair by position, and labels present on both inputs must agree
    position by position. With ``inverted=True`` the fit is always made with inversion (a proper rotation otherwise),
    and the two orientations are never compared.
    """
    reference, target = as_structure(reference, "reference"), as_structure(target, "target")
    for name, s in (("reference", reference), ("target", target)):
        if s.weights is not None or s.cell is not None:
            extra = "weights" if s.weights is not None else "a cell"
            raise Error(
                f"kabsch fits atoms in matching order without weights or a cell; the {name} carries {extra}"
            )
    if reference.positions.shape != target.positions.shape:
        raise Error(
            f"reference has shape {reference.positions.shape} but target has shape "
            f"{target.positions.shape}"
        )
    if reference.labels is not None and target.labels is not None and (
        reference.labels.dtype.kind != target.labels.dtype.kind
        or (reference.labels != target.labels).any()
    ):
        raise Error("kabsch pairs atoms by position, but the labels of reference and target differ")
    reference, target = reference.positions, target.positions
    return _alignment(_core.kabsch_fit(
        np.ascontiguousarray(reference), np.ascontiguousarray(target), _flag(inverted, "inverted")
    ))


def linear_assignment(cost: ArrayLike) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Minimum-cost assignment, returning ``(rows, cols)`` like scipy's ``linear_sum_assignment``."""
    cost = np.ascontiguousarray(_real_array(cost, "cost", copy=False))
    if cost.ndim != 2:
        raise Error(f"cost must be 2-D, got shape {cost.shape}")
    if not np.isfinite(cost).all():
        raise Error("cost contains NaN or infinity")
    if cost.size and np.abs(cost).max() > _MAX_COST:
        raise Error(f"cost entries must not exceed {_MAX_COST:g} in magnitude")
    n_rows, n_cols = cost.shape
    if cost.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if n_rows <= n_cols:
        return np.arange(n_rows, dtype=np.int64), _core.assign(cost)
    rows_of_cols = _core.assign(np.ascontiguousarray(cost.T))
    order = np.argsort(rows_of_cols)
    return rows_of_cols[order], order.astype(np.int64)


def _real(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise Error(f"{name} must be a number, got {value!r}")
    if isinstance(value, (complex, np.complexfloating)):
        raise Error(f"{name} must be real, got {value!r}")
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        raise Error(f"{name} must be a number, got {value!r}") from None


def _centres(centres):
    if centres is None:
        return None
    if isinstance(centres, (str, bytes)):
        raise Error("centres must be a sequence of motif atom indices")
    try:
        centres = list(centres)
    except TypeError:
        raise Error("centres must be a sequence of motif atom indices") from None
    return [_count(c, "centres", 0) for c in centres]


class MotifSearch(_Settings):
    """Finds a smaller structure (the motif) inside a larger one, a cluster or a periodic box.

    The smaller of the two structures is the motif, whichever is passed first. Atoms are paired
    by label (the `labels` of each structure; unlabelled structures pair freely, and mixing labelled
    with unlabelled structures raises): the motif may use a subset of the atoms of each label of the
    larger structure, target atoms with labels absent from the motif are never matched, and a motif
    label missing from the larger structure, or with more atoms than it has, raises `Error`.
    Structures with weights are rejected.

    Candidate centres are atoms of the larger structure carrying the label of the motif atom
    nearest the motif centroid, or of each motif atom indexed by `centres`; each runs the whole
    search, `align` keeps the lowest distance (ties to the earlier centre) and `find_all` pools
    the matches (the indices refer to the motif, the smaller structure, whichever order the
    structures are passed). Frames from ordered pairs among the `k_ref` motif atoms nearest
    that atom (and from a longer basis when they hold fewer than `min(3, k_ref * (k_ref - 1) / 2)`
    pairs whose angle at that atom has a sine of at least 0.5, as in `FrameAlign`; when there is
    none and no pair of the `k_ref` atoms defines a frame, from the nearest atoms up to the first
    that defines one with a nearer atom) are matched to frames around each centre within
    `cutoff_factor` times the largest distance of a motif atom from it (at least 1). Scoring
    runs at `min(cutoff_factor, 1.2)` and, when
    `cutoff_factor` is larger, again at `cutoff_factor`, keeping the better fit, so the default
    1.5 also finds atoms displaced beyond the motif. The best `n_frames` are refined by
    rectangular assignment and rotation fits (`max_iter` rounds), and `invert` also tries mirror
    images. `align` is never worse than the single pass at 1.2 (or the `k_ref` basis) when that pass
    has a candidate; `find_all` pools both passes. `find_all` refines the best `n_per_centre`
    distinct candidates of each centre. Atoms within 1e-8 length units of a centre are not used for
    frames; coordinates are expected in units like Angstrom, and much smaller units (metres) make
    the method fall back. If no centre yields a candidate the method falls back to principal-axis
    starts reported as source `fallback`, or with `strict=True` raises `Error`. When only the wide
    pass or the longer basis yields a candidate, its result is used instead and `strict` does not
    raise; when only the basis grown to the first atom that defines a frame does, without `strict`
    the fallback also runs and wins when lower by a 1e-9 relative margin.

    Only the larger structure's cell is used (the periodic box; `b`'s of the two when the sizes
    are equal, and both cells must then agree), the motif is always a finite set of atoms, and the
    result's `periodic` names the side whose cell was used. The tight extraction radius must not
    exceed half the shortest perpendicular width of the cell, otherwise `Error` names the
    supercell needed; the wide radius is capped at half the shortest cell width.
    Settings are fixed at construction.
    Arrays are read without holding the GIL, so they must not be modified from another thread
    while a call runs.
    """

    def __init__(self, invert: bool = False, k_ref: int = 4, cutoff_factor: float = 1.5,
                 n_frames: int = 8, n_per_centre: int = 8, max_iter: int = 50,
                 strict: bool = False, centres: Sequence[int] | None = None):
        self._core = _core.Motif(
            _flag(invert, "invert"), _count(k_ref, "k_ref", 2), _real(cutoff_factor, "cutoff_factor"),
            _count(n_frames, "n_frames", 1), _count(n_per_centre, "n_per_centre", 1),
            _count(max_iter, "max_iter", 1), _flag(strict, "strict"), _centres(centres),
        )

    _settings = (
        "invert", "k_ref", "cutoff_factor", "n_frames", "n_per_centre", "max_iter", "strict",
        "centres",
    )

    def __reduce__(self):
        return (MotifSearch, (
            self.invert, self.k_ref, self.cutoff_factor, self.n_frames, self.n_per_centre,
            self.max_iter, self.strict, self.centres,
        ))

    @property
    def invert(self) -> bool:
        return self._core.invert

    @property
    def k_ref(self) -> int:
        return self._core.k_ref

    @property
    def cutoff_factor(self) -> float:
        return self._core.cutoff_factor

    @property
    def n_frames(self) -> int:
        return self._core.n_frames

    @property
    def n_per_centre(self) -> int:
        return self._core.n_per_centre

    @property
    def max_iter(self) -> int:
        return self._core.max_iter

    @property
    def strict(self) -> bool:
        return self._core.strict

    @property
    def centres(self) -> tuple[int, ...] | None:
        centres = self._core.centres
        return None if centres is None else tuple(centres)

    def align(self, motif: StructureLike, structure: StructureLike) -> MotifMatch:
        """The best match of the smaller of `motif` and `structure` inside the larger."""
        return _motif_match(
            self._core.align(_pack(motif, "motif"), _pack(structure, "structure"))
        )

    def find_all(self, motif: StructureLike, structure: StructureLike,
                 max_rmsd: float | None = None, top_k: int | None = None,
                 max_overlap: float = 0.5) -> list[MotifMatch]:
        """Every distinct occurrence of the smaller structure in the larger, best first.

        Needs `max_rmsd` (non-negative; `float("inf")` keeps every match), `top_k` or both.
        Results are ordered by distance (ties by centre and rank); `source_rank` counts the
        results of one centre from 0 without gaps. One is dropped when it shares
        more than `max_overlap` (0 to 1) of the motif's atoms with a better one already kept. The
        pool includes the match `align` returns, so the best result is never worse than `align`'s
        (to 1e-9 relative), and a repeat of a match from an earlier stage (another centre, pass or
        basis) keeps the lower distance. When no frame candidate exists the single fallback result
        is returned (subject to the filters).
        """
        raw = self._core.find_all(
            _pack(motif, "motif"), _pack(structure, "structure"),
            None if max_rmsd is None else _real(max_rmsd, "max_rmsd"),
            None if top_k is None else _count(top_k, "top_k", 1),
            _real(max_overlap, "max_overlap"),
        )
        return [_motif_match(r) for r in raw]

    def align_many(
        self, motif: StructureLike, structures: Sequence[StructureLike] | NDArray[np.float64],
        threads: int | None = None,
    ) -> list[MotifMatch]:
        """`align` of one motif against each structure of a sequence of any sizes.

        Each structure carries its own labels and cell; the cell of a structure smaller than the
        motif is ignored and the `periodic` field of each result names the periodic side. Results are in
        input order and do not depend on `threads`; the first failing structure raises `Error`
        naming its index.
        """
        raw = self._core.align_many(
            _pack(motif, "motif"), _pack_many(structures, "structures"), _threads(threads)
        )
        return [_motif_match(r) for r in raw]


def _motif_match(raw) -> MotifMatch:
    ((distance, rmsd, max_deviation, inverted, swapped, source, rank),
     (rotation, translation, centroid), (permutation, unmatched, images), periodic) = raw
    return MotifMatch(
        distance, rmsd, max_deviation, rotation, translation, centroid, inverted, permutation,
        unmatched, images, swapped, periodic, SOURCES[source], rank,
    )


def _common_match(raw) -> CommonMatch | None:
    if raw is None:
        return None
    (((distance, rmsd, max_deviation, inverted, tolerance), (rotation, translation, centroid)),
     (pairs_a, pairs_b, unmatched_a, unmatched_b, images, periodic),
     (source, rank, upper_bound, completed, search_complete)) = raw
    return CommonMatch(
        distance, rmsd, max_deviation, rotation, translation, centroid, inverted, pairs_a,
        pairs_b, unmatched_a, unmatched_b, images, periodic, tolerance, SOURCES[source], rank,
        upper_bound, completed, search_complete,
    )


class CommonSearch(_Settings):
    """Finds the largest set of same-label atom pairs of two structures that one rigid motion
    brings within `tolerance` (required, in the unit of the coordinates).

    Atoms are paired by label (the `labels` of each structure; unlabelled structures pair freely,
    and mixing labelled with unlabelled structures, or integer with string labels, raises); only
    labels present in both structures can match. Structures with weights are rejected. A result
    with fewer than `min_matched` pairs is no common part and `align` returns `None`.

    `method="frames"` tries every same-label centre pair, builds candidate frames from the
    `k_ref` atoms nearest the centre (and from a longer basis when they hold fewer than
    `min(3, k_ref * (k_ref - 1) / 2)` pairs whose angle at the centre has a sine of at least 0.5,
    as in `FrameAlign`), scores them by a greedy count within the tolerance and refines the best
    `n_frames` (`max_iter` rounds), returning the widest set of pairs assigned within the
    tolerance under the start or on the way; it also handles periodic structures. When the
    `k_ref` atoms are collinear with the centre and the basis is widened past them, a separate
    pass maps their line onto the target and replaces the result only with more pairs, or as many
    at a lower distance. When no other frame candidate exists its result is used and `strict` does
    not raise; without `strict` the translation-only fallback also runs and replaces it on the
    same terms.
    `method="exact"` searches a consistency graph whose nodes are all same-label atom pairs (at
    most `max_nodes`), with a budget of `max_expansions` units, one per branch node of the clique
    search and 1000 per clique visited (each visit runs two refinements; the default is at most
    about a thousand visits, a few seconds on clusters of tens of atoms). It reports a proven
    `upper_bound` and does not support a cell. When a guard is reached the frames result is
    returned with `exact_completed=False`, or with `strict=True` `Error` is raised.
    `invert` also tries mirror images. `max_pairs` is the number of candidate atom pairs kept per
    reference basis pair.

    `max_work` limits the frames search (also the frames result used when the exact search
    reaches a guard); the default `None` is unbounded. Integral floats such as `1e10` are
    accepted. It counts, over all candidate frames scored, the atom pairs compared (atoms of the
    reference times atoms of the centre's environment) plus 16 for each pair within the
    tolerance. The work grows roughly as n**4 for structures with a single label (centre pairs
    times candidates times the cost of scoring one), and a tolerance large against a
    single-element structure makes every pair count and can run very long; a 100-atom
    single-label case takes about 20 s. About 1e9 units take a second or so, so `max_work=1e10`
    bounds a search to tens of seconds. Once the limit is exceeded the search stops collecting
    candidates, refines the best found so far and returns the result with `search_complete`
    false; with `strict=True` `Error` naming `max_work` is raised instead. The limit is
    applied to each role separately when equal sizes are searched twice. A search stopped by the
    limit that finds no common part of `min_matched` atoms raises `Error` too, since
    there is no result to flag. The searches from a longer basis and from collinear lines (see
    above) also count towards the limit and stop there silently, keeping the result found without
    them.

    The smaller structure is the reference; equal sizes without a cell are searched with both roles,
    each with its own `max_expansions` budget so the cost can double, and the better result kept,
    so the order of the arguments does not matter. Atoms within 1e-8 length units of a centre are
    not used for frames; coordinates are expected in units like Angstrom, and much smaller units
    (metres) make the frame search fall back. The cell of the larger structure (of `b` when equal,
    where both cells must agree) is used, `images` of the result belong to its atoms, and `periodic`
    names that side. Centres whose environment (the extent of the smaller structure around the atom
    plus twice the tolerance) exceeds half the shortest perpendicular width of the cell are skipped;
    if none fits, `Error` names the supercell needed. Settings are fixed at
    construction. Arrays are read without holding the GIL, so they must not be modified from
    another thread while a call runs.
    """

    def __init__(self, tolerance: float, method: str = "frames", invert: bool = False, k_ref: int = 4,
                 n_frames: int = 16, max_pairs: int = 64, min_matched: int = 3,
                 max_iter: int = 50, max_nodes: int = 4000, max_expansions: int = 1_000_000,
                 strict: bool = False, max_work: int | float | None = None):
        tolerance = _real(tolerance, "tolerance")
        if not (np.isfinite(tolerance) and tolerance > 0.0):
            raise Error(f"tolerance must be finite and positive, got {tolerance!r}")
        if method not in ("frames", "exact"):
            raise Error(f"method must be 'frames' or 'exact', got {method!r}")
        self._core = _core.Common(
            tolerance, method, _flag(invert, "invert"), _count(k_ref, "k_ref", 2),
            _count(n_frames, "n_frames", 1), _count(max_pairs, "max_pairs", 1),
            _count(min_matched, "min_matched", 1), _count(max_iter, "max_iter", 1),
            _count(max_nodes, "max_nodes", 1), _count(max_expansions, "max_expansions", 1),
            _flag(strict, "strict"), _work(max_work),
        )

    _settings = (
        "tolerance", "method", "invert", "k_ref", "n_frames", "max_pairs", "min_matched",
        "max_iter", "max_nodes", "max_expansions", "strict", "max_work",
    )

    def __reduce__(self):
        return (CommonSearch, (
            self.tolerance, self.method, self.invert, self.k_ref, self.n_frames, self.max_pairs,
            self.min_matched, self.max_iter, self.max_nodes, self.max_expansions,
            self.strict, self.max_work,
        ))

    @property
    def tolerance(self) -> float:
        return self._core.tolerance

    @property
    def method(self) -> str:
        return self._core.method_name

    @property
    def invert(self) -> bool:
        return self._core.invert

    @property
    def k_ref(self) -> int:
        return self._core.k_ref

    @property
    def n_frames(self) -> int:
        return self._core.n_frames

    @property
    def max_pairs(self) -> int:
        return self._core.max_pairs

    @property
    def min_matched(self) -> int:
        return self._core.min_matched

    @property
    def max_iter(self) -> int:
        return self._core.max_iter

    @property
    def max_nodes(self) -> int:
        return self._core.max_nodes

    @property
    def max_expansions(self) -> int:
        return self._core.max_expansions

    @property
    def max_work(self) -> int | None:
        return self._core.max_work

    @property
    def strict(self) -> bool:
        return self._core.strict

    def align(self, a: StructureLike, b: StructureLike) -> CommonMatch | None:
        """The largest common part of `a` and `b`, or `None` below `min_matched` pairs."""
        return _common_match(self._core.align(_pack(a, "a"), _pack(b, "b")))

    def align_many(
        self, a: StructureLike, structures: Sequence[StructureLike] | NDArray[np.float64],
        threads: int | None = None,
    ) -> list[CommonMatch | None]:
        """`align` of `a` against each structure of a sequence of any sizes.

        Each structure carries its own labels and cell, a cell going with the larger structure
        of its pair. Results are in input order and do not depend on `threads`; the first
        failing structure raises `Error` naming its index.
        """
        raw = self._core.align_many(
            _pack(a, "a"), _pack_many(structures, "structures"), _threads(threads)
        )
        return [_common_match(r) for r in raw]


Aligner = (
    IterativeAlign | SphericalAlign | FrameAlign | BranchBoundAlign | PeriodicAlign | BestOf
)


def _resolve(method, flags):
    if method is None:
        flags = list(flags)
        if any(flags) and not all(flags):
            raise Error(
                f"the structures disagree on periodicity: {sum(flags)} of {len(flags)} carry a cell "
                "(the default method needs a cell on all of them or none; pass a method to choose)"
            )
        return _default_aligner(any(flags))
    if not isinstance(method, _Aligner):
        raise Error(
            f"method must be None or {_names((*_MEMBER_KINDS, BestOf))}, got {type(method).__name__}"
        )
    return method


@functools.cache
def _default_aligner(periodic):
    return PeriodicAlign() if periodic else BestOf([SphericalAlign(), FrameAlign()])


def align(reference: StructureLike, target: StructureLike, method: Aligner | None = None) -> Alignment:
    """Align `target` onto `reference` with `method`, by default `BestOf([SphericalAlign(), FrameAlign()])`.

    Structures that carry a cell (a `Structure` with `cell`, or an `ase.Atoms` with all `pbc` true)
    use `PeriodicAlign()` instead. The defaults do not search mirror images or lattice symmetries,
    and `SphericalAlign` can miss exact copies in tiny or highly symmetric structures; pass another
    method (for example `BranchBoundAlign()` for a certified optimum, or one with `invert=True`)
    when that matters. See `IterativeAlign.align`.
    """
    reference = as_structure(reference, "reference")
    target = as_structure(target, "target")
    return _resolve(method, (reference.cell is not None, target.cell is not None)).align(
        reference, target
    )


def align_many(
    reference: StructureLike, targets: Sequence[StructureLike] | NDArray[np.float64],
    method: Aligner | None = None, threads: int | None = None, distances_only: bool = False,
) -> Alignments:
    """`method.align_many` with the default method of `align`."""
    reference = as_structure(reference, "reference")
    targets = _listed(targets, "targets")
    targets, target_flags = _cell_flags(targets, "targets")
    flags = [reference.cell is not None, *target_flags]
    return _resolve(method, flags).align_many(reference, targets, threads, distances_only)


def pairwise(
    structures: Sequence[StructureLike] | NDArray[np.float64],
    others: Sequence[StructureLike] | NDArray[np.float64] | None = None,
    method: Aligner | None = None, threads: int | None = None, distances_only: bool = False,
) -> Alignments:
    """`method.pairwise` with the default method of `align`."""
    structures = _listed(structures, "structures")
    if others is not None:
        others = _listed(others, "others")
    structures, flags = _cell_flags(structures, "structures")
    if others is not None:
        others, other_flags = _cell_flags(others, "others")
        flags += other_flags
    return _resolve(method, flags).pairwise(structures, others, threads, distances_only)


from . import rotation  # noqa: E402,F401
