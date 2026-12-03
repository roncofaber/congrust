"""Alignment of atomic structures."""

from __future__ import annotations

import operator
import sys
from collections.abc import Sequence

import numpy as np

from . import _core

__all__ = [
    "Alignment",
    "BatchAlignment",
    "BestOf",
    "BranchBoundAlign",
    "CommonAlignment",
    "CommonSearch",
    "FrameAlign",
    "HarmonicAlign",
    "IterativeAlign",
    "MotifSearch",
    "PeriodicAlign",
    "SOURCES",
    "SphericalAlign",
    "SubAlignment",
    "groups_from_labels",
    "kabsch",
    "linear_assignment",
    "rotation",
]

__version__ = _core.__version__

_MAX_COST = 1e150

SOURCES = (
    "principal_axes", "identity", "grid_peak", "grid_peak_refined", "frame", "fallback",
    "direct", "clique", "branch_bound", "translation_peak",
)
_FALLBACK = SOURCES.index("fallback")


def _points(x, name, *, ndim=2):
    try:
        a = np.ascontiguousarray(x, dtype=np.float64)
    except TypeError as e:
        raise ValueError(f"{name} must be a numeric array: {e}") from None
    if a.ndim != ndim or a.shape[-1] != 3:
        shape = "(n, 3)" if ndim == 2 else "(m, n, 3)"
        raise ValueError(f"{name} must have shape {shape}, got {a.shape}")
    no_structures = ndim == 3 and a.shape[0] == 0 and a.shape[1] > 0
    if a.size == 0 and not no_structures:
        raise ValueError(f"{name} is empty")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} contains NaN or infinity")
    return a


def _threads(threads):
    return None if threads is None else _count(threads, "threads", 1)


def _groups(groups):
    if groups is None:
        return None
    if isinstance(groups, (str, bytes)):
        raise ValueError("groups must be a sequence of index sequences, not a string")
    try:
        members_list = list(groups)
    except TypeError:
        raise ValueError(f"groups must be a sequence of index sequences, got {groups!r}") from None
    if not members_list:
        raise ValueError("groups must not be empty")
    out = []
    for g, members in enumerate(members_list):
        try:
            a = np.asarray(members)
        except (TypeError, ValueError):
            raise ValueError(f"group {g} must be a 1-D sequence of integer indices") from None
        if a.ndim != 1 or (a.size and a.dtype.kind not in "iu"):
            raise ValueError(f"group {g} must be a 1-D sequence of integer indices")
        if a.size == 0:
            raise ValueError(f"group {g} is empty")
        if a.min() < 0 or a.max() > np.iinfo(np.uint32).max:
            raise ValueError(f"group {g} contains an index out of range")
        out.append(a.astype(np.int64).tolist())
    n = sum(len(g) for g in out)
    seen = np.zeros(n, dtype=bool)
    for members in out:
        for i in members:
            if i >= n:
                raise ValueError(
                    f"groups must contain each index 0 to {n - 1} exactly once; "
                    f"index {i} is out of range"
                )
            if seen[i]:
                raise ValueError(
                    f"groups must contain each index 0 to {n - 1} exactly once; "
                    f"index {i} appears twice"
                )
            seen[i] = True
    return out


def _apply_periodic(method, rotation, translation, inverted, permutation, target):
    return method._core.apply(
        np.ascontiguousarray(rotation, dtype=np.float64), np.asarray(translation).tolist(),
        bool(inverted), np.asarray(permutation, dtype=np.int64).tolist(), target,
    )


def _apply(rotation, translation, inverted, permutation, target):
    centred = target - target.mean(axis=-2, keepdims=True)
    picked = np.take_along_axis(centred, permutation[..., None], axis=-2)
    sign = np.where(inverted, -1.0, 1.0)[..., None, None]
    return sign * (picked @ np.swapaxes(rotation, -1, -2)) + translation[..., None, :]


class Alignment:
    """Result of aligning one target onto one reference.

    ``aligned[i] = s * rotation @ (target[permutation[i]] - centroid(target)) + translation``,
    with ``s = -1`` if ``inverted`` else ``1``.

    ``source`` names where the winning start came from (one of ``SOURCES``) and
    ``source_rank`` is its rank among the candidates of that kind, or -1 when not applicable.

    ``lower_bound`` is a proven lower bound on the best distance (the Euclidean norm, like
    ``distance``) and ``certified`` says it is within the method's tolerance of ``distance``, so
    ``distance`` is the global minimum up to that tolerance. Only `BranchBoundAlign`,
    `PeriodicAlign` with `method="branch_bound"` (and `BestOf` containing them) prove bounds; for
    every other method ``lower_bound`` is ``None`` and ``certified`` is ``False``.

    Results of `PeriodicAlign` are periodic: ``aligned = wrap(s * rotation @ target + translation)[permutation]``
    (no centring, wrapped into the cell) and are compared with the reference by minimum image.
    Their `apply` uses that convention and the cell of the method that made them.
    """

    __slots__ = (
        "distance", "rotation", "translation", "inverted", "permutation", "source", "source_rank",
        "lower_bound", "certified", "_periodic",
    )

    def __init__(self, distance, rotation, translation, inverted, permutation,
                 source="identity", source_rank=-1, lower_bound=None, certified=False,
                 _periodic=None):
        self.distance = distance
        self.rotation = rotation
        self.translation = translation
        self.inverted = inverted
        self.permutation = permutation
        self.source = source
        self.source_rank = source_rank
        self.lower_bound = lower_bound
        self.certified = certified
        self._periodic = _periodic

    @property
    def periodic(self) -> bool:
        return self._periodic is not None

    @property
    def cell(self):
        """The cell of a periodic result (a (3, 3) array), otherwise ``None``."""
        return None if self._periodic is None else self._periodic.cell

    @property
    def rmsd(self) -> float:
        return self.distance / np.sqrt(len(self.permutation))

    def apply(self, target) -> np.ndarray:
        target = _points(target, "target")
        if len(target) != len(self.permutation):
            raise ValueError(
                f"target has {len(target)} atoms, expected {len(self.permutation)}"
            )
        if self._periodic is not None:
            return _apply_periodic(
                self._periodic, self.rotation, self.translation, self.inverted,
                self.permutation, target,
            )
        return _apply(self.rotation, self.translation, self.inverted, self.permutation, target)

    def __repr__(self):
        return f"Alignment(distance={self.distance:.6g}, inverted={self.inverted})"


class BatchAlignment:
    """Results of aligning many targets onto many references.

    Arrays have leading shape ``(A, B)`` (references by targets), or ``(B,)`` for
    ``one_to_many``. Everything but ``distance`` and ``source`` is ``None`` for distance-only
    runs. ``source`` is a uint8 array of the winning start's code (indices into ``SOURCES``).

    ``lower_bound`` is a float array of proven lower bounds on the best distances and
    ``certified`` a bool array saying which cells are within the method's tolerance of their
    bound, as for `Alignment`. ``lower_bound`` is NaN, and ``certified`` False, in every cell
    where no bound is proven (every method except `BranchBoundAlign`, `PeriodicAlign` with
    ``method="branch_bound"`` and `BestOf` containing them,
    and cells where a `BestOf` ignores the bound, see there), exactly where `align` returns a
    ``lower_bound`` of ``None``. The diagonal of `all_pairs` (a structure against itself) is
    certified for every method, with a lower bound of 0. ``lower_bound`` and ``certified`` are
    filled in ``distances_only`` runs too.

    Results of `PeriodicAlign` are periodic: ``aligned = wrap(s * rotation @ target + translation)[permutation]``
    (no centring, wrapped into the cell), compared with the reference by minimum image, and `apply`
    uses that convention and the cell of the method that made them.
    """

    __slots__ = (
        "distance", "rotation", "translation", "inverted", "permutation", "source",
        "lower_bound", "certified", "_periodic",
    )

    def __init__(self, distance, rotation, translation, inverted, permutation, source,
                 lower_bound=None, certified=None, _periodic=None):
        self.distance = distance
        self.rotation = rotation
        self.translation = translation
        self.inverted = inverted
        self.permutation = permutation
        self.source = source
        self.lower_bound = lower_bound
        self.certified = certified
        self._periodic = _periodic

    @property
    def periodic(self) -> bool:
        return self._periodic is not None

    @property
    def cell(self):
        """The cell of periodic results (a (3, 3) array), otherwise ``None``."""
        return None if self._periodic is None else self._periodic.cell

    @property
    def fallbacks(self) -> int:
        """Number of pairs whose winning start was a fallback."""
        return int(np.count_nonzero(self.source == _FALLBACK))

    def apply(self, targets) -> np.ndarray:
        if self.permutation is None:
            raise ValueError("apply needs a full result, not distances_only")
        targets = _points(targets, "targets", ndim=3)
        n_targets = self.distance.shape[-1]
        if targets.shape[0] != n_targets or targets.shape[1] != self.permutation.shape[-1]:
            raise ValueError(
                f"targets must have shape ({n_targets}, {self.permutation.shape[-1]}, 3), "
                f"got {targets.shape}"
            )
        squeezed = self.distance.ndim == 1
        if self._periodic is not None:
            n_atoms = self.permutation.shape[-1]
            flat = [
                _apply_periodic(
                    self._periodic, self.rotation.reshape(-1, 3, 3)[k],
                    self.translation.reshape(-1, 3)[k], self.inverted.reshape(-1)[k],
                    self.permutation.reshape(-1, n_atoms)[k], targets[k % n_targets],
                )
                for k in range(self.distance.size)
            ]
            return np.array(flat).reshape(*self.distance.shape, n_atoms, 3)
        parts = (self.rotation, self.translation, self.inverted, self.permutation)
        if squeezed:
            parts = tuple(p[None] for p in parts)
        out = _apply(*parts, targets[None])
        return out[0] if squeezed else out

    def __repr__(self):
        return f"BatchAlignment(shape={self.distance.shape})"


def _alignment(raw, periodic=None) -> Alignment:
    distance, rotation, translation, inverted, permutation, source, source_rank = raw[:7]
    lower_bound, certified = raw[7:]
    return Alignment(
        distance, rotation, translation, inverted, permutation.view(np.int32),
        SOURCES[source], source_rank, lower_bound, certified, periodic,
    )


def _batch(raw, shape, n_atoms, periodic=None) -> BatchAlignment:
    distance, rotation, translation, inverted, permutation, source, lower_bound, certified = raw
    source = source.reshape(shape)
    certified = certified.reshape(shape)
    lower_bound = lower_bound.reshape(shape)
    if rotation is None:
        return BatchAlignment(
            distance.reshape(shape), None, None, None, None, source, lower_bound, certified,
            periodic,
        )
    return BatchAlignment(
        distance.reshape(shape),
        rotation.reshape(*shape, 3, 3),
        translation.reshape(*shape, 3),
        inverted.reshape(shape),
        permutation.view(np.int32).reshape(*shape, n_atoms),
        source,
        lower_bound,
        certified,
        periodic,
    )


class _Method:
    """Input checking and result wrapping shared by the alignment methods."""

    _periodic = None

    def _call(self, name, arrays, n_atoms, threads, distances_only):
        extra = () if n_atoms is None else (n_atoms, threads, distances_only)
        return getattr(self._core, name)(*arrays, *extra)

    def align(self, reference, target) -> Alignment:
        """Align ``target`` onto ``reference``.

        Arrays are read without holding the GIL, so they must not be modified from another
        thread while the call runs.
        """
        reference = _points(reference, "reference")
        target = _points(target, "target")
        if reference.shape != target.shape:
            raise ValueError(
                f"reference has shape {reference.shape} but target has shape {target.shape}"
            )
        return _alignment(
            self._call("align", (reference, target), None, None, None), self._periodic
        )

    def one_to_many(self, reference, targets, threads=None, distances_only=False) -> BatchAlignment:
        """Align every structure in ``targets`` (shape ``(B, n, 3)``) onto ``reference``.

        Arrays are read without holding the GIL, so they must not be modified from another
        thread while the call runs. Zero targets give empty results.
        """
        reference = _points(reference, "reference")
        targets = _points(targets, "targets", ndim=3)
        n_atoms = len(reference)
        if targets.shape[1] != n_atoms:
            raise ValueError(f"targets have {targets.shape[1]} atoms, reference has {n_atoms}")
        raw = self._call(
            "one_to_many", (reference, targets.reshape(-1, 3)), n_atoms,
            _threads(threads), bool(distances_only),
        )
        return _batch(raw, (len(targets),), n_atoms, self._periodic)

    def many_to_many(self, references, targets, threads=None, distances_only=False) -> BatchAlignment:
        """Align every structure in ``targets`` onto every structure in ``references``.

        Arrays are read without holding the GIL, so they must not be modified from another
        thread while the call runs. Zero references or targets give empty results.
        """
        references = _points(references, "references", ndim=3)
        targets = _points(targets, "targets", ndim=3)
        n_atoms = references.shape[1]
        if targets.shape[1] != n_atoms:
            raise ValueError(f"targets have {targets.shape[1]} atoms, references have {n_atoms}")
        raw = self._call(
            "many_to_many", (references.reshape(-1, 3), targets.reshape(-1, 3)), n_atoms,
            _threads(threads), bool(distances_only),
        )
        return _batch(raw, (len(references), len(targets)), n_atoms, self._periodic)

    def all_pairs(self, structures, threads=None, distances_only=False) -> BatchAlignment:
        """Align every structure in ``structures`` onto every other, in ``(B, B)`` arrays.

        The result is symmetric: each pair is aligned once and the other triangle is its
        transpose. For methods that are not symmetric (`FrameAlign`, and `BestOf` containing
        one) both directions of every pair are aligned and the lower distance is kept, so
        `all_pairs` can be lower than the corresponding `many_to_many` cells and costs twice
        as much.

        Arrays are read without holding the GIL, so they must not be modified from another
        thread while the call runs. Zero structures give empty results.
        """
        structures = _points(structures, "structures", ndim=3)
        n = len(structures)
        raw = self._call(
            "all_pairs", (structures.reshape(-1, 3),), structures.shape[1],
            _threads(threads), bool(distances_only),
        )
        return _batch(raw, (n, n), structures.shape[1], self._periodic)


def _count(value, name, minimum):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    try:
        n = operator.index(value)
    except TypeError:
        raise ValueError(f"{name} must be an integer, got {value!r}") from None
    if n < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {n}")
    if n > sys.maxsize:
        raise ValueError(f"{name} must be at most {sys.maxsize}, got {n}")
    return n


def _work(value):
    if value is None:
        return None
    if isinstance(value, (float, np.floating)):
        if not (np.isfinite(value) and float(value).is_integer()):
            raise ValueError(f"max_work must be an integer, got {value!r}")
        value = int(value)
    return _count(value, "max_work", 1)


class IterativeAlign(_Method):
    """Alignment by principal-axis starts refined with alternating assignment and rotation fits.

    `groups` is a list of index sequences; atoms are only matched within a group. The same
    index groups apply to both structures, so each group names the same atoms (for example
    one element) in the reference and in the target. They must contain each index
    `0..n-1` exactly once. With `None` all atoms form one group sized to each input.
    `invert` also tries mirror images; `max_iter` is the maximum number of rounds of
    alternating assignment and rotation fits per start. Settings are fixed at construction.
    """

    def __init__(self, groups: Sequence[Sequence[int] | np.ndarray] | None = None,
                 invert: bool = True, max_iter: int = 50):
        self._groups = _groups(groups)
        self._invert = bool(invert)
        self._max_iter = _count(max_iter, "max_iter", 1)

    def __reduce__(self):
        return (IterativeAlign, (self.groups, self.invert, self.max_iter))

    groups = property(
        lambda self: None if self._groups is None else [list(g) for g in self._groups]
    )
    invert = property(lambda self: self._invert)
    max_iter = property(lambda self: self._max_iter)

    def _call(self, name, arrays, n_atoms, threads, distances_only):
        extra = () if n_atoms is None else (n_atoms,)
        tail = () if threads is None and distances_only is None else (threads, distances_only)
        return getattr(_core, name)(
            *arrays, *extra, self._groups, self._invert, self._max_iter, *tail
        )


class SphericalAlign(_Method):
    """Global alignment by Gaussian overlap over a grid of rotations, with every peak refined.

    `scale` is the absolute Gaussian width sigma (positive), in the length units of the
    coordinates; the overlap kernel is `exp(-|a - b|**2 / (4 * scale**2))`. `lmax` is the
    harmonic cutoff (0 to 64), which sets the rotation grid; memory grows as `lmax**4`.
    `n_peaks` is the number of grid peaks used as starting rotations for permutational
    refinement (alternating assignment and Kabsch fits); `n_refine_peaks` is how many of
    the best peaks first get a local refinement off the grid by quasi-Newton (BFGS) steps on the
    overlap (0 to `n_peaks`; 0 turns it off). `groups`
    restricts matching as in `IterativeAlign`; with `None` all atoms form one group sized
    to each input. The rotation grid is built once at construction and shared by all atom
    counts. Settings are fixed at construction.

    If the grid has no peak the method falls back to an identity start, reported as source
    `fallback`; with `strict=True` it raises `ValueError` instead.
    """

    def __init__(self, scale: float = 0.8, lmax: int = 10,
                 groups: Sequence[Sequence[int] | np.ndarray] | None = None,
                 invert: bool = True, n_peaks: int = 10, n_refine_peaks: int = 1, max_iter: int = 50,
                 strict: bool = False):
        self._core = _core.Spherical(
            _real(scale, "scale"), _count(lmax, "lmax", 0), _groups(groups), bool(invert),
            _count(n_peaks, "n_peaks", 1),
            _count(n_refine_peaks, "n_refine_peaks", 0), _count(max_iter, "max_iter", 1),
            bool(strict),
        )

    def __reduce__(self):
        return (SphericalAlign, (
            self.scale, self.lmax, self.groups, self.invert,
            self.n_peaks, self.n_refine_peaks, self.max_iter, self.strict,
        ))

    scale = property(lambda self: self._core.scale)
    lmax = property(lambda self: self._core.lmax)
    groups = property(lambda self: self._core.groups)
    invert = property(lambda self: self._core.invert)
    n_peaks = property(lambda self: self._core.n_peaks)
    n_refine_peaks = property(lambda self: self._core.n_refine_peaks)
    max_iter = property(lambda self: self._core.max_iter)
    strict = property(lambda self: self._core.strict)


class HarmonicAlign(_Method):
    """`SphericalAlign` with the overlap coefficients computed from a radial projection of each structure.

    At the default `points_per_sigma` the overlap coefficients agree with `SphericalAlign`'s
    to 1e-8 relative and distances to about 1e-6; near-tied grid peaks may resolve
    differently, and a smaller `points_per_sigma` (5 or fewer) breaks that accuracy. The
    coefficients of a pair cost the same for any atom count, but the refinement of the
    starts still grows with the atoms. In timings on random 28 to 1000 atom clusters it was
    comparable to `SphericalAlign` from about 60 atoms, slower below, and never reliably
    faster, so it offers no speed advantage. Each structure is projected once and the
    projection is reused across a batch, which costs `n_groups * nodes * (lmax + 1)**2`
    complex numbers (16 bytes each) per structure, where `nodes` is `points_per_sigma` times
    (structure radius / `scale` + 7). A batch keeps every structure's projection, so the total
    memory is the per-structure cost times the number of structures. A structure whose
    projection would exceed 1 GiB (a far outlier with a small `scale`) raises `ValueError`.

    `points_per_sigma` (1 to 64) is the number of radial quadrature points per `scale`; the
    default, `None`, takes the library default, and the attribute reports the value used.
    All other settings are as in `SphericalAlign`. Settings are fixed at construction.
    """

    def __init__(self, scale: float = 0.8, lmax: int = 10,
                 groups: Sequence[Sequence[int] | np.ndarray] | None = None,
                 invert: bool = True, n_peaks: int = 10, n_refine_peaks: int = 1,
                 points_per_sigma: int | None = None, max_iter: int = 50, strict: bool = False):
        self._core = _core.Harmonic(
            _real(scale, "scale"), _count(lmax, "lmax", 0), _groups(groups), bool(invert),
            _count(n_peaks, "n_peaks", 1), _count(n_refine_peaks, "n_refine_peaks", 0),
            _count(max_iter, "max_iter", 1), bool(strict),
            None if points_per_sigma is None else _count(points_per_sigma, "points_per_sigma", 1),
        )

    def __reduce__(self):
        return (HarmonicAlign, (
            self.scale, self.lmax, self.groups, self.invert, self.n_peaks,
            self.n_refine_peaks, self.points_per_sigma, self.max_iter, self.strict,
        ))

    scale = property(lambda self: self._core.scale)
    lmax = property(lambda self: self._core.lmax)
    groups = property(lambda self: self._core.groups)
    invert = property(lambda self: self._core.invert)
    n_peaks = property(lambda self: self._core.n_peaks)
    n_refine_peaks = property(lambda self: self._core.n_refine_peaks)
    points_per_sigma = property(lambda self: self._core.points_per_sigma)
    max_iter = property(lambda self: self._core.max_iter)
    strict = property(lambda self: self._core.strict)


class FrameAlign(_Method):
    """Alignment from local atomic frames, each candidate refined by assignment and rotation fits.

    Reference frames come from ordered non-collinear pairs among the `k_ref` atoms nearest the
    reference centroid. Target atom pairs within `cutoff_factor` times the largest reference
    basis radius of the target centroid, matching in group, give candidate rotations (and
    mirrored ones when `invert`); the best `n_frames` by Hausdorff distance of a greedy
    group-wise assignment are refined. `groups` restricts matching as in `IterativeAlign`.
    Settings are fixed at construction.

    For each ordered reference pair only the 64 target pairs whose two distances to the
    centroid and mutual distance deviate least from the reference pair are scored (an exact
    copy has zero deviation, so it is always among them), each by one group-wise assignment.
    The cost is therefore about `k_ref * (k_ref - 1) * 64` assignments, twice that with
    `invert`, however many atoms there are, and each assignment grows quadratically with the
    number of atoms; only `n_frames` candidates are refined. If the cutoff leaves too few
    target atoms to form any pair, the `k_ref` target atoms nearest the centroid in each group
    of the reference basis are used instead.

    `FrameAlign` on its own is weaker than `SphericalAlign` on thermally distorted
    structures, because its candidates come from a few atoms; it is meant as a complement
    inside `BestOf`, where it recovers exact or nearly exact copies cheaply. It is not
    symmetric, see `all_pairs`.

    The method falls back to principal-axis starts, reported as source `fallback`, only when
    no frame can be built: the reference has fewer than two atoms away from its centroid, or
    all its frame pairs are collinear with it, or the target has no usable atom pair in the
    matching groups. With `strict=True` that raises `ValueError` instead. Atoms within 1e-8
    length units of a centre are not used for frames; coordinates are expected in units like
    Angstrom, and much smaller units (metres) make the frame methods fall back.
    """

    def __init__(self, groups: Sequence[Sequence[int] | np.ndarray] | None = None,
                 invert: bool = True, k_ref: int = 4, cutoff_factor: float = 1.2, n_frames: int = 8,
                 max_iter: int = 50, strict: bool = False):
        self._core = _core.Frame(
            _groups(groups), _count(k_ref, "k_ref", 2), _real(cutoff_factor, "cutoff_factor"),
            _count(n_frames, "n_frames", 1), bool(invert), _count(max_iter, "max_iter", 1),
            bool(strict),
        )

    def __reduce__(self):
        return (FrameAlign, (
            self.groups, self.invert, self.k_ref, self.cutoff_factor, self.n_frames,
            self.max_iter, self.strict,
        ))

    groups = property(lambda self: self._core.groups)
    invert = property(lambda self: self._core.invert)
    k_ref = property(lambda self: self._core.k_ref)
    cutoff_factor = property(lambda self: self._core.cutoff_factor)
    n_frames = property(lambda self: self._core.n_frames)
    max_iter = property(lambda self: self._core.max_iter)
    strict = property(lambda self: self._core.strict)


class BranchBoundAlign(_Method):
    """Global alignment with a certificate, by branch and bound over the rotation ball.

    Searches rotations (and mirror images when `invert`) with best-first branch and bound;
    atoms are matched optimally within `groups` (as in `IterativeAlign`) at every rotation.
    The result carries a proven lower bound on the best distance (`lower_bound`) and is
    `certified` when that bound is within `abs_tol + rel_tol * distance` of the distance
    found, so the distance is the global minimum up to that tolerance. When `max_cubes`
    bound evaluations are used up first the best alignment so far is returned with
    `certified=False` and the remaining gap visible in `lower_bound`; with `strict=True` that
    raises `ValueError` instead.

    `max_cubes` counts every cube bound computed, including the root cubes (two with `invert`, one without); near-tied alignments or very noisy pairs may need a larger `max_cubes` to certify. `seed` selects the starting alignment: `"spherical"` (grid peaks of a spherical
    alignment and principal-axis starts), `"iterative"` (principal-axis starts only) or
    `"none"`. A better seed only saves work. `max_iter` bounds the rounds of alternating
    assignment and rotation fits when polishing. Cost grows quickly with the number of atoms
    and the tolerance; settings are fixed at construction. Results do not depend on the number of
    threads. Alignments found by the search report source `branch_bound`.
    """

    def __init__(self, groups: Sequence[Sequence[int] | np.ndarray] | None = None,
                 invert: bool = True, abs_tol: float = 1e-6, rel_tol: float = 1e-2,
                 max_cubes: int = 200_000, seed: str = "spherical", max_iter: int = 50,
                 strict: bool = False):
        if not isinstance(seed, str):
            raise ValueError(f"seed must be a string, got {seed!r}")
        self._core = _core.BranchBound(
            _groups(groups), bool(invert), _real(abs_tol, "abs_tol"), _real(rel_tol, "rel_tol"),
            _count(max_cubes, "max_cubes", 1), seed, _count(max_iter, "max_iter", 1),
            bool(strict),
        )

    def __reduce__(self):
        return (BranchBoundAlign, (
            self.groups, self.invert, self.abs_tol, self.rel_tol, self.max_cubes, self.seed,
            self.max_iter, self.strict,
        ))

    groups = property(lambda self: self._core.groups)
    invert = property(lambda self: self._core.invert)
    abs_tol = property(lambda self: self._core.abs_tol)
    rel_tol = property(lambda self: self._core.rel_tol)
    max_cubes = property(lambda self: self._core.max_cubes)
    seed = property(lambda self: self._core.seed)
    max_iter = property(lambda self: self._core.max_iter)
    strict = property(lambda self: self._core.strict)


class PeriodicAlign(_Method):
    """Alignment of two configurations of one orthorhombic periodic system.

    `cell` is the (3, 3) cell or its three lengths; only orthorhombic cells are supported. Both
    structures are wrapped into it. The alignment is a translation, with `symmetries=True` also one
    of the lattice symmetry operations (48 for a cubic cell, 16 for a tetragonal one, 8 for an
    orthorhombic one, mirror images only when `invert`), and a permutation within `groups` (as in `IterativeAlign`; without groups
    all atoms form one group). It minimises the minimum-image distance, and the result satisfies
    ``aligned = wrap(s * rotation @ target + translation)[permutation]`` with ``s = -1`` if
    ``inverted``, compared with the reference by minimum image. Use `apply` of the result or of this
    method to move a target; a generic cluster `apply` is not defined for this convention.

    `method="fourier"` (default) finds translation peaks of a Gaussian-smoothed density overlap on
    an FFT grid (`n_peaks` candidates over all operations, `scale` the Gaussian width, default a third
    of the mean atomic spacing) and refines each by alternating assignment and translation updates
    (`max_iter` rounds); winners report source `translation_peak`. `method="branch_bound"` then
    searches fractional translations with proven bounds: the result carries `lower_bound` and is
    `certified` when that bound is within `abs_tol + rel_tol * distance` of the distance found; when
    `max_cubes` bound evaluations are used up first it returns the best alignment so far
    uncertified, or raises `ValueError` with `strict=True`. Without `symmetries` the bound covers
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
    at once, so `n_structures * n_atoms * n_groups * 577` bytes. Each worker thread also holds an FFT
    grid (up to about 400 MB for a very large cell or small `scale`). A failed allocation raises
    `MemoryError`; a cell too large for the default `scale` raises `ValueError` asking for a larger one.
    """

    def __init__(self, cell, groups: Sequence[Sequence[int] | np.ndarray] | None = None,
                 method: str = "fourier", scale: float | None = None, symmetries: bool = False,
                 invert: bool = True, n_peaks: int = 8, max_iter: int = 50,
                 abs_tol: float = 1e-6, rel_tol: float = 1e-2, max_cubes: int = 200_000,
                 strict: bool = False):
        lattice = _cell(cell)
        if lattice is None:
            raise ValueError("cell is required")
        if not isinstance(method, str):
            raise ValueError(f"method must be a string, got {method!r}")
        self._core = _core.Periodic(
            lattice, _groups(groups), method, None if scale is None else _real(scale, "scale"),
            bool(symmetries), bool(invert), _count(n_peaks, "n_peaks", 1),
            _count(max_iter, "max_iter", 1), _real(abs_tol, "abs_tol"), _real(rel_tol, "rel_tol"),
            _count(max_cubes, "max_cubes", 1), bool(strict),
        )

    def __reduce__(self):
        return (PeriodicAlign, (
            self.cell.tolist(), self.groups, self.method, self.scale, self.symmetries,
            self.invert, self.n_peaks, self.max_iter, self.abs_tol, self.rel_tol,
            self.max_cubes, self.strict,
        ))

    def apply(self, alignment, target) -> np.ndarray:
        """Moves `target` (or `targets` for a batch) by a periodic result, wrapped into this cell."""
        if not isinstance(alignment, (Alignment, BatchAlignment)) or not alignment.periodic:
            raise ValueError(
                "not a periodic alignment; PeriodicAlign.apply needs a result of a periodic method"
            )
        if not np.allclose(alignment.cell, self.cell):
            raise ValueError("the alignment was made for a different cell than this method's")
        return alignment.apply(target)

    _periodic = property(lambda self: self)
    cell = property(lambda self: np.array(self._core.lattice))
    groups = property(lambda self: self._core.groups)
    method = property(lambda self: self._core.method_name)
    scale = property(lambda self: self._core.scale)
    symmetries = property(lambda self: self._core.symmetries)
    invert = property(lambda self: self._core.invert)
    n_peaks = property(lambda self: self._core.n_peaks)
    max_iter = property(lambda self: self._core.max_iter)
    abs_tol = property(lambda self: self._core.abs_tol)
    rel_tol = property(lambda self: self._core.rel_tol)
    max_cubes = property(lambda self: self._core.max_cubes)
    strict = property(lambda self: self._core.strict)


class BestOf(_Method):
    """Runs several methods and keeps the lowest distance for each pair.

    `methods` is a non-empty sequence of `IterativeAlign`, `SphericalAlign`,
    `HarmonicAlign`, `FrameAlign`, `BranchBoundAlign` or `PeriodicAlign` objects. Periodic members
    must all share one cell and cannot be mixed with the others; results are then periodic and
    their `apply` uses that cell. Exact ties go to the earlier method. `source` is that of the
    winning method. With a `BranchBoundAlign` member the result keeps its proven `lower_bound`
    (the largest among such members) whichever member wins, and is `certified` when that
    bound is within the tolerance of any bounding member at the winning distance. A
    `BranchBoundAlign` with `invert=False` does not search mirror images, so its bound is
    ignored (no bound, not certified) when any member of the `BestOf` has `invert=True`. The same
    holds for lattice operations: a `PeriodicAlign` bound is ignored when its member does not search
    mirror images (`invert=False` or `symmetries=False`) while another member does, or when it
    does not search lattice symmetry operations (`symmetries=False`) while another member does.
    All members must partition the atoms the same way, otherwise a match of one member could
    cross the groups of another. Members with explicit groups must all have the same
    partition (the order of groups and of atoms within them does not matter), or
    `ValueError` is raised; members without groups adopt that partition, and with no explicit
    partition at all every member treats the atoms as one group sized to each input. Members
    are read when the object is built.
    """

    def __init__(
        self,
        methods: Sequence[
            IterativeAlign | SphericalAlign | HarmonicAlign | FrameAlign | BranchBoundAlign
            | PeriodicAlign
        ],
    ):
        if isinstance(methods, (str, bytes)):
            raise ValueError("methods must be a sequence of alignment methods")
        try:
            methods = tuple(methods)
        except TypeError:
            raise ValueError("methods must be a sequence of alignment methods") from None
        specs = []
        for m in methods:
            if isinstance(m, IterativeAlign):
                specs.append((m.groups, m.invert, m.max_iter))
            elif isinstance(
                m, (SphericalAlign, HarmonicAlign, FrameAlign, BranchBoundAlign, PeriodicAlign)
            ):
                specs.append(m._core)
            else:
                raise ValueError(
                    "methods must be IterativeAlign, SphericalAlign, HarmonicAlign, FrameAlign, "
                    f"BranchBoundAlign or PeriodicAlign objects, got {type(m).__name__}"
                )
        if not specs:
            raise ValueError("methods must not be empty")
        self._methods = methods
        self._core = _core.Best(specs)
        self._periodic = next(
            (m for m in methods if isinstance(m, PeriodicAlign)), None
        )

    def __reduce__(self):
        return (BestOf, (list(self._methods),))

    methods = property(lambda self: self._methods)


def kabsch(reference, target, inverted: bool = False) -> Alignment:
    """Best rotation for atoms already in matching order; with ``inverted=True`` the fit is always made with inversion (a proper rotation otherwise), and the two orientations are never compared."""
    reference = _points(reference, "reference")
    target = _points(target, "target")
    if reference.shape != target.shape:
        raise ValueError(
            f"reference has shape {reference.shape} but target has shape {target.shape}"
        )
    return _alignment(_core.kabsch_fit(reference, target, bool(inverted)))


def linear_assignment(cost):
    """Minimum-cost assignment, returning ``(rows, cols)`` like scipy's ``linear_sum_assignment``."""
    try:
        cost = np.ascontiguousarray(cost, dtype=np.float64)
    except (TypeError, ValueError) as e:
        raise ValueError(f"cost must be a numeric array: {e}") from None
    if cost.ndim != 2:
        raise ValueError(f"cost must be 2-D, got shape {cost.shape}")
    if not np.isfinite(cost).all():
        raise ValueError("cost contains NaN or infinity")
    if cost.size and np.abs(cost).max() > _MAX_COST:
        raise ValueError(f"cost entries must not exceed {_MAX_COST:g} in magnitude")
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
        raise ValueError(f"{name} must be a number, got {value!r}")
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be a number, got {value!r}") from None


def _cell(cell):
    if cell is None:
        return None
    try:
        a = np.asarray(cell, dtype=np.float64)
    except (TypeError, ValueError) as e:
        raise ValueError(f"cell must be numeric: {e}") from None
    if a.shape == (3,):
        a = np.diag(a)
    if a.shape != (3, 3):
        raise ValueError(f"cell must have shape (3, 3) or (3,), got {a.shape}")
    lattice = a.tolist()
    _core.check_cell(lattice)
    return lattice


def _labels(symbols, n, name):
    if isinstance(symbols, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of labels, not a single string")
    labels = []
    try:
        for s in symbols:
            hash(s)
            labels.append(str(s))
    except TypeError:
        raise ValueError(f"{name} must be a sequence of hashable labels") from None
    if len(labels) != n:
        raise ValueError(f"{name} has {len(labels)} labels for {n} atoms")
    return labels


def _label_pair(a, a_symbols, b, b_symbols, names):
    if (a_symbols is None) != (b_symbols is None):
        raise ValueError(f"{names[0]} and {names[1]} must both be given or both be None")
    if a_symbols is None:
        return ["0"] * len(a), ["0"] * len(b)
    return _labels(a_symbols, len(a), names[0]), _labels(b_symbols, len(b), names[1])


def _structure_labels(first, first_symbols, structures, structures_symbols, first_name):
    if (first_symbols is None) != (structures_symbols is None):
        raise ValueError(
            f"{first_name} and structures_symbols must both be given or both be None"
        )
    if structures_symbols is None:
        return ["0"] * len(first), [["0"] * len(s) for s in structures]
    structures_symbols = list(structures_symbols)
    if len(structures_symbols) != len(structures):
        raise ValueError(
            f"structures_symbols has {len(structures_symbols)} entries for "
            f"{len(structures)} structures"
        )
    return _labels(first_symbols, len(first), first_name), [
        _labels(sym, len(s), f"structures_symbols[{i}]")
        for i, (sym, s) in enumerate(zip(structures_symbols, structures))
    ]


class SubAlignment:
    """Result of matching a smaller structure (the motif) inside a larger one.

    The smaller structure is the reference and the larger is moved onto it, whichever order the
    arguments came in; `swapped` is true when the first argument was the larger one. With
    `target_u` the target positions unwrapped around the winning centre (the raw positions for
    a cluster) and `c = matched_centroid`, the aligned matched atoms are
    `aligned[i] = s * rotation @ (target_u[permutation[i]] - c) + translation`, with `s = -1` if
    `inverted` else 1 and `translation` the centroid of the motif.

    `permutation` holds, for every motif atom, the index of its match in the larger structure;
    `unmatched` lists the other atoms of the larger structure. `images` is `None` for a
    cluster, else an integer array of shape `(n_motif, 3)` with the lattice shift of each matched
    atom. `source` and `source_rank` are as in `Alignment`.
    """

    __slots__ = (
        "distance", "rotation", "translation", "matched_centroid", "inverted", "permutation",
        "unmatched", "images", "swapped", "source", "source_rank",
    )

    def __init__(self, distance, rotation, translation, matched_centroid, inverted, permutation,
                 unmatched, images, swapped, source="direct", source_rank=-1):
        self.distance = distance
        self.rotation = rotation
        self.translation = translation
        self.matched_centroid = matched_centroid
        self.inverted = inverted
        self.permutation = permutation
        self.unmatched = unmatched
        self.images = images
        self.swapped = swapped
        self.source = source
        self.source_rank = source_rank

    @property
    def rmsd(self) -> float:
        return self.distance / np.sqrt(len(self.permutation))

    def _transform(self, points):
        sign = -1.0 if self.inverted else 1.0
        return sign * ((points - self.matched_centroid) @ self.rotation.T) + self.translation

    def apply(self, structure) -> np.ndarray:
        """Moves every atom of the larger structure; not available for periodic matches."""
        if self.images is not None:
            raise ValueError("apply is not defined for a periodic match, use matched_positions")
        return self._transform(_points(structure, "structure"))

    def matched_positions(self, structure, cell=None) -> np.ndarray:
        """The aligned matched atoms in motif order, unwrapped when the match is periodic."""
        structure = _points(structure, "structure")
        if len(self.permutation) and self.permutation.max() >= len(structure):
            raise ValueError(
                f"structure has {len(structure)} atoms but the match uses index "
                f"{self.permutation.max()}"
            )
        picked = structure[self.permutation]
        if self.images is not None:
            lattice = _cell(cell)
            if lattice is None:
                raise ValueError("a periodic match needs the cell to unwrap its atoms")
            picked = picked + self.images @ np.asarray(lattice)
        return self._transform(picked)

    def __repr__(self):
        return (f"SubAlignment(distance={self.distance:.6g}, inverted={self.inverted}, "
                f"swapped={self.swapped})")


def _sub_alignment(raw) -> SubAlignment:
    (distance, rotation, translation, centroid, inverted, permutation, unmatched, images,
     swapped, source, source_rank) = raw
    return SubAlignment(
        distance, rotation, translation, centroid, inverted,
        permutation.astype(np.int64), unmatched.astype(np.int64), images, swapped,
        SOURCES[source], source_rank,
    )


class MotifSearch:
    """Finds a smaller structure (the motif) inside a larger one, a cluster or a periodic box.

    The smaller of the two structures is the motif, whichever is passed first. Atoms are paired
    by label (`symbols`, any hashable values converted with `str`; `None` gives every atom the
    same label, and both structures must then be unlabelled): the motif may use a subset of the
    atoms of each label of the larger structure, target atoms with labels absent from the
    motif are never matched, and a motif label missing from the larger structure, or with more
    atoms than it has, raises `ValueError`.

    Candidate centres are atoms of the larger structure carrying the label of the motif atom
    nearest the motif centroid. Frames from ordered pairs among the `k_ref` motif atoms nearest
    that atom are matched to frames around each centre within `cutoff_factor` times the largest
    distance of a motif atom from it (at least 1), the best `n_frames` are refined by rectangular
    assignment and rotation fits (`max_iter` rounds), and `invert` also tries mirror images.
    `find_all` refines the best `n_per_centre` distinct candidates of each centre. Atoms within
    1e-8 length units of a centre are not used for frames; coordinates are expected in units
    like Angstrom, and much smaller units (metres) make the method fall back. If no
    centre yields a candidate the method falls back to principal-axis starts reported as source
    `fallback`, or with `strict=True` raises `ValueError`.

    A `cell` is a (3, 3) array of lattice rows or a length-3 diagonal; it is the cell of the larger
    structure (the periodic box), whichever argument that is, and of the second argument when
    both have the same size. The extraction radius must not exceed half the shortest perpendicular width of the
    cell, otherwise `ValueError` names the supercell needed. Settings are fixed at construction.
    Arrays are read without holding the GIL, so they must not be modified from another thread
    while a call runs.
    """

    def __init__(self, invert: bool = True, k_ref: int = 4, cutoff_factor: float = 1.2,
                 n_frames: int = 8, n_per_centre: int = 8, max_iter: int = 50,
                 strict: bool = False):
        self._core = _core.Motif(
            bool(invert), _count(k_ref, "k_ref", 2), _real(cutoff_factor, "cutoff_factor"),
            _count(n_frames, "n_frames", 1), _count(n_per_centre, "n_per_centre", 1),
            _count(max_iter, "max_iter", 1), bool(strict),
        )

    def __reduce__(self):
        return (MotifSearch, (
            self.invert, self.k_ref, self.cutoff_factor, self.n_frames, self.n_per_centre,
            self.max_iter, self.strict,
        ))

    invert = property(lambda self: self._core.invert)
    k_ref = property(lambda self: self._core.k_ref)
    cutoff_factor = property(lambda self: self._core.cutoff_factor)
    n_frames = property(lambda self: self._core.n_frames)
    n_per_centre = property(lambda self: self._core.n_per_centre)
    max_iter = property(lambda self: self._core.max_iter)
    strict = property(lambda self: self._core.strict)

    def align(self, motif, structure, motif_symbols=None, structure_symbols=None,
              cell=None) -> SubAlignment:
        """The best match of the smaller of `motif` and `structure` inside the larger.

        `cell` is the cell of the larger structure (the periodic box).
        """
        motif = _points(motif, "motif")
        structure = _points(structure, "structure")
        labels = _label_pair(
            motif, motif_symbols, structure, structure_symbols,
            ("motif_symbols", "structure_symbols"),
        )
        return _sub_alignment(self._core.align(motif, labels[0], structure, labels[1], _cell(cell)))

    def find_all(self, motif, structure, motif_symbols=None, structure_symbols=None, cell=None,
                 max_rmsd=None, top_k=None, max_overlap=0.5) -> list[SubAlignment]:
        """Every distinct occurrence of the smaller structure in the larger, best first.

        Needs `max_rmsd`, `top_k` or both. Results are ordered by distance (ties by centre and
        rank). One is dropped when it shares more than `max_overlap` (0 to 1) of the motif's
        atoms with a better one already kept. When no frame candidate exists the single
        fallback result is returned (subject to the filters). `cell` is the cell of the larger
        structure (the periodic box).
        """
        motif = _points(motif, "motif")
        structure = _points(structure, "structure")
        labels = _label_pair(
            motif, motif_symbols, structure, structure_symbols,
            ("motif_symbols", "structure_symbols"),
        )
        raw = self._core.find_all(
            motif, labels[0], structure, labels[1], _cell(cell),
            None if max_rmsd is None else _real(max_rmsd, "max_rmsd"),
            None if top_k is None else _count(top_k, "top_k", 1),
            _real(max_overlap, "max_overlap"),
        )
        return [_sub_alignment(r) for r in raw]

    def one_to_many(self, motif, structures, motif_symbols=None, structures_symbols=None,
                    cells=None, threads=None) -> list[SubAlignment]:
        """`align` of one motif against each structure of a list of arrays of any sizes.

        `structures_symbols` and `cells` are lists with one entry per structure (`cells`
        entries may be `None`), each the cell of the larger of the motif and that structure (the
        periodic box). Results are in input order and do not depend on `threads`; the first
        failing structure raises.
        """
        motif = _points(motif, "motif")
        structures = [_points(s, f"structures[{i}]") for i, s in enumerate(structures)]
        motif_labels, labels = _structure_labels(
            motif, motif_symbols, structures, structures_symbols, "motif_symbols"
        )
        raw = self._core.one_to_many(
            motif, motif_labels, structures, labels, _cells(cells, len(structures)),
            _threads(threads),
        )
        return [_sub_alignment(r) for r in raw]


class CommonAlignment:
    """Largest common part of two structures A and B found by `CommonSearch`.

    `pairs_a[k]` and `pairs_b[k]` are the matched atoms (`pairs_a` is sorted); `unmatched_a` and
    `unmatched_b` list the others. With `a_u` and `b_u` the atoms of A and B, those of the
    periodic structure (`periodic`) unwrapped as `x_u[pairs[k]] = x[pairs[k]] + images[k] @ cell`
    and those of a cluster unchanged, and `c = matched_centroid`, the matched atoms of B move onto
    those of A as `aligned[k] = s * rotation @ (b_u[pairs_b[k]] - c) + translation`, with
    `s = -1` if `inverted` else 1 and `translation` the centroid of the matched atoms of A.
    Every matched pair lies within `tolerance` after the motion; `distance` is the Euclidean norm
    of the pair distances and `rmsd = distance / sqrt(n_matched)`.

    `images` is `None` for a cluster, else an integer array of shape `(n_matched, 3)` with
    the lattice shift of each matched atom of the periodic structure, which `periodic` names
    (`'a'` or `'b'`, `None` for a cluster). `source` and
    `source_rank` are as in `Alignment`. The exact method sets `upper_bound`, a proven
    bound on the size of the common part, and `exact_completed`; `certified` is true when the
    match reaches the bound. A result of the exact method that is not certified may come from the
    frames search that follows it (`source` `'frame'`, `exact_completed` true, `upper_bound` set).
    `search_complete` is false when the frames search stopped at `max_work`: the result then
    comes from the best candidates found by that point and may be smaller than the best common part.
    """

    __slots__ = (
        "distance", "rotation", "translation", "matched_centroid", "inverted", "pairs_a",
        "pairs_b", "unmatched_a", "unmatched_b", "images", "tolerance", "source", "source_rank",
        "upper_bound", "exact_completed", "periodic", "search_complete",
    )

    def __init__(self, distance, rotation, translation, matched_centroid, inverted, pairs_a,
                 pairs_b, unmatched_a, unmatched_b, images, tolerance, source="direct",
                 source_rank=-1, upper_bound=None, exact_completed=False, periodic=None,
                 search_complete=True):
        self.distance = distance
        self.rotation = rotation
        self.translation = translation
        self.matched_centroid = matched_centroid
        self.inverted = inverted
        self.pairs_a = pairs_a
        self.pairs_b = pairs_b
        self.unmatched_a = unmatched_a
        self.unmatched_b = unmatched_b
        self.images = images
        self.tolerance = tolerance
        self.source = source
        self.source_rank = source_rank
        self.upper_bound = upper_bound
        self.exact_completed = exact_completed
        self.periodic = periodic
        self.search_complete = search_complete

    @property
    def n_matched(self) -> int:
        return len(self.pairs_a)

    @property
    def rmsd(self) -> float:
        return self.distance / np.sqrt(len(self.pairs_a))

    @property
    def certified(self) -> bool:
        return self.upper_bound is not None and self.upper_bound == len(self.pairs_a)

    def apply(self, b) -> np.ndarray:
        """Moves every atom of B; not available when B is the periodic structure."""
        if self.periodic == "b":
            raise ValueError("apply is not defined when b is the periodic structure, unwrap its atoms with images")
        sign = -1.0 if self.inverted else 1.0
        b = _points(b, "b")
        return sign * ((b - self.matched_centroid) @ self.rotation.T) + self.translation

    def __getstate__(self):
        return tuple(getattr(self, name) for name in self.__slots__)

    def __setstate__(self, state):
        self.search_complete = True
        for name, value in zip(self.__slots__, state):
            setattr(self, name, value)

    def __repr__(self):
        return (f"CommonAlignment(n_matched={self.n_matched}, rmsd={self.rmsd:.6g}, "
                f"inverted={self.inverted}, source={self.source!r})")


def _common_alignment(raw) -> CommonAlignment | None:
    if raw is None:
        return None
    ((distance, rotation, translation, centroid, inverted, tolerance),
     (pairs_a, pairs_b, unmatched_a, unmatched_b, images, periodic),
     (source, source_rank, upper_bound, completed, search_complete)) = raw
    return CommonAlignment(
        distance, rotation, translation, centroid, inverted,
        pairs_a.astype(np.int64), pairs_b.astype(np.int64),
        unmatched_a.astype(np.int64), unmatched_b.astype(np.int64), images, tolerance,
        SOURCES[source], source_rank, upper_bound, completed, periodic, search_complete,
    )


def _cells(cells, n):
    if cells is None:
        return [None] * n
    try:
        ambiguous = np.shape(cells) == (3, 3)
    except ValueError:
        ambiguous = False
    if ambiguous:
        raise ValueError(
            "cells of shape (3, 3) is ambiguous (one 3x3 cell or three diagonals); "
            "pass a list with one 3x3 cell per structure, e.g. [cell] * len(structures)"
        )
    lattices = [_cell(c) for c in cells]
    if len(lattices) != n:
        raise ValueError(f"cells has {len(lattices)} entries for {n} structures")
    return lattices


class CommonSearch:
    """Finds the largest set of same-label atom pairs of two structures that one rigid motion
    brings within `tolerance` (required, in the unit of the coordinates).

    Atoms are paired by label (`symbols`, any hashable values converted with `str`; `None`
    gives every atom the same label, and both structures must then be unlabelled); only labels
    present in both structures can match. A result with fewer than `min_matched` pairs is no
    common part and `align` returns `None`.

    `method="frames"` tries every same-label centre pair, builds candidate frames from the
    `k_ref` atoms nearest the centre, scores them by a greedy count within the tolerance and
    refines the best `n_frames` (`max_iter` rounds); it also handles periodic structures.
    `method="exact"` searches a consistency graph whose nodes are all same-label atom pairs (at
    most `max_nodes`), with a budget of `max_expansions` units, one per branch node of the clique
    search and 1000 per clique visited (each visit runs two refinements; the default is at most
    about a thousand visits, a few seconds on clusters of tens of atoms). It reports a proven
    `upper_bound` and does not support a cell. When a guard is reached the frames result is
    returned with `exact_completed=False`, or with `strict=True` `ValueError` is raised.
    `invert` also tries mirror images.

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
    false; with `strict=True` `ValueError` naming `max_work` is raised instead. The limit is
    applied to each role separately when equal sizes are searched twice. A search stopped by the
    limit that finds no common part of `min_matched` atoms raises `ValueError` too, since
    there is no result to flag.

    The smaller structure is the reference; equal sizes without a cell are searched with both roles,
    each with its own `max_expansions` budget so the cost can double, and the better result kept,
    so the order of the arguments does not matter. Atoms within 1e-8 length units of a centre are
    not used for frames; coordinates are expected in units like Angstrom, and much smaller units
    (metres) make the frame search fall back. A `cell` is a (3, 3)
    array of lattice rows or a length-3 diagonal; it is the cell of the larger structure (of
    `b` when equal), and `images` of the result belong to its atoms, `periodic` naming that
    side. Centres whose environment (the extent of the smaller structure around the atom plus twice
    the tolerance) exceeds half the shortest perpendicular width of the cell are skipped; if none
    fits, `ValueError` names the supercell needed. Settings are fixed at
    construction. Arrays are read without holding the GIL, so they must not be modified from
    another thread while a call runs.
    """

    def __init__(self, tolerance, method: str = "frames", invert: bool = True, k_ref: int = 4,
                 n_frames: int = 16, max_pairs: int = 64, min_matched: int = 3,
                 max_iter: int = 50, max_nodes: int = 4000, max_expansions: int = 1_000_000,
                 strict: bool = False, max_work: int | float | None = None):
        tolerance = _real(tolerance, "tolerance")
        if not (np.isfinite(tolerance) and tolerance > 0.0):
            raise ValueError(f"tolerance must be finite and positive, got {tolerance!r}")
        if method not in ("frames", "exact"):
            raise ValueError(f"method must be 'frames' or 'exact', got {method!r}")
        self._core = _core.Common(
            tolerance, method, bool(invert), _count(k_ref, "k_ref", 2),
            _count(n_frames, "n_frames", 1), _count(max_pairs, "max_pairs", 1),
            _count(min_matched, "min_matched", 1), _count(max_iter, "max_iter", 1),
            _count(max_nodes, "max_nodes", 1), _count(max_expansions, "max_expansions", 1),
            bool(strict), _work(max_work),
        )

    def __reduce__(self):
        return (CommonSearch, (
            self.tolerance, self.method, self.invert, self.k_ref, self.n_frames, self.max_pairs,
            self.min_matched, self.max_iter, self.max_nodes, self.max_expansions,
            self.strict, self.max_work,
        ))

    tolerance = property(lambda self: self._core.tolerance)
    method = property(lambda self: self._core.method_name)
    invert = property(lambda self: self._core.invert)
    k_ref = property(lambda self: self._core.k_ref)
    n_frames = property(lambda self: self._core.n_frames)
    max_pairs = property(lambda self: self._core.max_pairs)
    min_matched = property(lambda self: self._core.min_matched)
    max_iter = property(lambda self: self._core.max_iter)
    max_nodes = property(lambda self: self._core.max_nodes)
    max_expansions = property(lambda self: self._core.max_expansions)
    max_work = property(lambda self: self._core.max_work)
    strict = property(lambda self: self._core.strict)

    def align(self, a, b, a_symbols=None, b_symbols=None, cell=None) -> CommonAlignment | None:
        """The largest common part of `a` and `b`, or `None` below `min_matched` pairs.

        `cell` is the cell of the larger structure (of `b` when the sizes are equal).
        """
        a = _points(a, "a")
        b = _points(b, "b")
        labels = _label_pair(a, a_symbols, b, b_symbols, ("a_symbols", "b_symbols"))
        return _common_alignment(self._core.align(a, labels[0], b, labels[1], _cell(cell)))

    def one_to_many(self, a, structures, a_symbols=None, structures_symbols=None, cells=None,
                    threads=None) -> list[CommonAlignment | None]:
        """`align` of `a` against each structure of a list of arrays of any sizes.

        `structures_symbols` and `cells` are lists with one entry per structure (`cells`
        entries may be `None`), each the cell of the larger of `a` and that structure. Results
        are in input order and do not depend on `threads`; the first failing structure raises.
        """
        a = _points(a, "a")
        structures = [_points(s, f"structures[{i}]") for i, s in enumerate(structures)]
        a_labels, labels = _structure_labels(
            a, a_symbols, structures, structures_symbols, "a_symbols"
        )
        raw = self._core.one_to_many(
            a, a_labels, structures, labels, _cells(cells, len(structures)), _threads(threads),
        )
        return [_common_alignment(r) for r in raw]


def groups_from_labels(labels) -> list[np.ndarray]:
    """Index groups of equal labels, ordered by first appearance."""
    if isinstance(labels, (str, bytes)):
        raise ValueError("labels must be a sequence of labels, not a single string")
    slots: dict = {}
    for i, label in enumerate(labels):
        slots.setdefault(label, []).append(i)
    return [np.asarray(members, dtype=np.int64) for members in slots.values()]


from . import ase  # noqa: E402,F401
from . import rotation  # noqa: E402,F401
