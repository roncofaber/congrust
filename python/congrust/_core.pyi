from typing import final

import numpy as np
from numpy.typing import NDArray
from typing_extensions import Self

__all__ = [
    "Best",
    "BranchBound",
    "Common",
    "Frame",
    "Iterative",
    "Motif",
    "Periodic",
    "Spherical",
    "__version__",
    "assign",
    "complex_wigner_d",
    "euler_to_rotations",
    "kabsch_fit",
    "real_wigner_d",
    "rotate_l",
    "rotations_to_euler",
]

__version__: str

_Labels = tuple[NDArray[np.uint32], list[int | str]] | None
_Cell = list[list[float]] | None
_In = tuple[NDArray[np.float64], _Labels, NDArray[np.float64] | None, _Cell]
_Many = list[_In] | NDArray[np.float64]
_Alignment = tuple[
    tuple[float, float, float, bool, int, int, float | None, bool],
    tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.uint32]],
    str,
    _Cell,
]
_Batch = tuple[
    tuple[
        NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.uint8],
        NDArray[np.float64], NDArray[np.bool_], NDArray[np.uint8],
    ],
    tuple[
        NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_], NDArray[np.uint32],
        NDArray[np.int32],
    ] | None,
    list[str],
    _Cell,
]
_Match = tuple[
    tuple[float, float, float, bool, bool, int, int],
    tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    tuple[NDArray[np.uint32], NDArray[np.uint32], NDArray[np.int32] | None],
    str | None,
]
_CommonResult = tuple[
    tuple[
        tuple[float, float, float, bool, float],
        tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    ],
    tuple[
        NDArray[np.uint32], NDArray[np.uint32], NDArray[np.uint32], NDArray[np.uint32],
        NDArray[np.int32] | None, str | None,
    ],
    tuple[int, int, int | None, bool, bool],
]

class _Aligner:
    def align(self, reference: _In, target: _In) -> _Alignment: ...
    def align_many(
        self, reference: _In, targets: _Many, threads: int | None, distances_only: bool,
    ) -> _Batch: ...
    def pairwise(
        self, structures: _Many, others: _Many | None, threads: int | None,
        distances_only: bool,
    ) -> _Batch: ...

@final
class Iterative(_Aligner):
    @property
    def invert(self) -> bool: ...
    @property
    def max_iter(self) -> int: ...
    def __new__(cls, invert: bool, max_iter: int) -> Self: ...

@final
class Spherical(_Aligner):
    @property
    def scale(self) -> float: ...
    @property
    def lmax(self) -> int: ...
    @property
    def invert(self) -> bool: ...
    @property
    def n_peaks(self) -> int: ...
    @property
    def n_refine_peaks(self) -> int: ...
    @property
    def max_iter(self) -> int: ...
    @property
    def strict(self) -> bool: ...
    def __new__(
        cls, scale: float, lmax: int, invert: bool, n_peaks: int, n_refine_peaks: int,
        max_iter: int, strict: bool,
    ) -> Self: ...

@final
class Frame(_Aligner):
    @property
    def k_ref(self) -> int: ...
    @property
    def cutoff_factor(self) -> float: ...
    @property
    def n_frames(self) -> int: ...
    @property
    def invert(self) -> bool: ...
    @property
    def max_iter(self) -> int: ...
    @property
    def strict(self) -> bool: ...
    def __new__(
        cls, k_ref: int, cutoff_factor: float, n_frames: int, invert: bool, max_iter: int,
        strict: bool,
    ) -> Self: ...

@final
class BranchBound(_Aligner):
    @property
    def invert(self) -> bool: ...
    @property
    def abs_tol(self) -> float: ...
    @property
    def rel_tol(self) -> float: ...
    @property
    def max_cubes(self) -> int: ...
    @property
    def seed(self) -> str: ...
    @property
    def max_iter(self) -> int: ...
    @property
    def strict(self) -> bool: ...
    def __new__(
        cls, invert: bool, abs_tol: float, rel_tol: float, max_cubes: int, seed: str,
        max_iter: int, strict: bool,
    ) -> Self: ...

@final
class Periodic(_Aligner):
    @property
    def method_name(self) -> str: ...
    @property
    def scale(self) -> float | None: ...
    @property
    def symmetries(self) -> bool: ...
    @property
    def invert(self) -> bool: ...
    @property
    def n_peaks(self) -> int: ...
    @property
    def max_iter(self) -> int: ...
    @property
    def abs_tol(self) -> float: ...
    @property
    def rel_tol(self) -> float: ...
    @property
    def max_cubes(self) -> int: ...
    @property
    def strict(self) -> bool: ...
    def __new__(
        cls, method: str, scale: float | None, symmetries: bool, invert: bool, n_peaks: int,
        max_iter: int, abs_tol: float, rel_tol: float, max_cubes: int, strict: bool,
    ) -> Self: ...

@final
class Best(_Aligner):
    def __new__(cls, members: list[object]) -> Self: ...

@final
class Motif:
    @property
    def invert(self) -> bool: ...
    @property
    def k_ref(self) -> int: ...
    @property
    def cutoff_factor(self) -> float: ...
    @property
    def n_frames(self) -> int: ...
    @property
    def n_per_center(self) -> int: ...
    @property
    def max_iter(self) -> int: ...
    @property
    def strict(self) -> bool: ...
    @property
    def centers(self) -> list[int] | None: ...
    def __new__(
        cls, invert: bool, k_ref: int, cutoff_factor: float, n_frames: int, n_per_center: int,
        max_iter: int, strict: bool, centers: list[int] | None,
    ) -> Self: ...
    def align(self, motif: _In, target: _In) -> _Match: ...
    def find_all(
        self, motif: _In, target: _In, max_rmsd: float | None, top_k: int | None,
        max_overlap: float,
    ) -> list[_Match]: ...
    def align_many(
        self, motif: _In, targets: _Many, threads: int | None,
    ) -> list[_Match]: ...

@final
class Common:
    @property
    def tolerance(self) -> float: ...
    @property
    def method_name(self) -> str: ...
    @property
    def invert(self) -> bool: ...
    @property
    def k_ref(self) -> int: ...
    @property
    def n_frames(self) -> int: ...
    @property
    def max_pairs(self) -> int: ...
    @property
    def min_matched(self) -> int: ...
    @property
    def max_iter(self) -> int: ...
    @property
    def max_nodes(self) -> int: ...
    @property
    def max_expansions(self) -> int: ...
    @property
    def strict(self) -> bool: ...
    @property
    def max_work(self) -> int | None: ...
    def __new__(
        cls, tolerance: float, method: str, invert: bool, k_ref: int, n_frames: int,
        max_pairs: int, min_matched: int, max_iter: int, max_nodes: int, max_expansions: int,
        strict: bool, max_work: int | None,
    ) -> Self: ...
    def align(self, a: _In, b: _In) -> _CommonResult | None: ...
    def align_many(
        self, a: _In, targets: _Many, threads: int | None,
    ) -> list[_CommonResult | None]: ...

def kabsch_fit(
    reference: NDArray[np.float64], target: NDArray[np.float64], inverted: bool
) -> _Alignment: ...
def real_wigner_d(
    l: int, rotations: NDArray[np.float64], order: str
) -> NDArray[np.float64]: ...
def complex_wigner_d(
    l: int, rotations: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def rotate_l(
    data: NDArray[np.float64], ls: list[int], rotation: NDArray[np.float64], inverted: bool,
    order: str,
) -> NDArray[np.float64]: ...
def euler_to_rotations(angles: NDArray[np.float64]) -> NDArray[np.float64]: ...
def rotations_to_euler(rotations: NDArray[np.float64]) -> NDArray[np.float64]: ...
def assign(cost: NDArray[np.float64]) -> NDArray[np.int64]: ...
