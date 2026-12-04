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
    "inverse",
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
    invert: bool
    max_iter: int
    def __new__(cls, invert: bool, max_iter: int) -> Self: ...

@final
class Spherical(_Aligner):
    scale: float
    lmax: int
    invert: bool
    n_peaks: int
    n_refine_peaks: int
    max_iter: int
    strict: bool
    def __new__(
        cls, scale: float, lmax: int, invert: bool, n_peaks: int, n_refine_peaks: int,
        max_iter: int, strict: bool,
    ) -> Self: ...

@final
class Frame(_Aligner):
    k_ref: int
    cutoff_factor: float
    n_frames: int
    invert: bool
    max_iter: int
    strict: bool
    def __new__(
        cls, k_ref: int, cutoff_factor: float, n_frames: int, invert: bool, max_iter: int,
        strict: bool,
    ) -> Self: ...

@final
class BranchBound(_Aligner):
    invert: bool
    abs_tol: float
    rel_tol: float
    max_cubes: int
    seed: str
    max_iter: int
    strict: bool
    def __new__(
        cls, invert: bool, abs_tol: float, rel_tol: float, max_cubes: int, seed: str,
        max_iter: int, strict: bool,
    ) -> Self: ...

@final
class Periodic(_Aligner):
    method_name: str
    scale: float | None
    symmetries: bool
    invert: bool
    n_peaks: int
    max_iter: int
    abs_tol: float
    rel_tol: float
    max_cubes: int
    strict: bool
    def __new__(
        cls, method: str, scale: float | None, symmetries: bool, invert: bool, n_peaks: int,
        max_iter: int, abs_tol: float, rel_tol: float, max_cubes: int, strict: bool,
    ) -> Self: ...

@final
class Best(_Aligner):
    def __new__(cls, members: list[object]) -> Self: ...

@final
class Motif:
    invert: bool
    k_ref: int
    cutoff_factor: float
    n_frames: int
    n_per_centre: int
    max_iter: int
    strict: bool
    def __new__(
        cls, invert: bool, k_ref: int, cutoff_factor: float, n_frames: int, n_per_centre: int,
        max_iter: int, strict: bool,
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
    tolerance: float
    method_name: str
    invert: bool
    k_ref: int
    n_frames: int
    max_pairs: int
    min_matched: int
    max_iter: int
    max_nodes: int
    max_expansions: int
    strict: bool
    max_work: int | None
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
def inverse(
    rotation: NDArray[np.float64], translation: list[float], inverted: bool,
    permutation: list[int], cell: _Cell,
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
