import numpy as np
from numpy.typing import NDArray

__version__: str

_Alignment = tuple[
    float, NDArray[np.float64], NDArray[np.float64], bool, NDArray[np.uint32], int, int
]
_Batch = tuple[
    NDArray[np.float64],
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    NDArray[np.bool_] | None,
    NDArray[np.uint32] | None,
    NDArray[np.uint8],
]
_Groups = list[list[int]] | None

class Spherical:
    scale: float
    lmax: int
    invert: bool
    n_peaks: int
    n_refine_peaks: int
    max_iter: int
    strict: bool
    groups: _Groups
    def __init__(
        self, scale: float, lmax: int, groups: _Groups, invert: bool, n_peaks: int,
        n_refine_peaks: int, max_iter: int, strict: bool,
    ) -> None: ...
    def align(self, reference: NDArray[np.float64], target: NDArray[np.float64]) -> _Alignment: ...
    def one_to_many(
        self, reference: NDArray[np.float64], targets: NDArray[np.float64], n_atoms: int,
        threads: int | None, distances_only: bool,
    ) -> _Batch: ...
    def many_to_many(
        self, references: NDArray[np.float64], targets: NDArray[np.float64], n_atoms: int,
        threads: int | None, distances_only: bool,
    ) -> _Batch: ...
    def all_pairs(
        self, structures: NDArray[np.float64], n_atoms: int,
        threads: int | None, distances_only: bool,
    ) -> _Batch: ...

class Frame:
    k_ref: int
    cutoff_factor: float
    n_frames: int
    invert: bool
    max_iter: int
    strict: bool
    groups: _Groups
    def __init__(
        self, groups: _Groups, k_ref: int, cutoff_factor: float, n_frames: int, invert: bool,
        max_iter: int, strict: bool,
    ) -> None: ...
    def align(self, reference: NDArray[np.float64], target: NDArray[np.float64]) -> _Alignment: ...
    def one_to_many(
        self, reference: NDArray[np.float64], targets: NDArray[np.float64], n_atoms: int,
        threads: int | None, distances_only: bool,
    ) -> _Batch: ...
    def many_to_many(
        self, references: NDArray[np.float64], targets: NDArray[np.float64], n_atoms: int,
        threads: int | None, distances_only: bool,
    ) -> _Batch: ...
    def all_pairs(
        self, structures: NDArray[np.float64], n_atoms: int,
        threads: int | None, distances_only: bool,
    ) -> _Batch: ...

class Best:
    def __init__(self, members: list[object]) -> None: ...
    def align(self, reference: NDArray[np.float64], target: NDArray[np.float64]) -> _Alignment: ...
    def one_to_many(
        self, reference: NDArray[np.float64], targets: NDArray[np.float64], n_atoms: int,
        threads: int | None, distances_only: bool,
    ) -> _Batch: ...
    def many_to_many(
        self, references: NDArray[np.float64], targets: NDArray[np.float64], n_atoms: int,
        threads: int | None, distances_only: bool,
    ) -> _Batch: ...
    def all_pairs(
        self, structures: NDArray[np.float64], n_atoms: int,
        threads: int | None, distances_only: bool,
    ) -> _Batch: ...

def align(
    reference: NDArray[np.float64], target: NDArray[np.float64],
    groups: _Groups, invert: bool, max_iter: int,
) -> _Alignment: ...
def kabsch_fit(
    reference: NDArray[np.float64], target: NDArray[np.float64], inverted: bool
) -> _Alignment: ...
def assign(cost: NDArray[np.float64]) -> NDArray[np.int64]: ...
def one_to_many(
    reference: NDArray[np.float64], targets: NDArray[np.float64], n_atoms: int,
    groups: _Groups, invert: bool, max_iter: int,
    threads: int | None, distances_only: bool,
) -> _Batch: ...
def many_to_many(
    references: NDArray[np.float64], targets: NDArray[np.float64], n_atoms: int,
    groups: _Groups, invert: bool, max_iter: int,
    threads: int | None, distances_only: bool,
) -> _Batch: ...
def all_pairs(
    structures: NDArray[np.float64], n_atoms: int,
    groups: _Groups, invert: bool, max_iter: int,
    threads: int | None, distances_only: bool,
) -> _Batch: ...
