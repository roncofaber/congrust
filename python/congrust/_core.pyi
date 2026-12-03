import numpy as np
from numpy.typing import NDArray

__version__: str

_Alignment = tuple[
    float, NDArray[np.float64], NDArray[np.float64], bool, NDArray[np.uint32], int, int,
    float | None, bool,
]
_Batch = tuple[
    NDArray[np.float64],
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    NDArray[np.bool_] | None,
    NDArray[np.uint32] | None,
    NDArray[np.uint8],
    NDArray[np.float64],
    NDArray[np.bool_],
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

class Harmonic:
    scale: float
    lmax: int
    points_per_sigma: int
    invert: bool
    n_peaks: int
    n_refine_peaks: int
    max_iter: int
    strict: bool
    groups: _Groups
    def __init__(
        self, scale: float, lmax: int, groups: _Groups, invert: bool, n_peaks: int,
        n_refine_peaks: int, max_iter: int, strict: bool, points_per_sigma: int | None,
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

class BranchBound:
    invert: bool
    abs_tol: float
    rel_tol: float
    max_cubes: int
    seed: str
    max_iter: int
    strict: bool
    groups: _Groups
    def __init__(
        self, groups: _Groups, invert: bool, abs_tol: float, rel_tol: float, max_cubes: int,
        seed: str, max_iter: int, strict: bool,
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

class Periodic:
    lattice: list[list[float]]
    groups: _Groups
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
    def __init__(
        self, lattice: list[list[float]], groups: _Groups, method: str, scale: float | None,
        symmetries: bool, invert: bool, n_peaks: int, max_iter: int, abs_tol: float,
        rel_tol: float, max_cubes: int, strict: bool,
    ) -> None: ...
    def apply(
        self, rotation: NDArray[np.float64], translation: list[float], inverted: bool,
        permutation: list[int], target: NDArray[np.float64],
    ) -> NDArray[np.float64]: ...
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

_Sub = tuple[
    float, NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], bool,
    NDArray[np.uint32], NDArray[np.uint32], NDArray[np.int32] | None, bool, int, int,
]
_Lattice = list[list[float]] | None

class Motif:
    invert: bool
    k_ref: int
    cutoff_factor: float
    n_frames: int
    n_per_centre: int
    max_iter: int
    strict: bool
    def __init__(
        self, invert: bool, k_ref: int, cutoff_factor: float, n_frames: int,
        n_per_centre: int, max_iter: int, strict: bool,
    ) -> None: ...
    def align(
        self, motif: NDArray[np.float64], motif_labels: list[str],
        structure: NDArray[np.float64], structure_labels: list[str], cell: _Lattice,
    ) -> _Sub: ...
    def find_all(
        self, motif: NDArray[np.float64], motif_labels: list[str],
        structure: NDArray[np.float64], structure_labels: list[str], cell: _Lattice,
        max_rmsd: float | None, top_k: int | None, max_overlap: float,
    ) -> list[_Sub]: ...
    def one_to_many(
        self, motif: NDArray[np.float64], motif_labels: list[str],
        structures: list[NDArray[np.float64]], structures_labels: list[list[str]],
        cells: list[_Lattice], threads: int | None,
    ) -> list[_Sub]: ...

_CommonResult = tuple[
    tuple[float, NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], bool, float],
    tuple[
        NDArray[np.uint32], NDArray[np.uint32], NDArray[np.uint32], NDArray[np.uint32],
        NDArray[np.int32] | None, str | None,
    ],
    tuple[int, int, int | None, bool, bool],
]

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
    def __init__(
        self, tolerance: float, method: str, invert: bool, k_ref: int, n_frames: int,
        max_pairs: int, min_matched: int, max_iter: int, max_nodes: int, max_expansions: int,
        strict: bool, max_work: int | None,
    ) -> None: ...
    def align(
        self, a: NDArray[np.float64], a_labels: list[str],
        b: NDArray[np.float64], b_labels: list[str], cell: _Lattice,
    ) -> _CommonResult | None: ...
    def one_to_many(
        self, a: NDArray[np.float64], a_labels: list[str],
        structures: list[NDArray[np.float64]], structures_labels: list[list[str]],
        cells: list[_Lattice], threads: int | None,
    ) -> list[_CommonResult | None]: ...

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
def check_cell(lattice: list[list[float]]) -> None: ...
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
