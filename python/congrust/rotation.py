"""Rotation tools for angular-momentum data: Wigner D matrices in real or complex harmonics, rotation of l-resolved arrays and Euler angles.

All rotations are active 3x3 matrices acting on column vectors, the convention of `Alignment.rotation`. Real harmonics are the standard real combinations of the complex Y_lm with the Condon-Shortley phase, so that the functions of odd m have positive Cartesian forms (p: y, z, x for m = -1, 0, 1).
"""

from __future__ import annotations

import operator
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _core
from ._errors import Error
from ._structure import _flag, _real_array

__all__ = ["from_euler_zyz", "rotate_l_resolved", "to_euler_zyz", "wigner_d"]

ORDERS = ("standard", "pyscf", "qe")

MAX_L = 64

_ORTHO_TOL = 1e-6


def _order(order):
    if not isinstance(order, str) or order not in ORDERS:
        raise Error(f"order must be one of 'standard', 'pyscf' or 'qe', got {order!r}")
    return order


def _degree(l, name="l"):
    try:
        if isinstance(l, (bool, np.bool_)):
            raise TypeError
        value = operator.index(l)
    except TypeError:
        raise Error(f"{name} must be a non-negative integer, got {l!r}") from None
    if value < 0:
        raise Error(f"{name} must be a non-negative integer, got {l!r}")
    if value > MAX_L:
        raise Error(f"{name} must be at most {MAX_L}, got {l!r}")
    return value


def _rotations(rotation):
    a = _real_array(rotation, "rotation", copy=False)
    if a.ndim < 2 or a.shape[-2:] != (3, 3):
        raise Error(f"rotation must have shape (..., 3, 3), got {a.shape}")
    if not np.isfinite(a).all():
        raise Error("rotation contains NaN or infinity")
    if a.size:
        deviation = np.abs(a @ np.swapaxes(a, -1, -2) - np.eye(3)).max()
        if deviation > _ORTHO_TOL or (np.linalg.det(a) <= 0).any():
            raise Error("rotation must be a proper rotation matrix (orthogonal, determinant 1)")
    return a


def wigner_d(l: int, rotation: ArrayLike, basis: str = "real", order: str = "standard") -> NDArray[Any]:
    """Wigner D matrix of degree `l` (at most 64) for a rotation or a stack of rotations.

    `rotation` is (3, 3) or a stack (..., 3, 3); the result is (2l+1, 2l+1) or (..., 2l+1, 2l+1).
    With `basis="real"` (float64) a function f with real-harmonic coefficients c has coefficients
    `D @ c` for the rotated function r -> f(R.T @ r), the function moved by R. `order` ("standard",
    "pyscf" or "qe") gives the arrangement and signs of the real functions within the block:
    "standard" is m = -l..l, "pyscf" differs only for l = 1 (x, y, z), and "qe" follows the Quantum
    ESPRESSO order and signs (l <= 3, odd-m functions carry (-1)^m, so p is z, -x, -y). Some codes
    use the QE order but drop the (-1)^m sign on odd-m functions; their matrices equal
    `S @ wigner_d(l, R, order="qe") @ S` with S = diag of (-1)^m per function in QE order.
    With `basis="complex"` (complex128, only the "standard" order, m = -l..l) the same relation
    holds for coefficients of the complex Y_lm.
    """
    l = _degree(l)
    order = _order(order)
    if basis not in ("real", "complex"):
        raise Error(f"basis must be 'real' or 'complex', got {basis!r}")
    if basis == "complex" and order != "standard":
        raise Error("order applies to the real basis only; use basis='real' for it")
    rotations = _rotations(rotation)
    stack = np.ascontiguousarray(rotations.reshape(-1, 3, 3))
    shape = (*rotations.shape[:-2], 2 * l + 1, 2 * l + 1)
    if basis == "real":
        return _core.real_wigner_d(l, stack, order).reshape(shape)
    re, im = _core.complex_wigner_d(l, stack)
    return (re + 1j * im).reshape(shape)


def rotate_l_resolved(
    data: ArrayLike, ls: ArrayLike, rotation: ArrayLike, axis: int = -1, inverted: bool = False,
    order: str = "standard",
) -> NDArray[np.float64]:
    """Rotates l-resolved real-harmonic coefficients, returning a new array.

    Along `axis` the data holds consecutive blocks of 2l+1 coefficients, one per entry of `ls`.
    Each degree is at most 64. Each block is multiplied by D(rotation) (see `wigner_d`), and by
    (-1)^l when `inverted`, which gives the coefficients of r -> f(-R.T @ r). An alignment result maps the target onto the
    reference with its `rotation` and `inverted`, so data attached to the target atoms, taken in
    `result.permutation` order, is brought into the reference frame by
    `rotate_l_resolved(data[result.permutation], ls, result.rotation, inverted=result.inverted)`.
    """
    values = _real_array(data, "data", copy=False, hint="; rotate the real and imaginary parts separately")
    if values.ndim == 0:
        raise Error("data must have at least one dimension")
    try:
        axis = operator.index(axis)
    except TypeError:
        raise Error(f"axis must be an integer, got {axis!r}") from None
    if not -values.ndim <= axis < values.ndim:
        raise Error(f"axis {axis} is out of range for data with {values.ndim} dimensions")
    try:
        layout = np.asarray(ls)
    except (TypeError, ValueError):
        raise Error("ls must be a 1-D sequence of non-negative integers") from None
    if layout.ndim != 1 or (layout.size and layout.dtype.kind not in "iu"):
        raise Error("ls must be a 1-D sequence of non-negative integers")
    if layout.size and layout.min() < 0:
        raise Error("ls must be a 1-D sequence of non-negative integers")
    if layout.size and layout.max() > MAX_L:
        raise Error(f"ls must be at most {MAX_L}, got {int(layout.max())}")
    layout = layout.astype(np.int64).tolist()
    order = _order(order)
    matrix = _rotations(rotation)
    if matrix.ndim != 2:
        raise Error(f"rotation must have shape (3, 3), got {matrix.shape}")
    total = sum(2 * l + 1 for l in layout)
    if values.shape[axis] != total:
        raise Error(
            f"ls covers {total} coefficients but data has {values.shape[axis]} along axis {axis}"
        )
    moved = np.moveaxis(values, axis, -1)
    rows = int(np.prod(moved.shape[:-1], dtype=np.int64))
    flat = np.ascontiguousarray(moved).reshape(rows, total)
    out = _core.rotate_l(flat, layout, np.ascontiguousarray(matrix), _flag(inverted, "inverted"), order)
    return np.ascontiguousarray(np.moveaxis(out.reshape(moved.shape), -1, axis))


def from_euler_zyz(alpha: ArrayLike, beta: ArrayLike, gamma: ArrayLike) -> NDArray[np.float64]:
    """Rotation matrices Rz(alpha) Ry(beta) Rz(gamma) for angles in radians (broadcast together).

    Returns (3, 3) for scalars, otherwise `(..., 3, 3)`.
    """
    arrays = [_real_array(a, name, copy=False) for a, name in ((alpha, "alpha"), (beta, "beta"), (gamma, "gamma"))]
    try:
        angles = np.broadcast_arrays(*arrays)
    except ValueError:
        raise Error("alpha, beta and gamma must have compatible shapes") from None
    shape = angles[0].shape
    stacked = np.ascontiguousarray(np.stack(angles, axis=-1).reshape(-1, 3))
    if not np.isfinite(stacked).all():
        raise Error("angles contain NaN or infinity")
    return _core.euler_to_rotations(stacked).reshape(*shape, 3, 3)


def to_euler_zyz(rotation: ArrayLike) -> NDArray[np.float64]:
    """Angles `(alpha, beta, gamma)` with beta in [0, pi] such that `from_euler_zyz` gives back the rotation.

    Accepts (3, 3) or a stack (..., 3, 3) and returns (3,) or (..., 3). At the poles (beta near 0 or pi) only
    the sum or difference of alpha and gamma is defined, and exactly at the poles (sin beta <= 1e-12) gamma is set to 0 with alpha carrying the angle.
    """
    rotations = _rotations(rotation)
    stack = np.ascontiguousarray(rotations.reshape(-1, 3, 3))
    return _core.rotations_to_euler(stack).reshape(*rotations.shape[:-2], 3)
