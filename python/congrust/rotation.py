"""Rotation tools for angular-momentum data: Wigner D matrices in real or complex harmonics, rotation of l-resolved arrays and Euler angles.

All rotations are active 3x3 matrices acting on column vectors, the convention of `Alignment.rotation`. Real harmonics are the standard real combinations of the complex Y_lm with the Condon-Shortley phase, so that the functions of odd m have positive Cartesian forms (p: y, z, x for m = -1, 0, 1).
"""

from __future__ import annotations

import operator

import numpy as np

from . import _core

__all__ = ["from_euler_zyz", "rotate_l_resolved", "to_euler_zyz", "wigner_d"]

ORDERS = ("standard", "pyscf", "qe")

MAX_L = 64

_ORTHO_TOL = 1e-6


def _order(order):
    if not isinstance(order, str) or order not in ORDERS:
        raise ValueError(f"order must be one of 'standard', 'pyscf' or 'qe', got {order!r}")
    return order


def _degree(l, name="l"):
    try:
        value = operator.index(l)
    except TypeError:
        raise ValueError(f"{name} must be a non-negative integer, got {l!r}") from None
    if value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {l!r}")
    if value > MAX_L:
        raise ValueError(f"{name} must be at most {MAX_L}, got {l!r}")
    return value


def _rotations(rotation):
    try:
        a = np.asarray(rotation, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError("rotation must be a numeric array") from None
    if a.ndim not in (2, 3) or a.shape[-2:] != (3, 3):
        raise ValueError(f"rotation must have shape (3, 3) or (n, 3, 3), got {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError("rotation contains NaN or infinity")
    if a.size:
        deviation = np.abs(a @ np.swapaxes(a, -1, -2) - np.eye(3)).max()
        if deviation > _ORTHO_TOL or (np.linalg.det(a) <= 0).any():
            raise ValueError("rotation must be a proper rotation matrix (orthogonal, determinant 1)")
    return a


def wigner_d(l, rotation, basis="real", order="standard"):
    """Wigner D matrix of degree `l` (at most 64) for a rotation or a stack of rotations.

    `rotation` is (3, 3) or (n, 3, 3); the result is (2l+1, 2l+1) or (n, 2l+1, 2l+1).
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
        raise ValueError(f"basis must be 'real' or 'complex', got {basis!r}")
    if basis == "complex" and order != "standard":
        raise ValueError("order applies to the real basis only; use basis='real' for it")
    rotations = _rotations(rotation)
    single = rotations.ndim == 2
    stack = np.ascontiguousarray(rotations.reshape(-1, 3, 3))
    w = 2 * l + 1
    if basis == "real":
        out = _core.real_wigner_d(l, stack, order).reshape(-1, w, w)
    else:
        re, im = _core.complex_wigner_d(l, stack)
        out = (re + 1j * im).reshape(-1, w, w)
    return out[0] if single else out


def rotate_l_resolved(data, ls, rotation, axis=-1, inverted=False, order="standard"):
    """Rotates l-resolved real-harmonic coefficients, returning a new array.

    Along `axis` the data holds consecutive blocks of 2l+1 coefficients, one per entry of `ls`.
    Each degree is at most 64. Each block is multiplied by D(rotation) (see `wigner_d`), and by
    (-1)^l when `inverted`, which gives the coefficients of r -> f(-R.T @ r). An alignment result maps the target onto the
    reference with its `rotation` and `inverted`, so data attached to the target atoms, taken in
    `result.permutation` order, is brought into the reference frame by
    `rotate_l_resolved(data[result.permutation], ls, result.rotation, inverted=result.inverted)`.
    """
    if np.iscomplexobj(data):
        raise ValueError("data must be real; rotate the real and imaginary parts separately")
    try:
        data = np.asarray(data, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError("data must be a numeric array") from None
    if data.ndim == 0:
        raise ValueError("data must have at least one dimension")
    try:
        axis = operator.index(axis)
    except TypeError:
        raise ValueError(f"axis must be an integer, got {axis!r}") from None
    if not -data.ndim <= axis < data.ndim:
        raise ValueError(f"axis {axis} is out of range for data with {data.ndim} dimensions")
    layout = np.asarray(ls)
    if layout.ndim != 1 or (layout.size and layout.dtype.kind not in "iu"):
        raise ValueError("ls must be a 1-D sequence of non-negative integers")
    if layout.size and layout.min() < 0:
        raise ValueError("ls must be a 1-D sequence of non-negative integers")
    if layout.size and layout.max() > MAX_L:
        raise ValueError(f"ls must be at most {MAX_L}, got {int(layout.max())}")
    layout = layout.astype(np.int64).tolist()
    order = _order(order)
    rotation = _rotations(rotation)
    if rotation.ndim != 2:
        raise ValueError(f"rotation must have shape (3, 3), got {rotation.shape}")
    total = sum(2 * l + 1 for l in layout)
    if data.shape[axis] != total:
        raise ValueError(
            f"ls covers {total} coefficients but data has {data.shape[axis]} along axis {axis}"
        )
    moved = np.moveaxis(data, axis, -1)
    rows = int(np.prod(moved.shape[:-1], dtype=np.int64))
    flat = np.ascontiguousarray(moved).reshape(rows, total)
    out = _core.rotate_l(flat, layout, np.ascontiguousarray(rotation), bool(inverted), order)
    return np.ascontiguousarray(np.moveaxis(out.reshape(moved.shape), -1, axis))


def from_euler_zyz(alpha, beta, gamma):
    """Rotation matrices Rz(alpha) Ry(beta) Rz(gamma) for angles in radians (broadcast together).

    Returns (3, 3) for scalars, otherwise `(..., 3, 3)`.
    """
    try:
        angles = np.broadcast_arrays(*(np.asarray(a, dtype=np.float64) for a in (alpha, beta, gamma)))
    except (TypeError, ValueError):
        raise ValueError("alpha, beta and gamma must be numeric arrays of compatible shapes") from None
    shape = angles[0].shape
    stacked = np.ascontiguousarray(np.stack(angles, axis=-1).reshape(-1, 3))
    if not np.isfinite(stacked).all():
        raise ValueError("angles contain NaN or infinity")
    return _core.euler_to_rotations(stacked).reshape(*shape, 3, 3)


def to_euler_zyz(rotation):
    """Angles `(alpha, beta, gamma)` with beta in [0, pi] such that `from_euler_zyz` gives back the rotation.

    Accepts (3, 3) or (n, 3, 3) and returns (3,) or (n, 3). At the poles (beta near 0 or pi) only
    the sum or difference of alpha and gamma is defined, and exactly at the poles (sin beta <= 1e-12) gamma is set to 0 with alpha carrying the angle.
    """
    rotations = _rotations(rotation)
    single = rotations.ndim == 2
    stack = np.ascontiguousarray(rotations.reshape(-1, 3, 3))
    out = _core.rotations_to_euler(stack).reshape(-1, 3)
    return out[0] if single else out
