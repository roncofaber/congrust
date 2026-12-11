import os
import threading
import time

import numpy as np
import pytest

import congrust
from conftest import random_cluster, random_rotation
from congrust import rotation as rot


def sph_harm_y(*args):
    special = pytest.importorskip("scipy.special")
    if not hasattr(special, "sph_harm_y"):
        pytest.skip("scipy.special.sph_harm_y is not available")
    return special.sph_harm_y(*args)


def directions(rng, n):
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def complex_harmonics(l, r):
    theta = np.arccos(np.clip(r[:, 2], -1.0, 1.0))
    phi = np.arctan2(r[:, 1], r[:, 0])
    return np.stack([sph_harm_y(l, m, theta, phi) for m in range(-l, l + 1)], axis=-1)


def real_harmonics(l, r):
    y = complex_harmonics(l, r)
    cols = []
    for m in range(-l, l + 1):
        k = abs(m)
        yk = y[:, l + k]
        if m == 0:
            cols.append(yk.real)
        elif m > 0:
            cols.append(np.sqrt(2) * (-1) ** k * yk.real)
        else:
            cols.append(np.sqrt(2) * (-1) ** k * yk.imag)
    return np.stack(cols, axis=-1)


def cartesian_basis(order, l, r):
    x, y, z = r.T
    c1 = np.sqrt(3 / (4 * np.pi))
    c2 = np.sqrt(15 / (4 * np.pi))
    if l == 1:
        return c1 * np.stack({"pyscf": [x, y, z], "qe": [z, -x, -y]}[order], axis=-1)
    z2 = 0.25 * np.sqrt(5 / np.pi) * (3 * z * z - 1)
    return np.stack([z2, -c2 * x * z, -c2 * y * z, 0.5 * c2 * (x * x - y * y), c2 * x * y], axis=-1)


def test_wigner_d_defining_property_real(rng):
    for l in range(0, 6):
        for _ in range(5):
            R = random_rotation(rng)
            c = rng.normal(size=2 * l + 1)
            r = directions(rng, 20)
            lhs = real_harmonics(l, r @ R) @ c
            rhs = real_harmonics(l, r) @ (rot.wigner_d(l, R) @ c)
            np.testing.assert_allclose(lhs, rhs, atol=1e-11)


def test_wigner_d_defining_property_complex(rng):
    for l in range(0, 5):
        R = random_rotation(rng)
        c = rng.normal(size=2 * l + 1) + 1j * rng.normal(size=2 * l + 1)
        r = directions(rng, 20)
        lhs = complex_harmonics(l, r @ R) @ c
        rhs = complex_harmonics(l, r) @ (rot.wigner_d(l, R, basis="complex") @ c)
        np.testing.assert_allclose(lhs, rhs, atol=1e-11)


@pytest.mark.parametrize("order,ls", [("pyscf", [1]), ("qe", [1, 2])])
def test_wigner_d_orders_match_cartesian_functions(rng, order, ls):
    for l in ls:
        R = random_rotation(rng)
        c = rng.normal(size=2 * l + 1)
        r = directions(rng, 20)
        lhs = cartesian_basis(order, l, r @ R) @ c
        rhs = cartesian_basis(order, l, r) @ (rot.wigner_d(l, R, order=order) @ c)
        np.testing.assert_allclose(lhs, rhs, atol=1e-11)


def test_wigner_d_complex_is_unitary_and_composes(rng):
    for l in range(0, 6):
        R1, R2 = random_rotation(rng), random_rotation(rng)
        d1, d2 = (rot.wigner_d(l, R, basis="complex") for R in (R1, R2))
        d12 = rot.wigner_d(l, R1 @ R2, basis="complex")
        np.testing.assert_allclose(d1 @ d1.conj().T, np.eye(2 * l + 1), atol=1e-12)
        np.testing.assert_allclose(d12, d1 @ d2, atol=1e-12)


def test_wigner_d_stack_equals_loop(rng):
    stack = np.stack([random_rotation(rng) for _ in range(7)])
    for order in ("standard", "qe"):
        both = rot.wigner_d(3, stack, order=order)
        assert both.shape == (7, 7, 7)
        for k in range(7):
            np.testing.assert_array_equal(both[k], rot.wigner_d(3, stack[k], order=order))


def test_rotate_l_resolved_matches_block_diagonal(rng):
    ls = [0, 2, 1, 3]
    R = random_rotation(rng)
    data = rng.normal(size=(4, 5, sum(2 * l + 1 for l in ls)))
    for inverted in (False, True):
        out = rot.rotate_l_resolved(data, ls, R, inverted=inverted)
        start = 0
        for l in ls:
            w = 2 * l + 1
            sign = -1.0 if inverted and l % 2 else 1.0
            expect = sign * data[..., start:start + w] @ rot.wigner_d(l, R).T
            np.testing.assert_allclose(out[..., start:start + w], expect, atol=1e-12)
            start += w
    moved = rot.rotate_l_resolved(np.moveaxis(data, -1, 0), ls, R, axis=0)
    np.testing.assert_allclose(np.asarray(np.moveaxis(moved, 0, -1)), np.asarray(rot.rotate_l_resolved(data, ls, R)))


@pytest.mark.parametrize("mirror", [False, True])
def test_alignment_result_brings_target_data_into_reference_frame(rng, mirror):
    ls = [0, 1, 2, 3]
    width = sum(2 * l + 1 for l in ls)
    n = 24
    reference = random_cluster(rng, n)
    ref_data = rng.normal(size=(n, width))
    g = random_rotation(rng)
    q = rng.permutation(n)
    sign = -1.0 if mirror else 1.0
    target = (sign * reference @ g.T + np.array([1.0, -2.0, 0.5]))[q]
    target_data = rot.rotate_l_resolved(ref_data, ls, g, inverted=mirror)[q]

    result = congrust.IterativeAlign(invert=True).align(reference, target)
    assert result.distance < 1e-6
    assert result.inverted == mirror
    brought = rot.rotate_l_resolved(
        target_data[result.permutation], ls, result.rotation, inverted=result.inverted
    )
    np.testing.assert_allclose(brought, ref_data, atol=1e-6)


def test_euler_round_trip_and_stack(rng):
    stack = np.stack([random_rotation(rng) for _ in range(6)])
    angles = rot.to_euler_zyz(stack)
    assert angles.shape == (6, 3)
    np.testing.assert_allclose(rot.from_euler_zyz(angles[:, 0], angles[:, 1], angles[:, 2]), stack, atol=1e-12)
    np.testing.assert_allclose(rot.from_euler_zyz(*rot.to_euler_zyz(stack[0])), stack[0], atol=1e-12)
    assert rot.from_euler_zyz(0.1, 0.2, 0.3).shape == (3, 3)
    assert rot.from_euler_zyz([0.1, 0.2], 0.3, 0.4).shape == (2, 3, 3)


def test_validation_errors(rng):
    R = random_rotation(rng)
    with pytest.raises(ValueError, match="'standard', 'pyscf' or 'qe'"):
        rot.wigner_d(1, R, order="vasp")
    with pytest.raises(ValueError, match="'standard', 'pyscf' or 'qe'"):
        rot.rotate_l_resolved(np.zeros(3), [1], R, order="QE")
    with pytest.raises(ValueError, match="basis"):
        rot.wigner_d(1, R, basis="spinor")
    with pytest.raises(ValueError, match="real basis only"):
        rot.wigner_d(1, R, basis="complex", order="qe")
    with pytest.raises(ValueError, match="l <= 3"):
        rot.wigner_d(4, R, order="qe")
    with pytest.raises(ValueError, match="l <= 3"):
        rot.rotate_l_resolved(np.zeros(9), [4], R, order="qe")
    with pytest.raises(ValueError, match="l <= 3"):
        rot.wigner_d(4, np.zeros((0, 3, 3)), order="qe")
    with pytest.raises(ValueError, match="ls must be"):
        rot.rotate_l_resolved(np.zeros(3), [[1], [1, 2]], R)
    with pytest.raises(ValueError, match="non-negative"):
        rot.wigner_d(-1, R)
    with pytest.raises(ValueError, match="shape"):
        rot.wigner_d(1, np.eye(4))
    with pytest.raises(ValueError, match="proper rotation"):
        rot.wigner_d(1, 2 * np.eye(3))
    with pytest.raises(ValueError, match="proper rotation"):
        rot.wigner_d(1, -np.eye(3))
    with pytest.raises(ValueError, match="NaN"):
        rot.wigner_d(1, np.full((3, 3), np.nan))
    with pytest.raises(ValueError, match="covers 4"):
        rot.rotate_l_resolved(np.zeros(5), [0, 1], R)
    with pytest.raises(ValueError, match="shape"):
        rot.rotate_l_resolved(np.zeros(3), [1], np.stack([R, R]))
    with pytest.raises(ValueError, match="axis"):
        rot.rotate_l_resolved(np.zeros(3), [1], R, axis=2)
    with pytest.raises(ValueError, match="ls"):
        rot.rotate_l_resolved(np.zeros(3), [1.5], R)
    with pytest.raises(ValueError, match="at most 64"):
        rot.wigner_d(65, R)
    with pytest.raises(ValueError, match="at most 64"):
        rot.rotate_l_resolved(np.zeros(131), [65], R)
    with pytest.raises(ValueError, match="separately"):
        rot.rotate_l_resolved(np.zeros(3, dtype=complex), [1], R)
    with pytest.raises(ValueError, match="NaN"):
        rot.from_euler_zyz(np.nan, 0.0, 0.0)


def test_rotation_errors_are_congrust_errors(rng):
    R = random_rotation(rng)
    with pytest.raises(congrust.Error):
        rot.wigner_d(True, R)
    with pytest.raises(congrust.Error):
        rot.wigner_d(1, R.astype(complex))
    with pytest.raises(congrust.Error):
        rot.to_euler_zyz(R.astype(complex))
    with pytest.raises(congrust.Error):
        rot.from_euler_zyz(1j, 0.0, 0.0)
    with pytest.raises(congrust.Error):
        rot.wigner_d(-1, R)


def test_stacks_keep_any_leading_shape(rng):
    stack = np.stack([random_rotation(rng) for _ in range(6)]).reshape(2, 3, 3, 3)
    for basis in ("real", "complex"):
        blocks = rot.wigner_d(2, stack, basis=basis)
        assert blocks.shape == (2, 3, 5, 5)
        np.testing.assert_allclose(blocks[1, 2], rot.wigner_d(2, stack[1, 2], basis=basis))
    angles = rot.to_euler_zyz(stack)
    assert angles.shape == (2, 3, 3)
    np.testing.assert_allclose(
        rot.from_euler_zyz(angles[..., 0], angles[..., 1], angles[..., 2]), stack, atol=1e-12
    )
    assert rot.wigner_d(1, np.zeros((0, 3, 3))).shape == (0, 3, 3)
    with pytest.raises(congrust.Error, match="shape"):
        rot.wigner_d(1, np.eye(3)[0])


@pytest.mark.skipif((os.cpu_count() or 1) < 2, reason="needs two cores")
@pytest.mark.skipif(bool(os.environ.get("CI")), reason="timing is unreliable on shared CI runners")
def test_euler_conversions_release_the_gil(rng):
    from congrust import _core

    angles = rng.uniform(-3.0, 3.0, size=(1_000_000, 3))
    rotations = _core.euler_to_rotations(angles).reshape(-1, 3, 3)

    def longest_stall(call):
        ticks = []
        stop = threading.Event()

        def tick():
            while not stop.is_set():
                time.sleep(0.001)
                ticks.append(time.perf_counter())

        ticker = threading.Thread(target=tick)
        ticker.start()
        while not ticks:
            time.sleep(0.001)
        start = time.perf_counter()
        call()
        end = time.perf_counter()
        stop.set()
        ticker.join()
        inside = [start] + [t for t in ticks if start < t < end] + [end]
        return end - start, max(np.diff(inside))

    for call in (
        lambda: _core.euler_to_rotations(angles),
        lambda: _core.rotations_to_euler(rotations),
    ):
        duration, stall = longest_stall(call)
        assert stall < duration / 3
