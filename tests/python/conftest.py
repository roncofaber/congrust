import numpy as np
import pytest


def present(value):
    assert value is not None
    return value


def random_rotation(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def random_cluster(rng, n):
    return rng.uniform(-1.0, 1.0, size=(n, 3)) * np.array([3.0, 2.0, 1.0])


@pytest.fixture
def rng():
    return np.random.default_rng(5)


@pytest.fixture
def scrambled_pair(rng):
    n = 30
    reference = random_cluster(rng, n)
    half = n // 2
    q = np.concatenate([rng.permutation(half), half + rng.permutation(n - half)])
    moved = reference @ random_rotation(rng).T + np.array([4.0, -2.0, 7.0])
    return reference, moved[q], q
