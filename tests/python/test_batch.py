import os
import threading
import time

import numpy as np
import pytest

import congrust

from conftest import random_cluster

N = 8


@pytest.fixture
def structures(rng):
    return (
        np.stack([random_cluster(rng, N) for _ in range(3)]),
        np.stack([random_cluster(rng, N) for _ in range(5)]),
    )


def test_shapes(structures):
    references, targets = structures
    aligner = congrust.IterativeAlign()
    b = aligner.many_to_many(references, targets)
    assert b.distance.shape == (3, 5)
    assert b.rotation.shape == (3, 5, 3, 3)
    assert b.translation.shape == (3, 5, 3)
    assert b.inverted.shape == (3, 5) and b.inverted.dtype == bool
    assert b.permutation.shape == (3, 5, N) and b.permutation.dtype == np.int32
    assert b.apply(targets).shape == (3, 5, N, 3)

    o = aligner.one_to_many(references[0], targets)
    assert o.distance.shape == (5,)
    assert o.rotation.shape == (5, 3, 3)
    assert o.translation.shape == (5, 3)
    assert o.inverted.shape == (5,)
    assert o.permutation.shape == (5, N)
    assert o.apply(targets).shape == (5, N, 3)
    np.testing.assert_array_equal(o.distance, b.distance[0])

    p = aligner.all_pairs(targets)
    assert p.distance.shape == (5, 5)
    assert p.permutation.shape == (5, 5, N)


def test_apply_matches_distance(structures):
    references, targets = structures
    batch = congrust.IterativeAlign().many_to_many(references, targets)
    aligned = batch.apply(targets)
    for i in range(3):
        for j in range(5):
            direct = np.linalg.norm(aligned[i, j] - references[i])
            assert abs(direct - batch.distance[i, j]) < 1e-9


def test_all_pairs_apply_matches_distance(structures):
    _, targets = structures
    batch = congrust.IterativeAlign().all_pairs(targets)
    aligned = batch.apply(targets)
    for i in range(5):
        for j in range(5):
            assert abs(np.linalg.norm(aligned[i, j] - targets[i]) - batch.distance[i, j]) < 1e-9


@pytest.mark.parametrize("distances_only", [False, True])
def test_zero_structures_give_empty_results(structures, distances_only):
    references, targets = structures
    aligner = congrust.IterativeAlign()
    none = np.empty((0, N, 3))
    kwargs = {"distances_only": distances_only}
    results = {
        (0,): aligner.one_to_many(references[0], none, **kwargs),
        (0, 5): aligner.many_to_many(none, targets, **kwargs),
        (3, 0): aligner.many_to_many(references, none, **kwargs),
        (0, 0): aligner.all_pairs(none, **kwargs),
    }
    for shape, batch in results.items():
        assert batch.distance.shape == shape
        if not distances_only:
            assert batch.rotation.shape == (*shape, 3, 3)
            assert batch.permutation.shape == (*shape, N)


def test_distances_only(structures):
    references, targets = structures
    aligner = congrust.IterativeAlign()
    full = aligner.many_to_many(references, targets)
    light = aligner.many_to_many(references, targets, distances_only=True)
    assert light.rotation is None and light.translation is None
    assert light.inverted is None and light.permutation is None
    np.testing.assert_array_equal(light.distance, full.distance)
    with pytest.raises(ValueError):
        light.apply(targets)


def test_results_do_not_depend_on_threads(structures):
    references, targets = structures
    aligner = congrust.IterativeAlign()
    one = aligner.many_to_many(references, targets, threads=1)
    many = aligner.many_to_many(references, targets, threads=4)
    np.testing.assert_array_equal(one.distance, many.distance)
    np.testing.assert_array_equal(one.permutation, many.permutation)


@pytest.mark.parametrize("threads", [0, -1])
def test_invalid_threads_raise_value_error(structures, threads):
    references, targets = structures
    with pytest.raises(ValueError):
        congrust.IterativeAlign().many_to_many(references, targets, threads=threads)


def test_invalid_batches_raise_value_error(structures):
    references, targets = structures
    aligner = congrust.IterativeAlign()
    with pytest.raises(ValueError):
        aligner.many_to_many(references, targets[:, :5])
    with pytest.raises(ValueError):
        aligner.one_to_many(references[0], targets[:, :5])
    with pytest.raises(ValueError):
        aligner.many_to_many(references[0], targets)
    bad = targets.copy()
    bad[1, 2, 0] = np.inf
    with pytest.raises(ValueError):
        aligner.all_pairs(bad)
    with pytest.raises(ValueError):
        congrust.IterativeAlign(groups=[[0, 1]]).one_to_many(references[0], targets)


def test_groups_none_adapts_to_each_call(rng):
    aligner = congrust.IterativeAlign()
    for n in (4, 9):
        a = random_cluster(rng, n)
        assert aligner.align(a, a).distance < 1e-9
        assert aligner.one_to_many(a, a[None]).distance[0] < 1e-9


@pytest.mark.skipif((os.cpu_count() or 1) < 2, reason="needs two cores")
@pytest.mark.skipif(bool(os.environ.get("CI")), reason="timing is unreliable on shared CI runners")
def test_releases_gil(rng):
    sets = np.stack([random_cluster(rng, 12) for _ in range(200)])
    aligner = congrust.IterativeAlign()

    def work():
        aligner.many_to_many(sets, sets, threads=1, distances_only=True)

    work()
    start = time.perf_counter()
    work()
    single = time.perf_counter() - start

    pair = [threading.Thread(target=work) for _ in range(2)]
    start = time.perf_counter()
    for t in pair:
        t.start()
    for t in pair:
        t.join()
    assert time.perf_counter() - start < 1.6 * single


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_forked_child_can_run_batches_after_parent_used_the_pool(rng):
    sets = np.stack([random_cluster(rng, 8) for _ in range(6)])
    aligner = congrust.IterativeAlign()
    aligner.many_to_many(sets, sets, threads=2, distances_only=True)
    pid = os.fork()
    if pid == 0:
        code = 1
        try:
            aligner.many_to_many(sets, sets, threads=2, distances_only=True)
            code = 0
        finally:
            os._exit(code)
    deadline = time.time() + 60
    while time.time() < deadline:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            assert os.waitstatus_to_exitcode(status) == 0
            return
        time.sleep(0.05)
    os.kill(pid, 9)
    os.waitpid(pid, 0)
    pytest.fail("forked child hung")
