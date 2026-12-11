import os
import threading
import time

import numpy as np
import pytest

import congrust
from conftest import present, random_cluster, random_rotation
from congrust import _core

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
    b = aligner.pairwise(references, targets)
    assert b.distance.shape == (3, 5)
    assert present(b.rotation).shape == (3, 5, 3, 3)
    assert present(b.translation).shape == (3, 5, 3)
    assert present(b.inverted).shape == (3, 5) and present(b.inverted).dtype == bool
    assert present(b.permutation).shape == (3, 5, N) and present(b.permutation).dtype == np.uint32
    assert b.apply(targets).shape == (3, 5, N, 3)

    o = aligner.align_many(references[0], targets)
    assert o.distance.shape == (5,)
    assert present(o.rotation).shape == (5, 3, 3)
    assert present(o.translation).shape == (5, 3)
    assert present(o.inverted).shape == (5,)
    assert present(o.permutation).shape == (5, N)
    assert o.apply(targets).shape == (5, N, 3)
    np.testing.assert_array_equal(o.distance, b.distance[0])

    p = aligner.pairwise(targets)
    assert p.distance.shape == (5, 5)
    assert present(p.permutation).shape == (5, 5, N)


def test_apply_matches_distance(structures):
    references, targets = structures
    batch = congrust.IterativeAlign().pairwise(references, targets)
    aligned = batch.apply(targets)
    for i in range(3):
        for j in range(5):
            direct = np.linalg.norm(aligned[i, j] - references[i])
            assert abs(direct - batch.distance[i, j]) < 1e-9


def test_pairwise_apply_matches_distance(structures):
    _, targets = structures
    batch = congrust.IterativeAlign().pairwise(targets)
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
        (0,): aligner.align_many(references[0], none, **kwargs),
        (0, 5): aligner.pairwise(none, targets, **kwargs),
        (3, 0): aligner.pairwise(references, none, **kwargs),
        (0, 0): aligner.pairwise(none, **kwargs),
    }
    for shape, batch in results.items():
        assert batch.distance.shape == shape
        if not distances_only:
            assert present(batch.rotation).shape == (*shape, 3, 3)
            assert present(batch.permutation).shape[:-1] == shape


def test_empty_first_set_keeps_the_layout_of_the_others(structures):
    _, targets = structures
    batch = congrust.IterativeAlign().pairwise(np.empty((0, N, 3)), targets)
    assert present(batch.permutation).shape == (0, 5, N)
    assert batch.apply(targets).shape == (0, 5, N, 3)
    cells = [congrust.Structure(np.zeros((4, 3)), cell=[c] * 3) for c in (8.0, 9.0)]
    with pytest.raises(congrust.Error, match="others"):
        congrust.PeriodicAlign().pairwise([], cells)


def test_distances_only(structures):
    references, targets = structures
    aligner = congrust.IterativeAlign()
    full = aligner.pairwise(references, targets)
    light = aligner.pairwise(references, targets, distances_only=True)
    assert light.rotation is None and light.translation is None
    assert light.inverted is None and light.permutation is None
    np.testing.assert_array_equal(light.distance, full.distance)
    with pytest.raises(congrust.Error):
        light.apply(targets)


def test_results_do_not_depend_on_threads(structures):
    references, targets = structures
    aligner = congrust.IterativeAlign()
    one = aligner.pairwise(references, targets, threads=1)
    many = aligner.pairwise(references, targets, threads=4)
    np.testing.assert_array_equal(one.distance, many.distance)
    np.testing.assert_array_equal(one.permutation, many.permutation)


@pytest.mark.parametrize("threads", [0, -1])
def test_invalid_threads_raise_error(structures, threads):
    references, targets = structures
    with pytest.raises(congrust.Error):
        congrust.IterativeAlign().pairwise(references, targets, threads=threads)


def test_invalid_batches_raise_error(structures):
    references, targets = structures
    aligner = congrust.IterativeAlign()
    with pytest.raises(congrust.Error):
        aligner.pairwise(references, targets[:, :5])
    with pytest.raises(congrust.Error):
        aligner.align_many(references[0], targets[:, :5])
    with pytest.raises(congrust.Error):
        aligner.pairwise(references[0], targets)
    bad = targets.copy()
    bad[1, 2, 0] = np.inf
    with pytest.raises(congrust.Error):
        aligner.pairwise(bad)
    labelled = congrust.Structure(references[0], [0, 0, 0, 1, 1, 1, 1, 1])
    with pytest.raises(congrust.Error):
        aligner.align_many(labelled, targets)


def test_errors_name_the_offending_index(structures):
    references, targets = structures
    aligner = congrust.IterativeAlign()
    odd = list(targets)
    odd[3] = odd[3][:5]
    with pytest.raises(congrust.Error, match=r"structure 3"):
        aligner.align_many(references[0], odd)
    with pytest.raises(congrust.Error, match=r"structure 3"):
        aligner.pairwise(odd)
    with pytest.raises(congrust.Error, match=r"others\[3\]"):
        aligner.pairwise(list(references), odd)
    nan = np.array(targets)
    nan[2, 0, 0] = np.nan
    with pytest.raises(congrust.Error, match=r"targets\[2\]"):
        aligner.align_many(references[0], list(nan))


def test_batch_inputs_agree(structures):
    references, targets = structures
    aligner = congrust.IterativeAlign()
    from_array = aligner.align_many(references[0], targets)
    from_structures = aligner.align_many(
        congrust.Structure(references[0]), [congrust.Structure(t) for t in targets]
    )
    from_lists = aligner.align_many(references[0].tolist(), [t.tolist() for t in targets])
    for other in (from_structures, from_lists):
        np.testing.assert_array_equal(from_array.distance, other.distance)
        np.testing.assert_array_equal(from_array.permutation, other.permutation)
        np.testing.assert_array_equal(from_array.rotation, other.rotation)


def test_ase_input_agrees(structures):
    ase = pytest.importorskip("ase")
    references, targets = structures
    aligner = congrust.IterativeAlign()
    from_array = aligner.align_many(references[0], targets)
    from_atoms = aligner.align_many(
        ase.Atoms(positions=references[0]), [ase.Atoms(positions=t) for t in targets]
    )
    np.testing.assert_array_equal(from_array.distance, from_atoms.distance)
    np.testing.assert_array_equal(from_array.permutation, from_atoms.permutation)
    np.testing.assert_array_equal(from_array.rotation, from_atoms.rotation)


def test_unlabelled_adapts_to_each_call(rng):
    aligner = congrust.IterativeAlign()
    for n in (4, 9):
        a = random_cluster(rng, n)
        assert aligner.align(a, a).distance < 1e-9
        assert aligner.align_many(a, a[None]).distance[0] < 1e-9


def test_core_rejects_fortran_ordered_arrays(rng):
    core = congrust.IterativeAlign()._core
    reference = (rng.normal(size=(6, 3)), None, None, None)
    stack = rng.normal(size=(4, 6, 3))
    assert len(core.align_many(reference, stack, None, True)) > 0
    with pytest.raises(congrust.Error, match="C-contiguous"):
        core.align_many(reference, np.asfortranarray(stack), None, True)
    with pytest.raises(congrust.Error, match="C-contiguous"):
        core.align_many((np.asfortranarray(reference[0]), None, None, None), stack, None, True)
    f, r = np.asfortranarray, random_rotation(rng)
    for call in (
        lambda: _core.assign(f(rng.normal(size=(3, 4)))),
        lambda: _core.real_wigner_d(1, f(np.stack([r, r])), "standard"),
        lambda: _core.complex_wigner_d(1, f(np.stack([r, r]))),
        lambda: _core.rotations_to_euler(f(np.stack([r, r]))),
        lambda: _core.euler_to_rotations(f(rng.normal(size=(4, 3)))),
        lambda: _core.rotate_l(f(rng.normal(size=(2, 3))), [1], r, False, "standard"),
        lambda: _core.rotate_l(rng.normal(size=(2, 3)), [1], f(r), False, "standard"),
    ):
        with pytest.raises(congrust.Error, match="C-contiguous"):
            call()


def test_stacked_pairwise_matches_structures(structures):
    references, targets = structures
    aligner = congrust.IterativeAlign()
    wrap = congrust.Structure
    for others in (None, targets):
        stacked = aligner.pairwise(references, others)
        listed = aligner.pairwise(
            [wrap(r) for r in references], None if others is None else [wrap(t) for t in others]
        )
        np.testing.assert_array_equal(stacked.distance, listed.distance)
        np.testing.assert_array_equal(stacked.permutation, listed.permutation)
        np.testing.assert_array_equal(stacked.rotation, listed.rotation)


@pytest.mark.skipif(bool(os.environ.get("CI")), reason="timing is unreliable on shared CI runners")
def test_many_stacked_targets_do_not_slow_down_quadratically(rng):
    reference = random_cluster(rng, N)
    stacked = np.stack([random_cluster(rng, N) for _ in range(64000)])
    start = time.perf_counter()
    congrust.IterativeAlign().align_many(reference, stacked, distances_only=True)
    assert time.perf_counter() - start < 0.5


@pytest.mark.skipif(bool(os.environ.get("CI")), reason="timing is unreliable on shared CI runners")
def test_many_ragged_views_of_one_buffer_do_not_slow_down_quadratically(rng):
    count = 64000
    buffer = rng.normal(size=(count * 4, 3))
    views = [buffer[4 * i : 4 * i + 3 + i % 2] for i in range(count)]
    motif = rng.normal(size=(2, 3))
    start = time.perf_counter()
    assert len(congrust.MotifSearch().align_many(motif, views)) == count
    assert time.perf_counter() - start < 2.0


@pytest.mark.skipif((os.cpu_count() or 1) < 2, reason="needs two cores")
@pytest.mark.skipif(bool(os.environ.get("CI")), reason="timing is unreliable on shared CI runners")
def test_releases_gil(rng):
    sets = np.stack([random_cluster(rng, 12) for _ in range(200)])
    aligner = congrust.IterativeAlign()

    def work():
        aligner.pairwise(sets, sets, threads=1, distances_only=True)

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
@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_forked_child_can_run_batches_after_parent_used_the_pool(rng):
    sets = np.stack([random_cluster(rng, 8) for _ in range(6)])
    aligner = congrust.IterativeAlign()
    aligner.pairwise(sets, sets, threads=2, distances_only=True)
    pid = os.fork()
    if pid == 0:
        code = 1
        try:
            aligner.pairwise(sets, sets, threads=2, distances_only=True)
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


def test_bad_batch_inputs_name_the_cause(rng):
    points = random_cluster(rng, N)
    periodic = congrust.Structure(points, cell=[20.0, 20.0, 20.0])
    for call, match in (
        (lambda: congrust.align_many(points, 5), "targets"),  # type: ignore[arg-type]
        (lambda: congrust.pairwise(5), "structures"),  # type: ignore[arg-type]
        (lambda: congrust.pairwise([points], 5), "others"),  # type: ignore[arg-type]
        (lambda: congrust.align_many(periodic, [periodic, None]), r"targets\[1\]"),  # type: ignore[list-item]
        (lambda: congrust.pairwise([periodic, np.zeros((2, 2))]), r"structures\[1\]"),
        (lambda: congrust.align_many(points, [np.zeros((N, 2))]), r"targets\[0\]"),
        (lambda: congrust.align_many(periodic, np.zeros((4, 3))), r"\(m, n, 3\)"),
    ):
        with pytest.raises(congrust.Error, match=match):
            call()


def test_weights_reach_batch_calls(rng):
    labels = [0] * 4 + [1] * 4
    heavy = np.array([1.0] * 4 + [9.0] * 4)
    reference = random_cluster(rng, 8)
    targets = [random_cluster(rng, 8) for _ in range(3)]

    def build(points, weights):
        return congrust.Structure(points, labels, weights=weights)

    aligner = congrust.IterativeAlign()
    plain = aligner.align_many(build(reference, None), [build(t, None) for t in targets])
    weighted = aligner.align_many(build(reference, heavy), [build(t, heavy) for t in targets])
    single = [aligner.align(build(reference, heavy), build(t, heavy)).distance for t in targets]
    np.testing.assert_allclose(weighted.distance, single)
    assert not np.allclose(weighted.distance, plain.distance)
    pair = aligner.pairwise([build(reference, heavy)], [build(t, heavy) for t in targets])
    np.testing.assert_allclose(pair.distance[0], single)


def test_weights_do_not_reach_unweighted_pairs(rng):
    labels = [0] * 4 + [1] * 4
    heavy = np.array([1.0] * 4 + [9.0] * 4)
    reference = congrust.Structure(random_cluster(rng, 8), labels)
    plain = congrust.Structure(random_cluster(rng, 8), labels)
    weighted = congrust.Structure(random_cluster(rng, 8), labels, weights=heavy)
    aligner = congrust.IterativeAlign()
    alone = aligner.align(reference, plain).distance
    assert aligner.align(reference, weighted).distance != alone
    assert aligner.align_many(reference, [weighted, plain]).distance[1] == alone
    assert aligner.pairwise([reference, plain, weighted]).distance[0, 1] == alone
