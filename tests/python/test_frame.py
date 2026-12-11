import copy
import os
import pickle

import numpy as np
import pytest

import congrust
from conftest import random_cluster, random_rotation

N = 14
Member = congrust.IterativeAlign | congrust.SphericalAlign | congrust.FrameAlign


def moved_copy(rng, reference, mirror=False):
    sign = -1.0 if mirror else 1.0
    return (sign * reference @ random_rotation(rng).T)[rng.permutation(len(reference))]


def seeded_pairs(rng, count=20):
    references = np.stack([random_cluster(rng, N) for _ in range(count)])
    targets = np.stack([random_cluster(rng, N) for _ in range(count)])
    return references, targets


def test_frame_aligns_mirrored_copy(rng):
    reference = random_cluster(rng, N)
    result = congrust.FrameAlign(invert=True).align(reference, moved_copy(rng, reference, mirror=True))
    assert result.distance < 1e-8
    assert result.inverted
    assert result.source == "frame"


def test_frame_defaults_and_read_only_settings():
    method = congrust.FrameAlign()
    assert (method.k_ref, method.cutoff_factor, method.n_frames) == (4, 1.2, 8)
    assert (method.invert, method.max_iter, method.strict) == (False, 50, False)
    with pytest.raises(AttributeError):
        method.n_frames = 3  # type: ignore[misc]


def test_degenerate_reference_falls_back_or_raises(rng):
    line = np.outer(np.arange(6.0), [1.0, 2.0, 3.0])
    moved = moved_copy(rng, line)
    result = congrust.FrameAlign().align(line, moved)
    assert result.source == "fallback"
    assert result.distance < 1e-8
    batch = congrust.FrameAlign().align_many(line, moved[None])
    assert batch.fallbacks == 1
    with pytest.raises(congrust.Error):
        congrust.FrameAlign(strict=True).align(line, moved)


def collinear_nearest():
    axis = [[0.0, 0.0, 0.4], [0.0, 0.0, -0.4], [0.0, 0.0, 0.9], [0.0, 0.0, -0.9]]
    v = np.array([[2.5, 0.3, 0.1], [-0.7, 2.4, 0.5], [0.5, -0.6, 2.6]])
    return np.vstack([axis, v, -v])


@pytest.mark.parametrize("method", [congrust.FrameAlign, congrust.MotifSearch])
def test_collinear_nearest_atoms_give_frames_without_noise(rng, method):
    points = np.vstack([np.zeros(3), collinear_nearest()])
    moved = moved_copy(rng, points)
    for strict in (False, True):
        result = method(invert=True, strict=strict).align(points, moved)
        assert result.source == "frame"
        assert result.distance < 1e-8


@pytest.mark.parametrize("seed", [72, 82, 211])
def test_collinear_nearest_atoms_reach_the_optimum(seed):
    points = collinear_nearest()
    rng = np.random.default_rng(seed)
    a = points + rng.normal(scale=0.05, size=points.shape)
    b = ((points + rng.normal(scale=0.05, size=points.shape)) @ random_rotation(rng).T)[rng.permutation(len(points))]
    frame = congrust.FrameAlign(invert=True).align(a, b)
    optimum = congrust.BranchBoundAlign(invert=True).align(a, b)
    assert frame.rmsd <= optimum.rmsd + 1e-6


def test_best_of_never_worse_than_members_and_mixes_sources(rng):
    references, targets = seeded_pairs(rng)
    members: list[Member] = [congrust.SphericalAlign(lmax=6, n_peaks=3), congrust.FrameAlign()]
    best = congrust.BestOf(members)
    combined = best.pairwise(references, targets, distances_only=True)
    singles = [m.pairwise(references, targets, distances_only=True) for m in members]
    for single in singles:
        assert (combined.distance <= single.distance).all()
    assert np.array_equal(combined.distance, np.minimum(*(s.distance for s in singles)))
    assert len(np.unique(combined.source)) > 1


def test_best_of_align_matches_batch(rng):
    reference = random_cluster(rng, N)
    target = moved_copy(rng, reference)
    best = congrust.BestOf([congrust.IterativeAlign(), congrust.FrameAlign()])
    single = best.align(reference, target)
    batch = best.align_many(reference, target[None])
    assert single.distance == batch.distance[0]
    assert single.distance < 1e-8


@pytest.mark.parametrize("make", [
    lambda: congrust.FrameAlign(k_ref=3, n_frames=5, invert=False, max_iter=20),
    lambda: congrust.BestOf([congrust.SphericalAlign(lmax=6), congrust.FrameAlign(strict=True)]),
])
def test_pickle_and_copy_round_trip(rng, make):
    method = make()
    reference = random_cluster(rng, N)
    target = moved_copy(rng, reference)
    expected = method.align(reference, target)
    for clone in (pickle.loads(pickle.dumps(method)), copy.deepcopy(method)):
        assert type(clone) is type(method)
        assert clone.align(reference, target).distance == expected.distance


def test_best_of_settings_and_pickle_keep_members():
    members: list[Member] = [congrust.IterativeAlign(max_iter=7), congrust.FrameAlign(n_frames=3)]
    clone = pickle.loads(pickle.dumps(congrust.BestOf(members)))
    assert [type(m) for m in clone.methods] == [congrust.IterativeAlign, congrust.FrameAlign]
    assert clone.methods[0].max_iter == 7
    assert clone.methods[1].n_frames == 3


@pytest.mark.parametrize("make", [
    lambda: congrust.FrameAlign(),
    lambda: congrust.BestOf([congrust.SphericalAlign(lmax=6), congrust.FrameAlign()]),
])
def test_threads_give_identical_results(rng, make):
    method = make()
    references, targets = seeded_pairs(rng, 6)
    one = method.pairwise(references, targets, threads=1)
    four = method.pairwise(references, targets, threads=4)
    for name in ("distance", "rotation", "translation", "inverted", "permutation", "source"):
        assert np.array_equal(getattr(one, name), getattr(four, name))


def test_labels(rng):
    labels = [0] * 7 + [1] * 7
    reference = random_cluster(rng, N)
    q = np.concatenate([rng.permutation(7), 7 + rng.permutation(7)])
    target = (reference @ random_rotation(rng).T)[q]
    reference, target = congrust.Structure(reference, labels), congrust.Structure(target, labels)
    assert congrust.FrameAlign().align(reference, target).distance < 1e-8
    assert congrust.BestOf([congrust.FrameAlign()]).align(reference, target).distance < 1e-8


@pytest.mark.parametrize("kwargs", [
    {"k_ref": 1}, {"k_ref": 2.5}, {"cutoff_factor": 0.5}, {"cutoff_factor": float("nan")},
    {"cutoff_factor": "x"}, {"n_frames": 0}, {"max_iter": 0}, {"k_ref": 2**70},
])
def test_frame_rejects_bad_settings(kwargs):
    with pytest.raises(congrust.Error):
        congrust.FrameAlign(**kwargs)


@pytest.mark.parametrize("methods", [
    [], "frame", [object()], [congrust.FrameAlign(), 3],
])
def test_best_of_rejects_bad_members(methods):
    with pytest.raises(congrust.Error):
        congrust.BestOf(methods)


def test_best_of_members_respect_the_labels(rng):
    labels = [0] * 7 + [1] * 7
    members: list[Member] = [congrust.SphericalAlign(lmax=6, n_peaks=3), congrust.FrameAlign()]
    best = congrust.BestOf(members)
    crossed = 0
    for _ in range(10):
        reference = congrust.Structure(random_cluster(rng, N), labels)
        target = congrust.Structure(random_cluster(rng, N), labels)
        result = best.align(reference, target)
        crossed += any((i < 7) != (p < 7) for i, p in enumerate(result.permutation))
        assert best.align_many(reference, [target]).distance[0] == result.distance
    assert crossed == 0


def test_pairwise_is_symmetric_and_takes_the_better_direction(rng):
    structures = np.stack([random_cluster(rng, N) for _ in range(8)])
    for method in (
        congrust.FrameAlign(),
        congrust.BestOf([congrust.SphericalAlign(lmax=6, n_peaks=3), congrust.FrameAlign()]),
    ):
        pairs = method.pairwise(structures)
        grid = method.pairwise(structures, structures)
        np.testing.assert_array_equal(pairs.distance, pairs.distance.T)
        assert (pairs.distance <= np.minimum(grid.distance, grid.distance.T) + 1e-12).all()
        applied = pairs.apply(structures)
        for i, j in [(0, 3), (5, 2)]:
            rmsd = np.linalg.norm(applied[i, j] - structures[i])
            assert abs(rmsd - pairs.distance[i, j]) < 1e-9


def test_shell_structure_is_fast_and_recovered(rng):
    import time

    shell = rng.normal(size=(100, 3))
    shell *= 5.0 / np.linalg.norm(shell, axis=1)[:, None]
    target = (shell @ random_rotation(rng).T)[rng.permutation(100)]
    start = time.perf_counter()
    result = congrust.FrameAlign().align(shell, target)
    elapsed = time.perf_counter() - start
    if not os.environ.get("CI"):
        assert elapsed < 5.0
    assert result.distance < 1e-8


def test_strict_frame_does_not_reject_ordinary_clusters(rng):
    method = congrust.FrameAlign(strict=True)
    for _ in range(40):
        result = method.align(random_cluster(rng, N), random_cluster(rng, N))
        assert result.source == "frame"
