import pickle

import numpy as np
import pytest

import congrust

from conftest import random_cluster, random_rotation

N = 12


def test_source_names_in_code_order():
    assert congrust.SOURCES == (
        "principal_axes", "identity", "grid_peak", "grid_peak_refined", "frame", "fallback",
        "direct", "clique", "branch_bound", "translation_peak",
    )


def test_kabsch_reports_direct(rng):
    reference = random_cluster(rng, N)
    result = congrust.kabsch(reference, reference @ random_rotation(rng).T)
    assert result.source == "direct"


def test_spherical_reports_grid_peak(rng):
    reference = random_cluster(rng, N)
    moved = (reference @ random_rotation(rng).T)[rng.permutation(N)]
    result = congrust.SphericalAlign(lmax=8, n_peaks=4).align(reference, moved)
    assert result.source in ("grid_peak", "grid_peak_refined")
    assert result.source_rank >= 0


def test_iterative_reports_principal_axes_or_identity(rng):
    reference = random_cluster(rng, N)
    moved = (reference @ random_rotation(rng).T)[rng.permutation(N)]
    result = congrust.IterativeAlign().align(reference, moved)
    assert result.source in ("principal_axes", "identity")
    assert result.source_rank == -1


@pytest.mark.parametrize("distances_only", [False, True])
def test_batch_source_array(rng, distances_only):
    references = np.stack([random_cluster(rng, N) for _ in range(2)])
    targets = np.stack([random_cluster(rng, N) for _ in range(3)])
    method = congrust.SphericalAlign(lmax=8, n_peaks=4)
    batch = method.many_to_many(references, targets, distances_only=distances_only)
    assert batch.source.shape == batch.distance.shape == (2, 3)
    assert batch.source.dtype == np.uint8
    assert batch.fallbacks == 0
    assert set(np.unique(batch.source)) <= {2, 3}
    pairs = method.all_pairs(targets, distances_only=distances_only)
    assert pairs.source.shape == (3, 3)
    np.testing.assert_array_equal(np.diag(pairs.source), 1)


def test_batch_source_independent_of_threads(rng):
    structures = np.stack([random_cluster(rng, N) for _ in range(5)])
    method = congrust.SphericalAlign(lmax=8, n_peaks=4)
    one = method.all_pairs(structures, threads=1)
    four = method.all_pairs(structures, threads=4)
    np.testing.assert_array_equal(one.source, four.source)


def test_strict_setting_is_kept_and_pickled():
    assert congrust.SphericalAlign().strict is False
    method = congrust.SphericalAlign(lmax=6, strict=True)
    assert method.strict is True
    assert pickle.loads(pickle.dumps(method)).strict is True
