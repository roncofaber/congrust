# congrust

congrust is a Rust library, with Python bindings, for aligning atomic structures: it finds the rotation, optional inversion and atom permutation that bring one structure onto another and reports the resulting distance.

## Install

No release has been published yet, so install from a checkout; this needs a Rust toolchain of 1.88 or newer and Python 3.10 or later.

```
pip install .
```

Add the `ase` extra (`pip install ".[ase]"`) for ASE integration. For development, `maturin develop --release` builds the extension in place.

## Usage

```python
import numpy as np
import congrust

rng = np.random.default_rng(0)
reference = rng.uniform(-1, 1, size=(20, 3))
target = reference[rng.permutation(20)] @ np.linalg.qr(rng.normal(size=(3, 3)))[0]

result = congrust.IterativeAlign().align(reference, target)
print(result.distance)        # ~0 for a rotated, shuffled copy
aligned = result.apply(target)  # target moved onto reference
```

Matching can be restricted to groups of atoms, for example by element: `congrust.IterativeAlign(groups=congrust.groups_from_labels(symbols))`. The groups are index groups that apply to both structures, so atom `i` of the reference and of the target must be in the same group.

`congrust.SphericalAlign(scale=0.8, lmax=10)` has the same interface and finds the rotation by an FFT over the rotation group instead of principal-axis starts. `congrust.HarmonicAlign(scale=0.8, lmax=10)` computes the overlap coefficients from a radial projection of each structure, so that step costs the same for any atom count (the refinement still grows with the atoms); at the default `points_per_sigma` its distances agree with `SphericalAlign`'s to about 1e-6, though near-tied peaks may resolve differently. In timings on random 28 to 1000 atom clusters it was comparable to `SphericalAlign` from about 60 atoms, slower below, and never reliably faster, so it offers no speed advantage; each structure keeps a projection in memory. `congrust.FrameAlign()` builds candidate rotations from local atomic frames, and `congrust.BestOf([congrust.SphericalAlign(), congrust.FrameAlign()])` keeps the lowest distance of several methods. `congrust.BranchBoundAlign()` searches the whole rotation ball by branch and bound and returns a proven `lower_bound` with a `certified` flag: when it is true the distance is the global minimum within `abs_tol + rel_tol * distance`, and when the `max_cubes` budget runs out first the gap stays visible (or `strict=True` raises). It suits small clusters; `BestOf` keeps its certificate when another member wins.

`congrust.PeriodicAlign(cell)` aligns two configurations of one orthorhombic periodic system by a translation, optionally a lattice symmetry operation (`symmetries=True`), and a permutation within groups, by minimum-image distance. The default `method="fourier"` finds translation peaks of the density overlap on an FFT grid and is fast but a heuristic, so it can miss the global optimum on unrelated configurations; `method="branch_bound"` searches the translations with proven bounds and returns `lower_bound` and `certified` as above. Branch and bound costs about 1 s per pair at 64 atoms, about 19 s at 256, and over 10 minutes at 256 atoms with symmetries at the default `max_cubes`, so lower `max_cubes` for larger systems. Each prepared structure keeps about 577 bytes per atom per group of structure factors, and a batch keeps all of them in memory.

`distance` is the square root of the summed squared coordinate differences; the RMSD is `distance / sqrt(n_atoms)`. Batch calls (`one_to_many`, `many_to_many`, `all_pairs`) take a `threads` argument and give the same results for any thread count.

## Rotating angular-momentum data

`congrust.rotation` gives Wigner D matrices (`wigner_d(l, rotation, order="standard"|"pyscf"|"qe")`) and rotates l-resolved real-harmonic coefficients. Data attached to the target atoms follows an alignment into the reference frame:

```python
from congrust import rotation

# data: (n_atoms, sum(2 * l + 1 for l in ls)) coefficients of the target atoms
result = congrust.IterativeAlign().align(reference, target)
moved = rotation.rotate_l_resolved(
    data[result.permutation], ls, result.rotation, inverted=result.inverted
)   # coefficients in the reference frame
```

`order="qe"` follows Quantum ESPRESSO (l <= 3, odd-m functions carry the sign (-1)^m). Some codes use the QE order but drop the (-1)^m sign on odd-m functions; their matrices equal `S @ wigner_d(l, R, order="qe") @ S` with `S` the diagonal of (-1)^m per function in QE order. `from_euler_zyz` and `to_euler_zyz` convert between Euler angles and rotation matrices.

## Finding a motif in a larger structure

`congrust.MotifSearch` finds a smaller structure inside a larger one, a cluster or a periodic box, pairing atoms by element label:

```python
search = congrust.MotifSearch()
match = search.align(motif, box, motif_symbols, box_symbols, cell=cell)   # best occurrence
matches = search.find_all(motif, box, motif_symbols, box_symbols, cell=cell, max_rmsd=0.2)
many = search.one_to_many(motif, structures, motif_symbols, structures_symbols, cells=cells)
moved = match.matched_positions(box, cell)   # matched atoms, unwrapped and aligned onto the motif
```

Whichever structure is smaller is the motif and `swapped` records that the larger one came first. `permutation` gives the matched atom of the larger structure for each motif atom and `unmatched` the rest; `images` holds the lattice shifts of a periodic match. A `cell` is a 3x3 array of lattice rows or a length-3 diagonal; `congrust.ase.motif_inputs(atoms)` returns `(positions, symbols, cell)` from an ASE `Atoms`.

## Largest common part of two structures

`congrust.CommonSearch(tolerance)` finds the largest set of same-label atom pairs that one rigid motion brings within `tolerance`, when each structure has atoms the other lacks:

```python
search = congrust.CommonSearch(0.3)                    # method="frames" (default) or "exact"
common = search.align(a, b, a_symbols, b_symbols)      # None below min_matched pairs
many = search.one_to_many(a, structures, a_symbols, structures_symbols, cells=cells)
moved = common.apply(b)                                # b moved onto a
```

`pairs_a` and `pairs_b` give the matched atoms and `unmatched_a` and `unmatched_b` the rest; every pair is within `tolerance` after the motion and `rmsd` is taken over the matched pairs. The frames method also handles a periodic `cell` (of the larger structure, `b` when equal) and returns the best match it finds; `periodic` of the result is `'a'` or `'b'` and names the structure that `images` unwrap (the larger one). `method="exact"` searches a consistency graph, reports a proven `upper_bound` (`certified` when the match reaches it) and does not support a cell; when it reaches `max_nodes` or `max_expansions` it returns the frames result with `exact_completed=False`, or raises with `strict=True`. `congrust.ase.common_inputs(atoms)` returns `(positions, symbols, cell)` from an ASE `Atoms`.
