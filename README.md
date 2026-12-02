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

`congrust.SphericalAlign(scale=0.8, lmax=10)` has the same interface and finds the rotation by an FFT over the rotation group instead of principal-axis starts. `congrust.FrameAlign()` builds candidate rotations from local atomic frames, and `congrust.BestOf([congrust.SphericalAlign(), congrust.FrameAlign()])` keeps the lowest distance of several methods.

`distance` is the square root of the summed squared coordinate differences; the RMSD is `distance / sqrt(n_atoms)`. Batch calls (`one_to_many`, `many_to_many`, `all_pairs`) take a `threads` argument and give the same results for any thread count.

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
