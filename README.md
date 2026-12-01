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
