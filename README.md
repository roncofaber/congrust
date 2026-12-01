# congrust

congrust is a Rust library, with Python bindings, for aligning atomic structures: it finds the rotation, optional inversion and atom permutation that bring one structure onto another and reports the resulting distance.

## Install

```
pip install congrust
```

Wheels are abi3 (Python 3.10 and later) for Linux x86_64 and aarch64, macOS arm64 and Windows x86_64. From a checkout, `pip install .` needs a Rust toolchain of 1.88 or newer.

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

`distance` is the square root of the summed squared coordinate differences; the RMSD is `distance / sqrt(n_atoms)`. Batch calls (`one_to_many`, `many_to_many`, `all_pairs`) take a `threads` argument and give the same results for any thread count.
