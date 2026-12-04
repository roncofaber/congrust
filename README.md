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

When labels are given, for example the element in `congrust.Structure(positions, symbols)`, matching is restricted to atoms with equal labels; a structure has a label for every atom or for none, an unlabelled structure matches all atoms freely, and pairing a labelled with an unlabelled structure raises. Every method takes a `Structure`, an (n, 3) array or an `ase.Atoms` (element symbols become labels), and `Structure` also carries `weights` and a `cell` (any lattice; `PeriodicAlign` needs an orthorhombic one). Every aligner has `align(reference, target)`, `align_many(reference, targets)` and `pairwise(structures, others=None)`, and `congrust.align`, `congrust.align_many` and `congrust.pairwise` are shortcuts that take the method as an argument.

Without a method the shortcuts use `BestOf([SphericalAlign(), FrameAlign()])`, or `PeriodicAlign()` when a structure carries a cell (an `ase.Atoms` with all `pbc` true counts). The defaults do not search mirror images or lattice symmetries: `invert=False` on every method and `symmetries=False` on `PeriodicAlign`, so pass `invert=True` (or `symmetries=True`) to a method that should. The shortcuts keep one default aligner per kind alive; an aligner caches its tables (the rotation grid of `SphericalAlign`, the inner aligner built for each label composition), so for control over that reuse hold your own aligner object and call its methods.

## Conventions

- Units: coordinates, cells, `distance`, `max_deviation` and length settings such as `scale` are in the unit of the input and nothing is converted; `rmsd` is in the same unit.
- Transform: `aligned = s * target[permutation] @ rotation.T + translation` with `s = -1` if `inverted`, so `translation` is absolute and acts on the target coordinates as given. For periodic results `aligned = wrap(...)` into the cell and the comparison with the reference is by minimum image. `result.apply(x)` does this for an array, `Structure` or `Atoms` and `result.inverse()` gives the reverse alignment. `permutation` indexes the caller's atoms of the target.
- Metrics: `distance = sqrt(sum w_i |d_i|^2)`, `rmsd = sqrt(sum w_i |d_i|^2 / sum w_i)` and `max_deviation = max |d_i|` (unweighted), with `d_i` the displacement of atom i after alignment and `w_i = 1` without weights.
- Labels in batches: the atoms of each structure may be listed in a different order, as long as the labels have the same counts. `align_many` and `pairwise` with differing label orders give the same results as a loop over `align` up to floating-point summation order.
- Weights: positive and finite, equal within a label of one structure, and equal per label across two structures that both carry them. `BranchBoundAlign`, `PeriodicAlign(method="branch_bound")` and any `BestOf` containing one reject weights (the certificate is for the unweighted objective), and `MotifSearch` and `CommonSearch` reject them too. A batch call needs the same per-label weights across the whole call, and a structure without labels forms one label, so its weights must be uniform; give it labels to weigh atoms differently.
- Cells: any non-singular lattice, a 3x3 array of lattice rows or a length-3 diagonal; `PeriodicAlign` supports orthorhombic cells only and raises `congrust.Error` otherwise. Periodic methods need the same cell on both structures and cluster methods reject a cell. `MotifSearch` and `CommonSearch` use only the cell of the larger structure (that of `b` when the sizes are equal, where both cells must then agree); a motif is always a finite set of atoms, so the cell of the smaller structure is ignored, and `periodic` of the result names the side whose cell was used.
- Errors: every input or consistency error raises `congrust.Error`, a subclass of `ValueError`.

In Rust the same verbs are the `Aligner` trait on `Structure` values that borrow their positions:

```rust
use congrust::{Aligner, IterativeAlign, Structure};

fn main() -> congrust::Result<()> {
    let reference = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.5, 0.0], [0.0, 0.0, 2.0]];
    let labels = ["O", "H", "H", "H"];
    // The target is the reference rotated by 90 degrees about z, with its atoms listed in another order.
    let target = [[-1.5, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0], [0.0, 0.0, 0.0]];
    let target_labels = ["H", "H", "H", "O"];

    let reference = Structure::new(&reference).with_labels(&labels)?;
    let target_structure = Structure::new(&target).with_labels(&target_labels)?;

    let aligner = IterativeAlign::new().with_invert(false);
    let alignment = aligner.align(&reference, &target_structure)?;
    println!("distance {:.3e}, rmsd {:.3e}", alignment.distance(), alignment.rmsd());

    let moved = alignment.apply(&target)?;
    println!("first atom moved to {:?}", moved[0]);
    Ok(())
}
```

`congrust.SphericalAlign(scale=0.8, lmax=10)` has the same interface and finds the rotation by an FFT over the rotation group instead of principal-axis starts. `congrust.FrameAlign()` builds candidate rotations from local atomic frames, and `congrust.BestOf([congrust.SphericalAlign(), congrust.FrameAlign()])` keeps the lowest distance of several methods. `congrust.BranchBoundAlign()` searches the whole rotation ball by branch and bound and returns a proven `lower_bound` with a `certified` flag: when it is true the distance is the global minimum within `abs_tol + rel_tol * distance`, and when the `max_cubes` budget runs out first the gap stays visible (or `strict=True` raises). It suits small clusters; `BestOf` keeps its certificate when another member wins.

`congrust.PeriodicAlign()` aligns two configurations of one orthorhombic periodic system by a translation, optionally a lattice symmetry operation (`symmetries=True`), and a permutation within labels, by minimum-image distance. The default `method="fourier"` finds translation peaks of the density overlap on an FFT grid and is fast but a heuristic, so it can miss the global optimum on unrelated configurations; `method="branch_bound"` searches the translations with proven bounds and returns `lower_bound` and `certified` as above. Branch and bound costs about 1 s per pair at 64 atoms, about 19 s at 256, and over 10 minutes at 256 atoms with symmetries at the default `max_cubes`, so lower `max_cubes` for larger systems. Each prepared structure keeps about 577 bytes per atom per label of structure factors, and a batch keeps all of them in memory.

Batch calls (`align_many`, `pairwise`) take a `threads` argument and give the same results for any thread count.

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
match = search.align(motif, box)   # best occurrence; each is a Structure, the box carrying its cell
matches = search.find_all(motif, box, max_rmsd=0.2)
many = search.align_many(motif, structures)
moved = match.matched_positions(box)   # matched atoms, unwrapped and aligned onto the motif
```

Whichever structure is smaller is the motif and `swapped` records that the larger one came first. `permutation` gives the matched atom of the larger structure for each motif atom and `unmatched` the rest; `images` holds the lattice shifts of a periodic match. A cell is a 3x3 array of lattice rows or a length-3 diagonal on the `Structure`.

## Largest common part of two structures

`congrust.CommonSearch(tolerance)` finds the largest set of same-label atom pairs that one rigid motion brings within `tolerance`, when each structure has atoms the other lacks:

```python
search = congrust.CommonSearch(0.3)                    # method="frames" (default) or "exact"
common = search.align(a, b)                             # None below min_matched pairs
many = search.align_many(a, structures)
moved = common.apply(b)                                # b moved onto a
```

`pairs_a` and `pairs_b` give the matched atoms and `unmatched_a` and `unmatched_b` the rest; every pair is within `tolerance` after the motion and `rmsd` is taken over the matched pairs. The frames method also handles a periodic cell (of the larger structure, `b` when equal) and returns the best match it finds; `periodic` of the result is `'a'` or `'b'` and names the structure that `images` unwrap (the larger one). `method="exact"` searches a consistency graph, reports a proven `upper_bound` (`certified` when the match reaches it) and does not support a cell; when it reaches `max_nodes` or `max_expansions` it returns the frames result with `exact_completed=False`, or raises with `strict=True`.
