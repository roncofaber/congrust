# congrust

congrust aligns atomic structures: it finds the rotation, optional inversion and atom permutation that bring one structure onto another and reports the resulting distance. It is a Rust library with Python bindings, for clusters, periodic cells, motifs inside larger structures and common parts of two structures.

## Install

Until the first release, install from a checkout (Rust 1.88 or newer, Python 3.10 or newer):

```
pip install .            # or ".[ase]" for ASE integration
```

For development, `maturin develop --release` builds the extension in place; see [CONTRIBUTING.md](https://github.com/roncofaber/congrust/blob/main/CONTRIBUTING.md).

## Quick start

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

Every aligner has `align(reference, target)`, `align_many(reference, targets)` and `pairwise(structures, others=None)`; `congrust.align`, `congrust.align_many` and `congrust.pairwise` take the method as an argument. Inputs are a `congrust.Structure` (positions, labels, weights, cell), an (n, 3) array or an `ase.Atoms` (element symbols become labels). Batch calls take a `threads` argument and give the same results for any thread count.

Without a method the shortcuts use `BestOf([SphericalAlign(), FrameAlign()])`, or `PeriodicAlign()` when a structure carries a cell (an `ase.Atoms` with all `pbc` true counts). No method searches mirror images or lattice symmetries unless asked: pass `invert=True`, and `symmetries=True` on `PeriodicAlign`. An aligner caches its tables (rotation grid, per-label inner aligners), so hold one aligner object for repeated calls.

## Methods

| Method | Approach | Based on |
|---|---|---|
| `IterativeAlign` | Principal-axis starts refined by alternating assignment and rotation fits | [1-5] |
| `SphericalAlign` | Gaussian overlap on a rotation grid by SO(3) FFT; every peak refined | [6, 7] |
| `FrameAlign` | Candidate rotations from local atomic frames, refined | [10] |
| `BranchBoundAlign` | Best-first branch and bound over rotations; returns a proven `lower_bound` | [6, 8, 9] |
| `BestOf` | Runs several methods and keeps the lowest distance; a proven lower bound carries over | |
| `PeriodicAlign` | Translation (and lattice symmetry) search in an orthorhombic cell, by FFT peaks (`fourier`) or branch and bound | [6, 8] |
| `MotifSearch` | Best (or every) occurrence of a smaller structure inside a larger one | [10] |
| `CommonSearch` | Largest set of atom pairs that one rigid motion brings within a tolerance | [10, 11] |

`BranchBoundAlign` and `PeriodicAlign(method="branch_bound")` set `certified` when the distance is within `abs_tol + rel_tol * distance` of the global minimum; when the `max_cubes` budget runs out first the gap stays visible, or `strict=True` raises. Branch and bound suits small clusters; periodic branch and bound costs about 1 s per pair at 64 atoms and 19 s at 256. The `fourier` periodic method is fast but heuristic and can miss the global optimum on unrelated configurations. Known limits and plans are in [ROADMAP.md](https://github.com/roncofaber/congrust/blob/main/ROADMAP.md).

## Conventions

- Labels: when given (for example element symbols), atoms only match atoms with an equal label. A structure has a label for every atom or for none; an unlabelled structure matches all atoms freely, and pairing a labelled with an unlabelled structure raises.
- Units: coordinates, cells, `distance`, `max_deviation` and length settings such as `scale` are in the unit of the input and nothing is converted; `rmsd` is in the same unit.
- Transform: `aligned = s * target[permutation] @ rotation.T + translation` with `s = -1` if `inverted`, so `translation` is absolute and acts on the target coordinates as given. For periodic results `aligned = wrap(...)` into the cell and the comparison with the reference is by minimum image. `result.apply(x)` does this for an array, `Structure` or `Atoms` and `result.inverse()` gives the reverse alignment. `permutation` indexes the caller's atoms of the target.
- Metrics: `distance = sqrt(sum w_i |d_i|^2)`, `rmsd = sqrt(sum w_i |d_i|^2 / sum w_i)` and `max_deviation = max |d_i|` (unweighted), with `d_i` the displacement of atom i after alignment and `w_i = 1` without weights.
- Labels in batches: the atoms of each structure may be listed in a different order, as long as the labels have the same counts. `align_many` and `pairwise` with differing label orders give the same results as a loop over `align` up to floating-point summation order.
- Weights: positive and finite, equal within a label of one structure, and equal per label across two structures that both carry them. `BranchBoundAlign`, `PeriodicAlign(method="branch_bound")` and any `BestOf` containing one reject weights (the certificate is for the unweighted objective), and `MotifSearch` and `CommonSearch` reject them too. A batch call needs the same per-label weights across the whole call, and a structure without labels forms one label, so its weights must be uniform; give it labels to weigh atoms differently.
- Cells: any non-singular lattice, a 3x3 array of lattice rows or a length-3 diagonal; `PeriodicAlign` supports orthorhombic cells only and raises `congrust.Error` otherwise. Periodic methods need the same cell on both structures and cluster methods reject a cell. `MotifSearch` and `CommonSearch` use only the cell of the larger structure (that of `b` when the sizes are equal, where both cells must then agree); a motif is always a finite set of atoms, so the cell of the smaller structure is ignored, and `periodic` of the result names the side whose cell was used.
- Errors: every input or consistency error raises `congrust.Error`, a subclass of `ValueError`.

## Rust

The same verbs are the `Aligner` trait on `Structure` values that borrow their positions:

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

## Citing

If you use congrust, cite it with the metadata in [CITATION.cff](https://github.com/roncofaber/congrust/blob/main/CITATION.cff) and the papers of the methods you use.

## References

1. W. Kabsch, "A solution for the best rotation to relate two sets of vectors", Acta Cryst. A 32, 922 (1976). [doi:10.1107/S0567739476001873](https://doi.org/10.1107/S0567739476001873)
2. D. L. Theobald, "Rapid calculation of RMSDs using a quaternion-based characteristic polynomial", Acta Cryst. A 61, 478 (2005). [doi:10.1107/S0108767305015266](https://doi.org/10.1107/S0108767305015266)
3. P. Liu, D. K. Agrafiotis, D. L. Theobald, "Fast determination of the optimal rotational matrix for macromolecular superpositions", J. Comput. Chem. 31, 1561 (2010). [doi:10.1002/jcc.21439](https://doi.org/10.1002/jcc.21439)
4. R. Jonker, A. Volgenant, "A shortest augmenting path algorithm for dense and sparse linear assignment problems", Computing 38, 325 (1987). [doi:10.1007/BF02278710](https://doi.org/10.1007/BF02278710)
5. D. F. Crouse, "On implementing 2D rectangular assignment algorithms", IEEE Trans. Aerosp. Electron. Syst. 52, 1679 (2016). [doi:10.1109/TAES.2016.140952](https://doi.org/10.1109/TAES.2016.140952)
6. M. Griffiths, S. P. Niblett, D. J. Wales, "Optimal alignment of structures for finite and periodic systems", J. Chem. Theory Comput. 13, 4914 (2017). [doi:10.1021/acs.jctc.7b00543](https://doi.org/10.1021/acs.jctc.7b00543)
7. P. J. Kostelec, D. N. Rockmore, "FFTs on the rotation group", J. Fourier Anal. Appl. 14, 145 (2008). [doi:10.1007/s00041-008-9013-5](https://doi.org/10.1007/s00041-008-9013-5)
8. R. I. Hartley, F. Kahl, "Global optimization through rotation space search", Int. J. Comput. Vis. 82, 64 (2009). [doi:10.1007/s11263-008-0186-9](https://doi.org/10.1007/s11263-008-0186-9)
9. J. Yang, H. Li, D. Campbell, Y. Jia, "Go-ICP: A globally optimal solution to 3D ICP point-set registration", IEEE Trans. Pattern Anal. Mach. Intell. 38, 2241 (2016). [doi:10.1109/TPAMI.2015.2513405](https://doi.org/10.1109/TPAMI.2015.2513405)
10. M. Gunde, N. Salles, A. Hémeryck, L. Martin-Samos, "IRA: A shape matching approach for recognition and comparison of generic atomic patterns", J. Chem. Inf. Model. 61, 5446 (2021). [doi:10.1021/acs.jcim.1c00567](https://doi.org/10.1021/acs.jcim.1c00567)
11. E. Tomita, Y. Sutani, T. Higashi, S. Takahashi, M. Wakatsuki, "A simple and faster branch-and-bound algorithm for finding a maximum clique", WALCOM 2010, LNCS 5942, 191 (2010). [doi:10.1007/978-3-642-11440-3_18](https://doi.org/10.1007/978-3-642-11440-3_18)

## Acknowledgements

- [fastoverlap](https://github.com/matthewghgriffiths/fastoverlap) by M. Griffiths, the implementation accompanying [6], inspired this work and served to check results during development. congrust is an independent implementation written from the papers and contains no fastoverlap code.
- [IterativeRotationsAssignments](https://github.com/mammasmias/IterativeRotationsAssignments), the implementation accompanying [10], inspired `FrameAlign`, `MotifSearch` and the frames method of `CommonSearch`.
- congrust builds on [nalgebra](https://nalgebra.rs), [RustFFT](https://github.com/ejmahler/RustFFT), [Rayon](https://github.com/rayon-rs/rayon), [PyO3](https://pyo3.rs), [rust-numpy](https://github.com/PyO3/rust-numpy) and [maturin](https://www.maturin.rs).

## License

Licensed under either of [Apache License 2.0](https://github.com/roncofaber/congrust/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/roncofaber/congrust/blob/main/LICENSE-MIT) at your option. Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in congrust, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
