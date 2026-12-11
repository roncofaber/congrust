# congrust

`congrust` is a package for the fast alignment of atomic structures. It finds the translation, rotation, optional inversion and atom permutation that best bring one structure onto another by minimising the RMSD, or for common parts the largest set of atoms that match within a tolerance. It is a Rust library with Python bindings. It handles clusters, periodic cells, motifs inside larger structures and common parts of two structures.

## Install

```bash
pip install congrust          # Python 3.11+; "congrust[ase]" for ASE integration
cargo add congrust            # Rust 1.88+
```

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

Every aligner (the `*Align` methods and `BestOf`) has `align`, `align_many` and `pairwise`; `MotifSearch` and `CommonSearch` have `align` and `align_many`. All take a `congrust.Structure` (positions, labels, weights, cell), an (n, 3) array or an `ase.Atoms`.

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

More in the [documentation](https://github.com/roncofaber/congrust/blob/main/docs/README.md): [conventions](https://github.com/roncofaber/congrust/blob/main/docs/conventions.md), [methods](https://github.com/roncofaber/congrust/blob/main/docs/methods.md), [rotation tools](https://github.com/roncofaber/congrust/blob/main/docs/rotation.md) and the [Rust API](https://github.com/roncofaber/congrust/blob/main/docs/rust.md). Known limits are in the [roadmap](https://github.com/roncofaber/congrust/blob/main/ROADMAP.md).

## Citing

If you use congrust, cite it with [CITATION.cff](https://github.com/roncofaber/congrust/blob/main/CITATION.cff) and the papers of the methods you use.

## References

1. W. Kabsch, Acta Cryst. A 32, 922 (1976). [doi:10.1107/S0567739476001873](https://doi.org/10.1107/S0567739476001873)
2. D. L. Theobald, Acta Cryst. A 61, 478 (2005). [doi:10.1107/S0108767305015266](https://doi.org/10.1107/S0108767305015266)
3. P. Liu, D. K. Agrafiotis, D. L. Theobald, J. Comput. Chem. 31, 1561 (2010). [doi:10.1002/jcc.21439](https://doi.org/10.1002/jcc.21439)
4. R. Jonker, A. Volgenant, Computing 38, 325 (1987). [doi:10.1007/BF02278710](https://doi.org/10.1007/BF02278710)
5. D. F. Crouse, IEEE Trans. Aerosp. Electron. Syst. 52, 1679 (2016). [doi:10.1109/TAES.2016.140952](https://doi.org/10.1109/TAES.2016.140952)
6. M. Griffiths, S. P. Niblett, D. J. Wales, J. Chem. Theory Comput. 13, 4914 (2017). [doi:10.1021/acs.jctc.7b00543](https://doi.org/10.1021/acs.jctc.7b00543)
7. P. J. Kostelec, D. N. Rockmore, J. Fourier Anal. Appl. 14, 145 (2008). [doi:10.1007/s00041-008-9013-5](https://doi.org/10.1007/s00041-008-9013-5)
8. R. I. Hartley, F. Kahl, Int. J. Comput. Vis. 82, 64 (2009). [doi:10.1007/s11263-008-0186-9](https://doi.org/10.1007/s11263-008-0186-9)
9. J. Yang, H. Li, D. Campbell, Y. Jia, IEEE Trans. Pattern Anal. Mach. Intell. 38, 2241 (2016). [doi:10.1109/TPAMI.2015.2513405](https://doi.org/10.1109/TPAMI.2015.2513405)
10. M. Gunde, N. Salles, A. Hémeryck, L. Martin-Samos, J. Chem. Inf. Model. 61, 5446 (2021). [doi:10.1021/acs.jcim.1c00567](https://doi.org/10.1021/acs.jcim.1c00567)
11. E. Tomita et al., WALCOM 2010, LNCS 5942, 191 (2010). [doi:10.1007/978-3-642-11440-3_18](https://doi.org/10.1007/978-3-642-11440-3_18)

## Acknowledgements

[fastoverlap](https://github.com/matthewghgriffiths/fastoverlap), the Python and Fortran implementation accompanying [6], inspired this work and served to validate the alignment results during development; congrust is an independent implementation written from the papers and contains no fastoverlap code. [IterativeRotationsAssignments](https://github.com/mammasmias/IterativeRotationsAssignments), accompanying [10], inspired `FrameAlign`, `MotifSearch` and `CommonSearch`.

## License

[MIT](https://github.com/roncofaber/congrust/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/roncofaber/congrust/blob/main/LICENSE-APACHE), at your option.
