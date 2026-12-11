# Roadmap

## Known limits

- `PeriodicAlign` supports orthorhombic cells only; `Structure` accepts any lattice.
- `PeriodicAlign(method="fourier")` is a heuristic: in our tests it misses the optimum on about one in three unrelated 64-atom packings. `method="branch_bound"` certifies but costs about 1 s per pair at 64 atoms, 19 s at 256, and over 10 minutes at 256 atoms with `symmetries=True` at the default `max_cubes`.
- Periodic batches keep the structure factors of every structure in memory, about 577 bytes per atom per label.
- `BranchBoundAlign` suits small clusters; its cost grows quickly with size.
- Weights are rejected by the branch-and-bound methods, `MotifSearch` and `CommonSearch`.
- `CommonSearch(method="exact")` does not support a cell.
- `SphericalAlign`: `lmax` is at most 64 and memory grows as `lmax**4`.
- `congrust.rotation` with `order="qe"` covers l <= 3.

## Planned

- `PeriodicAlign` for triclinic cells.
- Faster periodic branch and bound for larger cells.
- Matching of angular-momentum (orbital) data attached to atoms.
- GPU backend for batch alignment.
- A hosted Python API reference.
- Point-group symmetry analysis of clusters.
- A Hausdorff pre-filter for frame candidates, for speed on symmetric clusters.
