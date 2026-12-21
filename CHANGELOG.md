# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [0.3.1] - 2026-12-21

### Changed

- `FrameAlign`, `MotifSearch` and `CommonSearch` are faster, with identical results.

### Fixed

- Fits of collinear or nearly collinear atoms no longer return a wrong rotation on rare occasions.
- `CommonSearch` fits collinear matched atoms by least squares and no longer loses pairs to a poor fit.
- `PeriodicAlign` with `symmetries` no longer treats slightly unequal short axes as equal in strongly elongated cells, which gave a rotation that was not orthogonal.

## [0.3.0] - 2026-12-11

### Breaking

- American spelling in the public API: Python `MotifSearch(centres=..., n_per_centre=...)` and the `centres` and `n_per_centre` properties are now `centers` and `n_per_center`; Rust `MotifSearch::with_centres`, `with_n_per_centre`, `centres` and `n_per_centre` are now `with_centers`, `with_n_per_center`, `centers` and `n_per_center`. The old names are removed.

### Changed

- `FrameAlign` scores frame candidates in order of how closely their atom pairs match the reference basis, which tightens pruning early: in the Python wheels (release profile with `codegen-units = 1`) 1.1-5.6x faster on most benchmark sets and unchanged on small molecules and random clusters, with identical results.
- Release builds use `codegen-units = 1`; Rust users can set it in their own release profile for the same speed (see [Rust API](docs/rust.md)).

## [0.2.0] - 2026-12-11

### Breaking

- Rust: `Seed`, `PeriodicMethod`, `RealOrder` and `BatchOptions` are `#[non_exhaustive]`; build `BatchOptions` with `BatchOptions::default().with_threads(..).with_distances_only(..)`.
- Rust: `rotation::wigner_d_complex` returns a `Result` and fails above degree 64 or for a matrix that is not a proper rotation, as do `wigner_d_real`, `wigner_d_real_block` and `rotate_l_resolved` for the matrix.
- Python 3.11 and NumPy 2.0 are the new floors (were 3.10 and NumPy 1.21); the wheels are abi3 for 3.11+.
- Python `congrust.Aligner` is a union of the method classes, which is what `align`, `align_many` and `pairwise` accept for `method`, instead of a Protocol; the error for another object lists the classes.

### Added

- `MotifSearch` `centres` (Rust `with_centres`) searches from several motif atoms and keeps the best match.
- Rust: `BatchOptions::with_threads` and `with_distances_only`, and `rotation::wigner_d_complex_block` for a single degree.

### Changed

- `rotation.wigner_d` is 2.3-2.7x faster at degree 64, as it builds only the requested block, with identical results.
- `MotifSearch` default `cutoff_factor` is 1.5 (was 1.2): a second, wider scoring pass finds outer motif atoms displaced beyond 1.2 times the motif radius, and `align` never returns a worse fit than the 1.2 pass when that pass finds a candidate.
- `CommonSearch` frames is 1.9x faster at 60 atoms and 2.5x at 100, with identical results.
- `MotifSearch` is 9-22x and `FrameAlign` 1.1-2.1x faster than 0.1.0 on the benchmark.
- `FrameAlign`, `MotifSearch` and `CommonSearch` also search from a longer frame basis when the nearest atoms are nearly collinear and keep it only when it fits better, removing most `FrameAlign` gross misses on such structures.
- `PeriodicAlign` branch and bound is 1.3x faster on a 64-atom unrelated pair, with identical results.
- When only the wider pass or the longer basis finds a candidate, its result replaces the principal-axes fallback and `strict` no longer raises.
- `CommonSearch` `method="exact"` is about 20-30% slower, from the deviation-weighted refits and the frames comparison they can trigger.
- `BranchBoundAlign` is 2.9-3.3x faster on 14- and 30-atom pairs, with identical distances, permutations and certification; lower bounds can differ in the last digits.

### Fixed

- `CommonSearch` keeps common parts whose least-squares refit pushes some pairs beyond the tolerance: deviation-weighted refits recover them, so both methods return more pairs on near-tolerance inputs and `method="exact"` certifies more matches.
- The sdist includes `tests/python`.
- `SphericalAlign` treats a flat overlap grid (one atom, coincident atoms, radii far beyond the kernel width) as having no peak, so `strict` raises and the identity start is tagged `fallback` as documented.
- Deserialising an alignment or match result rejects a rotation that is not a proper rotation matrix.
- `MotifSearch` builds frames for a motif whose nearest atoms are collinear with the central atom and whose farther atoms bend from that line by less than 30 degrees, keeping the principal-axes fallback only when it fits better, and no longer raises for it with `strict`.
- `MotifSearch.find_all` includes the match `align` returns and keeps the lower-distance copy of a repeated match, such as one in another periodic image, so its best result is never worse than `align`'s.
- `max_cubes` counts the root cubes of `BranchBoundAlign` and `PeriodicAlign` branch and bound, so a budget below the root count stops early with a zero lower bound.
- Python constructors of `Structure`, `Alignment`, `MotifMatch` and `CommonMatch` accept array-likes for type checkers, and the `_core` stub declares settings as read-only properties.
- The extension's assignment and rotation functions reject arrays that are not C-contiguous instead of reading them in the wrong order.
- `Alignment.apply` compares cells symmetrically, `apply` on `ase.Atoms` checks positions and rejects partial periodicity, and errors for `ase.Atoms` inputs name the argument.
- Batch calls name the offending entry for targets of the wrong shape, and stacked targets are validated before periodicity is counted.
- `Alignments` indexing with a 0-D array returns read-only arrays, a boolean scalar index raises, and equality ignores the order of the method table.
- `Alignment`, `Alignments`, `MotifMatch` and `CommonMatch` raise `Error` for index arrays that are not 1-D, a permutation that repeats an index or exceeds the atom count, and non-integer `images`.
- `rotation.wigner_d` with `order="qe"` raises for `l > 3` on an empty stack, and `rotate_l_resolved` raises `Error` for ragged `ls`.
- A batch aligns a pair under the call's weights only when one of its structures carries weights, so an unweighted pair no longer depends on its batch neighbours.
- `pairwise` with an empty first set keeps the atom count, cell and validation of `others`, and `MotifSearch.align_many` reports an out-of-range `centres` index as an error of the motif.
- Asymmetric `pairwise` certifies a cell when the merged bound of both directions closes the gap, and `CommonSearch` on equal sizes keeps the certificate proved by either role order.
- `CommonSearch` frames finds a common part along a line when the atoms nearest a centre are collinear with it.
- `MotifSearch.find_all` numbers `source_rank` per target centre without gaps.
- `CommonSearch` and `MotifSearch` raise `Error` for integer labels on one structure and string labels on the other, as the aligners do; `CommonSearch` returned no match.

## [0.1.0] - 2026-12-07

### Added

- `IterativeAlign`, `SphericalAlign`, `FrameAlign`, `BranchBoundAlign`, `BestOf` and `PeriodicAlign` aligners with `align`, `align_many` and `pairwise`.
- `MotifSearch` and `CommonSearch` for motifs and common parts of two structures.
- `Structure` with labels, weights and cell; direct `ase.Atoms` input.
- Certified lower bounds from the branch-and-bound methods.
- `congrust.rotation`: Wigner D matrices in real and complex bases and rotation of l-resolved coefficients.
- Threaded batch calls with results independent of the thread count.
- Python wheels (abi3, Python 3.10+) for Linux, macOS and Windows.
