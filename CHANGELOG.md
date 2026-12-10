# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `MotifSearch` `centres` (Rust `with_centres`) searches from each listed motif atom and keeps the best match, finding motifs whose central atom is displaced in the target.

### Changed

- `MotifSearch` default `cutoff_factor` is 1.5 (was 1.2) and scores in a second, wider pass beside the 1.2 one, which finds motifs with outer atoms displaced beyond 1.2 times the motif radius and never fits worse than 1.2 alone.
- `MotifSearch` is 14-39x faster on the benchmark motifs, results unchanged on them.
- `FrameAlign` is up to 2.3x faster on the benchmark pairs, with unchanged results.
- `FrameAlign`, `MotifSearch` and `CommonSearch` also search from a longer frame basis when the `k_ref` nearest atoms hold too few pairs at an angle of 30 to 150 degrees, and keep its result only when it fits better; this removes most `FrameAlign` gross misses on structures whose nearest atoms lie on a line and makes no result worse.

## [0.1.0] - 2026-12-07

### Added

- `IterativeAlign`, `SphericalAlign`, `FrameAlign`, `BranchBoundAlign`, `BestOf` and `PeriodicAlign` aligners with `align`, `align_many` and `pairwise`.
- `MotifSearch` and `CommonSearch` for motifs and common parts of two structures.
- `Structure` with labels, weights and cell; direct `ase.Atoms` input.
- Certified lower bounds from the branch-and-bound methods.
- `congrust.rotation`: Wigner D matrices in real and complex bases and rotation of l-resolved coefficients.
- Threaded batch calls with results independent of the thread count.
- Python wheels (abi3, Python 3.10+) for Linux, macOS and Windows.
