# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- `MotifSearch` is 19-44x faster on `align` and about 5x on `find_all`: frame candidates are scored against the worst kept one and hopeless target centres are skipped; results are unchanged.

## [0.1.0] - 2026-12-07

### Added

- `IterativeAlign`, `SphericalAlign`, `FrameAlign`, `BranchBoundAlign`, `BestOf` and `PeriodicAlign` aligners with `align`, `align_many` and `pairwise`.
- `MotifSearch` and `CommonSearch` for motifs and common parts of two structures.
- `Structure` with labels, weights and cell; direct `ase.Atoms` input.
- Certified lower bounds from the branch-and-bound methods.
- `congrust.rotation`: Wigner D matrices in real and complex bases and rotation of l-resolved coefficients.
- Threaded batch calls with results independent of the thread count.
- Python wheels (abi3, Python 3.10+) for Linux, macOS and Windows.
