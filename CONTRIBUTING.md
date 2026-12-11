# Contributing

## Setup

Requires Rust 1.88 or newer and Python 3.11 or newer.

```
python -m venv .venv
.venv/bin/pip install maturin numpy pytest ase scipy "ruff==0.17.6" "mypy==2.3.1"
.venv/bin/maturin develop --release
```

Rebuild with `maturin develop --release` after every Rust change.

## Checks

CI runs these, plus a check on Rust 1.88 and the Python tests on NumPy 2.0.0; run them before opening a pull request:

```
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo clippy -p congrust --all-targets --features serde -- -D warnings
cargo test --workspace
cargo test -p congrust --features serde --test serde
RUSTDOCFLAGS="-D warnings" cargo doc -p congrust --no-deps
.venv/bin/python -m pytest
.venv/bin/ruff check python tests/python
.venv/bin/mypy python/congrust
.venv/bin/mypy --check-untyped-defs tests/python
.venv/bin/python -m mypy.stubtest congrust._core
```

## Changes

- Add a test for every fixed bug or new behaviour, in the existing test files where possible.
- Alignment results are deterministic; a change that alters them must say which results change and why.
- The extension and `python/congrust` exchange positional tuples documented at the top of `crates/congrust-py/src/convert.rs`; change both sides together.
- Keep `python/congrust/_core.pyi` in line with the extension (stubtest checks it).
- Add a line to `CHANGELOG.md` under the upcoming version.

## Releases

Set the version in `Cargo.toml` (the Python package takes it from there) and in `CITATION.cff` (`version` and `date-released`), date its `CHANGELOG.md` section, and push a `vX.Y.Z` tag. The Wheels workflow builds and tests the wheels and sdist, then publishes to PyPI and crates.io.

## License

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in congrust, as defined in the Apache-2.0 license, shall be dual licensed under MIT or Apache-2.0, without any additional terms or conditions.
