# Rust API

The Python verbs are the `Aligner` trait on `Structure` values that borrow their positions:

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

    let aligner = IterativeAlign::new().with_max_iter(100)?;
    let alignment = aligner.align(&reference, &target_structure)?;
    println!("distance {:.3e}, rmsd {:.3e}", alignment.distance(), alignment.rmsd());

    let moved = alignment.apply(&target)?;
    println!("first atom moved to {:?}", moved[0]);
    Ok(())
}
```

Settings are set with `with_*` builders; those that validate return a `Result`, and `SphericalAlign::new(scale, lmax)` takes its two settings as arguments. Batch calls take `BatchOptions::default().with_threads(..)`. The `serde` feature makes the result types serializable. The [conventions](conventions.md) apply unchanged, with `R @ x` on column vectors where the Python formulas write `x @ rotation.T`.

Set `codegen-units = 1` under `[profile.release]` in your own `Cargo.toml` to match the speed of the Python wheels, which are built that way.

The full API reference is on [docs.rs](https://docs.rs/congrust).
