# Rotating angular-momentum data

`congrust.rotation` gives Wigner D matrices (`wigner_d(l, rotation, basis="real"|"complex", order="standard"|"pyscf"|"qe")`) and rotates l-resolved real-harmonic coefficients. Data attached to the target atoms follows an alignment into the reference frame:

```python
from congrust import rotation

# data: (n_atoms, sum(2 * l + 1 for l in ls)) coefficients of the target atoms
result = congrust.IterativeAlign().align(reference, target)
moved = rotation.rotate_l_resolved(
    data[result.permutation], ls, result.rotation, inverted=result.inverted
)   # coefficients in the reference frame
```

`order="qe"` follows Quantum ESPRESSO (l <= 3, odd-m functions carry the sign (-1)^m). Some codes use the QE order but drop the (-1)^m sign on odd-m functions; their matrices equal `S @ wigner_d(l, R, order="qe") @ S` with `S` the diagonal of (-1)^m per function in QE order. `rotation` must be a proper rotation (orthogonal within 1e-6, positive determinant); other matrices raise `congrust.Error`. `from_euler_zyz` and `to_euler_zyz` convert between Euler angles (radians) and rotation matrices. Rotations are active 3x3 matrices acting on column vectors, as `Alignment.rotation`, and `basis="complex"` gives the matrices for complex harmonics.
