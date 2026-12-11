//! Rotation helpers: ZYZ Euler angles, Wigner D matrices and in-place rotation of real spherical-harmonic coefficients. The Python counterpart is `congrust.rotation`.

pub use crate::blocks::real_wigner::{
    check_degrees, real_d_block as wigner_d_real_block, real_d_ordered as wigner_d_real,
    rotate_l_rows as rotate_l_resolved, RealOrder, MAX_L,
};
pub use crate::blocks::rotation::{from_euler_zyz, Rotation};
pub use num_complex::Complex64;

use crate::blocks::geometry::check_proper_rotation;
use crate::blocks::wigner::{big_d, big_d_block};
use crate::Result;

/// The ZYZ Euler angles `(a, b, g)` of a proper rotation, with `b` in `[0, pi]`. The matrix is not validated: an improper or non-orthogonal one gives the angles of some other rotation.
pub fn to_euler_zyz(r: &Rotation) -> (f64, f64, f64) {
    crate::blocks::rotation::to_euler_zyz(r)
}

/// Complex Wigner D blocks for `l <= lmax`, row-major `(2l+1)^2` per degree. Fails when `lmax` exceeds [`MAX_L`] or `r` is not a proper rotation.
pub fn wigner_d_complex(lmax: usize, r: &Rotation) -> Result<Vec<Vec<Complex64>>> {
    check_degrees(&[lmax])?;
    check_proper_rotation(r)?;
    Ok(big_d(lmax, r))
}

/// The complex Wigner D block of degree `l` alone, equal to block `l` of [`wigner_d_complex`]. Fails when `l` exceeds [`MAX_L`] or `r` is not a proper rotation.
pub fn wigner_d_complex_block(l: usize, r: &Rotation) -> Result<Vec<Complex64>> {
    check_degrees(&[l])?;
    check_proper_rotation(r)?;
    Ok(big_d_block(l, r))
}
