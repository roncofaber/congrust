use super::cell::Cell;
use crate::{Error, Point, Result};

/// Atoms around a centre, with positions unwrapped next to the centre.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Environment {
    pub indices: Vec<u32>,
    pub positions: Vec<Point>,
    /// Integer images with `positions[i] = target[indices[i]] + images[i] @ lattice`.
    pub images: Vec<[i32; 3]>,
}

impl Environment {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.indices.len()
    }

    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    fn clear(&mut self) {
        self.indices.clear();
        self.positions.clear();
        self.images.clear();
    }
}

/// Collects the atoms within `radius` of `target[centre]` (minimum image when a cell is given), in index order with the centre first.
pub fn extract(
    target: &[Point],
    centre: usize,
    radius: f64,
    cell: Option<&Cell>,
    out: &mut Environment,
) -> Result<()> {
    out.clear();
    let Some(&c) = target.get(centre) else {
        return Err(Error::InvalidParameter(format!(
            "centre {centre} is outside the {} atoms",
            target.len()
        )));
    };
    if !radius.is_finite() || radius < 0.0 {
        return Err(Error::InvalidParameter(
            "radius must be finite and non-negative".into(),
        ));
    }
    if let Some(cell) = cell {
        if radius > cell.max_radius() {
            let reps = cell.widths().map(|w| (2.0 * radius / w).ceil() as u64);
            return Err(Error::InvalidParameter(format!(
                "radius {radius} exceeds half the shortest cell width {}; repeat the cell {} x {} x {} times along the lattice vectors",
                cell.max_radius(),
                reps[0],
                reps[1],
                reps[2]
            )));
        }
    }
    let r2 = radius * radius;
    let mut push = |j: usize, d: Point, image: [i32; 3]| {
        out.indices.push(j as u32);
        out.positions.push([c[0] + d[0], c[1] + d[1], c[2] + d[2]]);
        out.images.push(image);
    };
    push(centre, [0.0; 3], [0; 3]);
    for (j, p) in target.iter().enumerate() {
        if j == centre {
            continue;
        }
        let mut d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
        if d.iter().any(|x| !x.is_finite()) {
            return Err(Error::NonFinite);
        }
        let mut image = [0; 3];
        if let Some(cell) = cell {
            (d, image) = cell.min_image(d);
        }
        if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] <= r2 {
            push(j, d, image);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    fn cubic(a: f64) -> Cell {
        Cell::new([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]).unwrap()
    }

    #[test]
    fn extract_straddling_boundary_unwraps() {
        let cell = cubic(10.0);
        let target = [
            [9.5, 5.0, 5.0],
            [0.5, 5.0, 5.0],
            [5.0, 5.0, 5.0],
            [8.5, 5.0, 5.0],
        ];
        let mut env = Environment::new();
        extract(&target, 0, 2.0, Some(&cell), &mut env).unwrap();
        assert_eq!(env.indices, vec![0, 1, 3]);
        assert_eq!(env.images[1], [1, 0, 0]);
        assert_abs_diff_eq!(env.positions[1][0], 10.5, epsilon = 1e-12);
        assert_abs_diff_eq!(env.positions[2][0], 8.5, epsilon = 1e-12);
    }

    #[test]
    fn extract_rejects_radius_beyond_half_width() {
        let cell = cubic(10.0);
        let mut env = Environment::new();
        let err = extract(&[[0.0; 3]], 0, 12.0, Some(&cell), &mut env).unwrap_err();
        let Error::InvalidParameter(msg) = err else {
            panic!("wrong error");
        };
        assert!(msg.contains("3 x 3 x 3"), "{msg}");
    }

    #[test]
    fn extract_cluster_without_cell() {
        let target = [
            [0.0; 3],
            [30.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -2.0],
        ];
        let mut env = Environment::new();
        extract(&target, 2, 2.5, None, &mut env).unwrap();
        assert_eq!(env.indices, vec![2, 0, 3]);
        assert!(env.images.iter().all(|i| *i == [0; 3]));
        assert_eq!(env.positions[1], target[0]);
    }
}
