use std::f64::consts::PI;

use crate::blocks::rotation::Rotation;

/// An axis-aligned cube of angle-axis vectors: every `r` with `|r - centre|_inf <= half`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cube {
    pub centre: [f64; 3],
    pub half: f64,
}

impl Cube {
    pub fn root() -> Cube {
        Cube {
            centre: [0.0; 3],
            half: PI,
        }
    }

    /// Octant `k` has the sign of axis `a` positive when bit `a` of `k` is set.
    pub fn children(&self) -> [Cube; 8] {
        let h = self.half / 2.0;
        std::array::from_fn(|k| Cube {
            centre: std::array::from_fn(|a| self.centre[a] + if k >> a & 1 == 1 { h } else { -h }),
            half: h,
        })
    }

    pub fn rotation(&self) -> Rotation {
        from_angle_axis(self.centre)
    }

    /// Whether every vector of the cube is longer than pi, so it only holds rotations that the ball of radius pi already covers.
    pub fn outside_ball(&self) -> bool {
        let closest: f64 = self
            .centre
            .iter()
            .map(|c| (c.abs() - self.half).max(0.0).powi(2))
            .sum();
        closest.sqrt() > PI
    }

    /// An upper bound on the angle between `R(r)` and the centre rotation for every `r` in the cube: the exponential map does not stretch distances, and the farthest corner is `sqrt(3) half` away.
    pub fn delta(&self) -> f64 {
        PI.min(3.0_f64.sqrt() * self.half)
    }
}

/// Rodrigues rotation about `r / |r|` by `|r|`.
pub fn from_angle_axis(r: [f64; 3]) -> Rotation {
    let t2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    let t = t2.sqrt();
    let (s, c) = if t < 1e-4 {
        (
            1.0 - t2 / 6.0 + t2 * t2 / 120.0,
            0.5 - t2 / 24.0 + t2 * t2 / 720.0,
        )
    } else {
        (t.sin() / t, (1.0 - t.cos()) / t2)
    };
    let k = [[0.0, -r[2], r[1]], [r[2], 0.0, -r[0]], [-r[1], r[0], 0.0]];
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let k2: f64 = (0..3).map(|m| k[i][m] * k[m][j]).sum();
            f64::from(i == j) + s * k[i][j] + c * k2
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::rotation::matmul;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    pub(crate) fn angle_of(r: &Rotation) -> f64 {
        let trace = r[0][0] + r[1][1] + r[2][2];
        ((trace - 1.0) / 2.0).clamp(-1.0, 1.0).acos()
    }

    pub(crate) fn transpose(r: &Rotation) -> Rotation {
        std::array::from_fn(|i| std::array::from_fn(|j| r[j][i]))
    }

    fn random_cube(rng: &mut ChaCha8Rng) -> Cube {
        let centre = std::array::from_fn(|_| rng.gen_range(-PI..PI));
        let half = match rng.gen_range(0..3) {
            0 => rng.gen_range(1e-4..0.05),
            1 => rng.gen_range(0.05..1.0),
            _ => rng.gen_range(1.0..PI),
        };
        Cube { centre, half }
    }

    pub(crate) fn point_in(cube: &Cube, rng: &mut ChaCha8Rng) -> [f64; 3] {
        std::array::from_fn(|a| cube.centre[a] + rng.gen_range(-cube.half..=cube.half))
    }

    #[test]
    fn rodrigues_is_a_rotation_with_the_requested_angle() {
        for t in [0.0, 1e-9, 1e-5, 1e-3, 1.0, PI] {
            let r = from_angle_axis([t * 0.6, t * 0.0, t * 0.8]);
            assert!((angle_of(&r) - t).abs() < 1e-7, "{t}");
            let rrt = matmul(&r, &transpose(&r));
            for (i, row) in rrt.iter().enumerate() {
                for (j, v) in row.iter().enumerate() {
                    assert!((v - f64::from(i == j)).abs() < 1e-14);
                }
            }
        }
    }

    #[test]
    fn delta_bounds_rotation_angle_in_cube() {
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        for trial in 0..100_000 {
            let cube = random_cube(&mut rng);
            let r = from_angle_axis(point_in(&cube, &mut rng));
            let relative = matmul(&r, &transpose(&cube.rotation()));
            assert!(
                angle_of(&relative) <= cube.delta() + 1e-9,
                "trial {trial}: {cube:?}"
            );
        }
    }

    #[test]
    fn children_tile_parent() {
        let mut rng = ChaCha8Rng::seed_from_u64(5);
        for _ in 0..200 {
            let parent = random_cube(&mut rng);
            let children = parent.children();
            for child in &children {
                assert!((child.half - parent.half / 2.0).abs() < 1e-15);
                for a in 0..3 {
                    assert!(
                        (child.centre[a] - parent.centre[a]).abs() + child.half
                            <= parent.half + 1e-12
                    );
                }
            }
            for k in 0..8 {
                for l in k + 1..8 {
                    assert_ne!(children[k].centre, children[l].centre);
                }
            }
            for _ in 0..50 {
                let p = point_in(&parent, &mut rng);
                let hits = children
                    .iter()
                    .filter(|c| (0..3).all(|a| (p[a] - c.centre[a]).abs() <= c.half + 1e-12))
                    .count();
                assert!(hits >= 1);
            }
        }
    }

    #[test]
    fn outside_ball_matches_sampling() {
        assert!(!Cube::root().outside_ball());
        let far = Cube {
            centre: [PI, PI, PI],
            half: 0.5,
        };
        assert!(far.outside_ball());
        let mut rng = ChaCha8Rng::seed_from_u64(9);
        for _ in 0..2000 {
            let cube = random_cube(&mut rng);
            if cube.outside_ball() {
                for _ in 0..20 {
                    let p = point_in(&cube, &mut rng);
                    assert!(p.iter().map(|x| x * x).sum::<f64>().sqrt() > PI - 1e-12);
                }
            }
        }
    }
}
