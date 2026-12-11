use congrust::rotation::{
    from_euler_zyz, rotate_l_resolved, to_euler_zyz, wigner_d_complex, wigner_d_complex_block,
    wigner_d_real, RealOrder,
};
use congrust::{kabsch, linear_assignment, Seed};

#[test]
fn public_paths_cover_the_python_surface() {
    let points = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, 0.0, 3.0],
    ];
    let r = from_euler_zyz(0.3, 0.7, -0.4);
    let moved: Vec<_> = points
        .iter()
        .map(|p| std::array::from_fn(|i| (0..3).map(|j| r[i][j] * p[j]).sum()))
        .collect();
    let fit = kabsch(&points, &moved, false).unwrap();
    assert!(fit.distance() < 1e-9);

    let (cols, total) = linear_assignment(&[4.0, 1.0, 1.0, 4.0], 2, 2).unwrap();
    assert_eq!((cols, total), (vec![1, 0], 2.0));

    let (a, b, g) = to_euler_zyz(&r);
    assert!((a - 0.3).abs() < 1e-9 && (b - 0.7).abs() < 1e-9 && (g + 0.4).abs() < 1e-9);

    let real = wigner_d_real(1, &r, RealOrder::Standard).unwrap();
    assert_eq!(real[1].len(), 9);
    assert_eq!(wigner_d_complex(1, &r).unwrap()[1].len(), 9);

    let mut data = [1.0, 0.0, 0.0];
    rotate_l_resolved(&mut data, &[1], &r, false, RealOrder::Standard).unwrap();
    assert!(data.iter().any(|v| *v != 0.0));
    assert_ne!(Seed::Spherical, Seed::None);

    let mirror = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]];
    assert!(wigner_d_complex(1, &mirror).is_err());
    assert!(wigner_d_real(1, &mirror, RealOrder::Standard).is_err());
    assert!(rotate_l_resolved(&mut data, &[1], &mirror, false, RealOrder::Standard).is_err());
    let full = wigner_d_complex(4, &r).unwrap();
    assert_eq!(wigner_d_complex_block(4, &r).unwrap(), full[4]);
}
