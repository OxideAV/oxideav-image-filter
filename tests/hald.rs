//! Check the public two-input path with a standard row-major Hald image.
use oxideav_core::{PixelFormat, VideoFrame, VideoPlane};
use oxideav_image_filter::{HaldInterpolation, HaldTable, TwoInputImageFilter, VideoStreamParams};

fn frame(stride: usize, data: Vec<u8>) -> VideoFrame {
    VideoFrame {
        pts: Some(1234),
        planes: vec![VideoPlane { stride, data }],
    }
}

#[test]
fn packed_table_reads_all_green_rows_and_preserves_source_alpha() {
    // Level two puts two red ramps on each row. Neither plane is tight.
    let mut cube = vec![0xea; 8 * 36];
    for i in 0..64 {
        let v = i / 8 * 36 + i % 8 * 4;
        let (r, g, b) = ((i % 4) as u8, (i / 4 % 4) as u8, (i / 16) as u8);
        cube[v..v + 4].copy_from_slice(&[b * 85, 255 - g * 85, r * 85, 0]);
    }
    let cube = frame(36, cube);
    let src = frame(
        14,
        vec![
            55, 110, 101, 11, 90, 250, 233, 12, 255, 0, 0, 13, 1, 2, 24, 94, 180, 14, 0, 255, 0,
            15, 65, 236, 195, 16, 3, 4,
        ],
    );
    let p = VideoStreamParams::new(PixelFormat::Rgba, 3, 2);
    for mode in [HaldInterpolation::Trilinear, HaldInterpolation::Tetrahedral] {
        let out = HaldTable::from_size(8, 8)
            .unwrap()
            .with_interpolation(mode)
            .apply_two(&src, &cube, p)
            .unwrap();
        assert_eq!(out.pts, src.pts);
        assert_eq!(out.planes[0].stride, 12);
        assert_eq!(
            out.planes[0].data,
            [
                101, 145, 55, 11, 233, 5, 90, 12, 0, 255, 255, 13, 180, 161, 24, 14, 0, 0, 0, 15,
                195, 19, 65, 16
            ]
        );
    }
}

#[test]
fn modes_are_distinct_for_a_non_linear_cell() {
    let mut cube = vec![0; 8 * 8 * 3];
    // Only (1,1,1) is white. Relative position is (0.8,0.6,0.4).
    cube[21 * 3..22 * 3].fill(255);
    let cube = frame(24, cube);
    let src = frame(3, vec![68, 51, 34]);
    let p = VideoStreamParams::new(PixelFormat::Rgb24, 1, 1);
    for (interpolation, value) in [
        (HaldInterpolation::Nearest, 0),
        (HaldInterpolation::Trilinear, 49),
        (HaldInterpolation::Tetrahedral, 102),
    ] {
        let out = HaldTable::new(2)
            .unwrap()
            .with_interpolation(interpolation)
            .apply_two(&src, &cube, p)
            .unwrap();
        assert_eq!(out.planes[0].data, [value; 3]);
    }
}

#[test]
fn float_table_uses_unquantized_coordinates_and_keeps_extended_range() {
    let pixels = |rgb: Vec<f32>| rgb.into_iter().flat_map(f32::to_le_bytes).collect();
    let mut table = vec![];
    for i in 0..729 {
        table.extend([
            (i % 9) as f32 / 8.,
            (i / 9 % 9) as f32 / 8.,
            (i / 81) as f32 / 4. - 0.5,
        ]);
    }
    let cube = frame(27 * 12, pixels(table));
    let src = frame(
        24,
        pixels(vec![f32::NAN, -0.3, 1.5, 0.12345, 0.74102, 0.15]),
    );
    let p = VideoStreamParams::new(PixelFormat::RgbF32Le, 2, 1);
    for mode in [HaldInterpolation::Trilinear, HaldInterpolation::Tetrahedral] {
        let output = HaldTable::new(3)
            .unwrap()
            .with_interpolation(mode)
            .apply_two(&src, &cube, p)
            .unwrap();
        let values = output.planes[0].data.as_chunks::<4>().0;
        assert_eq!(values.len(), 6);
        for (bytes, target) in values.iter().zip([0., 0., 1.5, 0.12345, 0.74102, -0.2]) {
            assert!((f32::from_le_bytes(*bytes) - target).abs() < 1e-6);
        }
    }
}

#[test]
fn validate_table_geometry_and_both_plane_lengths() {
    for side in [0, 1, 7, 9, 63, 65, u32::MAX] {
        assert!(HaldTable::from_size(side, side).is_err())
    }
    for side in [8, 27, 64, 512, 4096] {
        assert!(HaldTable::from_size(side, side).is_ok())
    }
    assert!(HaldTable::from_size(8, 27).is_err());
    assert!(HaldTable::new(u32::MAX).is_err());
    let f = HaldTable::new(2).unwrap();
    let p = VideoStreamParams::new(PixelFormat::Rgb24, 1, 1);
    assert!(
        f.apply_two(&frame(3, vec![0; 3]), &frame(24, vec![0; 191]), p)
            .is_err()
    );
    assert!(
        f.apply_two(&frame(3, vec![0; 2]), &frame(24, vec![0; 192]), p)
            .is_err()
    );
}
