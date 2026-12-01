//! Output-extent rules, the staged thumbnail reduction, the adaptive
//! resize and the sample offset, held tool-free. The extent table is a
//! measurement: each row is what `magick -size WxH xc: -resize GEOMETRY
//! -format '%wx%h' info:` printed (7.1.2 Q16-HDRI).

use oxideav_core::{PixelFormat, VideoFrame, VideoPlane};
use oxideav_image_filter::{
    AdaptiveResize, FitMode, ImageFilter, ResampleFilter, Resize, ResizeCondition, ResizeGeometry,
    Sample, Thumbnail, VideoStreamParams,
};

/// Source extent, request, measured output extent.
type ExtentCase = ((u32, u32), &'static str, (u32, u32));

const EXTENTS: &[ExtentCase] = &[
    ((70, 46), "50x50", (50, 33)),
    ((70, 46), "50", (50, 33)),
    ((70, 46), "x50", (76, 50)),
    ((70, 46), "50x50^", (76, 50)),
    ((70, 46), "50x50>", (50, 33)),
    ((70, 46), "200x200<", (200, 131)),
    ((70, 46), "50%", (35, 23)),
    ((70, 46), "33.3%", (23, 15)),
    ((70, 46), "30%x70%", (21, 32)),
    ((70, 46), "1000@", (39, 26)),
    ((70, 46), "100@", (12, 8)),
    ((70, 46), "50x", (50, 33)),
    ((70, 46), "13x17", (13, 9)),
    ((70, 46), "200x200", (200, 131)),
    ((70, 46), "5x5", (5, 3)),
    ((100, 33), "50x50", (50, 17)),
    ((100, 33), "x50", (152, 50)),
    ((100, 33), "50x50^", (152, 50)),
    ((100, 33), "200x200<", (200, 66)),
    ((100, 33), "50%", (50, 17)),
    ((100, 33), "33.3%", (33, 11)),
    ((100, 33), "30%x70%", (30, 23)),
    ((100, 33), "1000@", (55, 18)),
    ((100, 33), "100@", (17, 6)),
    ((100, 33), "13x17", (13, 4)),
    ((100, 33), "5x5", (5, 2)),
    ((33, 100), "50x50", (17, 50)),
    ((33, 100), "50", (50, 152)),
    ((33, 100), "x50", (17, 50)),
    ((33, 100), "50x50^", (50, 152)),
    ((33, 100), "30%x70%", (10, 70)),
    ((33, 100), "1000@", (18, 55)),
    ((33, 100), "13x17", (6, 17)),
    ((7, 3), "50x50", (50, 21)),
    ((7, 3), "x50", (117, 50)),
    ((7, 3), "50x50>", (7, 3)),
    ((7, 3), "200x200<", (200, 86)),
    ((7, 3), "50%", (4, 2)),
    ((7, 3), "33.3%", (2, 1)),
    ((7, 3), "30%x70%", (2, 2)),
    ((7, 3), "1000@", (48, 21)),
    ((7, 3), "100@", (15, 7)),
    ((1000, 1), "50x50", (50, 1)),
    ((1000, 1), "x50", (50000, 50)),
    ((1000, 1), "200x200<", (1000, 1)),
    ((1000, 1), "50%", (500, 1)),
    ((1000, 1), "1000@", (1000, 1)),
    ((640, 480), "50x50", (50, 38)),
    ((640, 480), "x50", (67, 50)),
    ((640, 480), "200x200<", (640, 480)),
    ((640, 480), "33.3%", (213, 160)),
    ((640, 480), "30%x70%", (192, 336)),
    ((640, 480), "1000@", (37, 27)),
    ((640, 480), "100@", (12, 9)),
    ((3, 7), "50", (50, 117)),
    ((3, 7), "33.3%", (1, 2)),
    ((3, 7), "30%x70%", (1, 5)),
    ((3, 7), "13x17", (7, 17)),
    // Conditions.
    ((70, 46), "50x50<", (70, 46)),
    ((70, 46), "100x30>", (46, 30)),
    ((70, 46), "100x30<", (70, 46)),
    ((70, 46), "60x60>", (60, 39)),
    ((70, 46), "80x40>", (61, 40)),
    ((70, 46), "100x100>", (70, 46)),
    ((70, 46), "70x46<", (70, 46)),
    ((70, 46), "70x46>", (70, 46)),
    ((70, 46), "50x50!", (50, 50)),
    ((70, 46), "50x50^>", (70, 46)),
    ((70, 46), "200x200^<", (304, 200)),
    ((70, 46), "150%x50", (105, 23)),
    ((70, 46), "x25%", (70, 12)),
    ((70, 46), "100000@", (390, 256)),
    ((70, 46), "3220@>", (70, 46)),
    ((70, 46), "5000@>", (70, 46)),
    ((70, 46), "5000@<", (87, 57)),
    ((70, 46), "50x50!>", (50, 46)),
    ((100, 33), "100x30>", (91, 30)),
    ((100, 33), "80x40>", (80, 26)),
    ((100, 33), "70x46>", (70, 23)),
    ((100, 33), "200x200^<", (606, 200)),
    ((100, 33), "150%x50", (150, 17)),
    ((100, 33), "x25%", (100, 8)),
    ((100, 33), "3220@>", (99, 33)),
    ((100, 33), "5000@<", (123, 41)),
    ((100, 33), "50x50!>", (50, 33)),
    // Single-sided and fractional requests, percentages under a condition.
    ((70, 46), "50!", (50, 46)),
    ((70, 46), "x50!", (70, 50)),
    ((70, 46), "50^", (76, 50)),
    ((70, 46), "x50^", (76, 50)),
    ((70, 46), "50%!", (35, 23)),
    ((70, 46), "200%>", (140, 92)),
    ((70, 46), "50%<", (35, 23)),
    ((70, 46), "40x60^", (91, 60)),
    ((70, 46), "40x60", (40, 26)),
    ((70, 46), "60x40^", (61, 40)),
    ((70, 46), "100x100^", (152, 100)),
    ((70, 46), "10.4x10.6!", (10, 11)),
    ((70, 46), "10.5x10.5!", (11, 11)),
    ((70, 46), "99.5%", (70, 46)),
    ((70, 46), "50.7%", (35, 23)),
    ((70, 46), "1.5%", (1, 1)),
    ((70, 46), "45x45^", (68, 45)),
    ((70, 46), "71x46^", (71, 47)),
    ((70, 46), "70x47^", (72, 47)),
    ((33, 100), "50!", (50, 100)),
    ((33, 100), "x50!", (33, 50)),
    ((33, 100), "50^", (50, 152)),
    ((33, 100), "x50^", (50, 152)),
    ((33, 100), "40x60^", (40, 121)),
    ((33, 100), "50.7%", (17, 51)),
    ((33, 100), "71x46^", (71, 215)),
];

#[test]
fn extents_follow_the_measured_rules() {
    for &((w, h), text, want) in EXTENTS {
        let g = ResizeGeometry::parse(text).unwrap_or_else(|| panic!("{text}"));
        assert_eq!(g.resolve(w, h), want, "{w}x{h} with {text}");
    }
}

#[test]
fn builders_agree_with_the_text_form_and_dimensions_never_reach_zero() {
    let same = |a: ResizeGeometry, text: &str| {
        let b = ResizeGeometry::parse(text).unwrap();
        for (w, h) in [(70, 46), (33, 100), (1000, 1), (7, 3)] {
            assert_eq!(a.resolve(w, h), b.resolve(w, h), "{text} on {w}x{h}");
        }
    };
    same(ResizeGeometry::fit(50, 40), "50x40");
    same(ResizeGeometry::fill(50, 40), "50x40^");
    same(ResizeGeometry::exact(50, 40), "50x40!");
    same(ResizeGeometry::width(50), "50");
    same(ResizeGeometry::height(50), "x50");
    same(ResizeGeometry::percent(30.0, 70.0), "30%x70%");
    same(ResizeGeometry::area(1000.0), "1000@");
    same(
        ResizeGeometry::fit(50, 40).with_condition(ResizeCondition::ShrinkOnly),
        "50x40>",
    );
    same(
        ResizeGeometry::fit(500, 400)
            .with_mode(FitMode::Fill)
            .with_condition(ResizeCondition::EnlargeOnly),
        "500x400^<",
    );
    assert_eq!(ResizeGeometry::fit(5, 5).mode(), FitMode::Fit);
    assert_eq!(
        ResizeGeometry::fit(5, 5).condition(),
        ResizeCondition::Always
    );
    // A dimension that rounds to nothing is one pixel.
    assert_eq!(
        ResizeGeometry::parse("33.3%").unwrap().resolve(1000, 1),
        (333, 1)
    );
    assert_eq!(ResizeGeometry::area(100.0).resolve(1000, 1), (316, 1));
    assert_eq!(ResizeGeometry::percent(0.0, 0.0).resolve(9, 9), (1, 1));
    for bad in ["", "x", "abc", "0x0", "50x-3", "1e9", "5x5x5", "%"] {
        assert!(ResizeGeometry::parse(bad).is_none(), "{bad:?}");
    }
    assert_eq!(
        Resize::for_geometry(&ResizeGeometry::fit(50, 50), 70, 46).target(),
        (50, 33)
    );
    let t = Thumbnail::for_geometry(&ResizeGeometry::fill(50, 50), 70, 46);
    assert_eq!((t.width, t.height), (76, 50));
    let a = AdaptiveResize::for_geometry(&ResizeGeometry::percent(50.0, 50.0), 70, 46);
    assert_eq!((a.width, a.height), (35, 23));
}

fn params(format: PixelFormat, width: u32, height: u32) -> VideoStreamParams {
    VideoStreamParams {
        format,
        width,
        height,
    }
}

/// A deterministic noisy picture of `bytes` bytes per row position.
fn noise(w: u32, h: u32, bytes: usize, seed: u32) -> VideoFrame {
    let mut s = seed;
    let data = (0..w as usize * h as usize * bytes)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 24) as u8
        })
        .collect();
    VideoFrame {
        pts: Some(7),
        planes: vec![VideoPlane {
            stride: w as usize * bytes,
            data,
        }],
    }
}

/// The largest difference between two planes of little-endian samples
/// of `bytes` bytes (binary32 when 4), in codes (float: in value).
fn worst(a: &[u8], b: &[u8], bytes: usize) -> f64 {
    assert_eq!(a.len(), b.len());
    let value = |c: &[u8]| -> f64 {
        match bytes {
            1 => c[0] as f64,
            2 => u16::from_le_bytes([c[0], c[1]]) as f64,
            _ => f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64,
        }
    };
    a.chunks_exact(bytes)
        .zip(b.chunks_exact(bytes))
        .map(|(x, y)| (value(x) - value(y)).abs())
        .fold(0.0, f64::max)
}

/// A float picture of `ch` channels in `[0, 1)`.
fn float_noise(w: u32, h: u32, ch: usize, seed: u32) -> VideoFrame {
    let mut s = seed;
    let data = (0..w as usize * h as usize * ch)
        .flat_map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((s >> 8) as f32 / 16_777_216.0).to_le_bytes()
        })
        .collect();
    VideoFrame {
        pts: Some(7),
        planes: vec![VideoPlane {
            stride: w as usize * ch * 4,
            data,
        }],
    }
}

/// The three stages of the thumbnail, each from the public pieces. The
/// stages hand each other unrounded samples, so the composition through
/// the public filters is exact on float storage and within one code on
/// integer storage (where the public pieces round between stages).
#[test]
fn thumbnail_stages_by_reduction_factor() {
    for (fmt, sample_bytes, ch, tol) in [
        (PixelFormat::GrayF32Le, 4usize, 1usize, 2e-6),
        (PixelFormat::RgbF32Le, 4, 3, 2e-6),
        (PixelFormat::Rgb24, 1, 3, 1.0),
        (PixelFormat::Rgb48Le, 2, 3, 1.0),
        (PixelFormat::Gray16Le, 2, 1, 1.0),
    ] {
        let (sw, sh) = (120u32, 90u32);
        let src = if sample_bytes == 4 {
            float_noise(sw, sh, ch, 5)
        } else {
            noise(sw, sh, sample_bytes * ch, 5)
        };
        let p = params(fmt, sw, sh);
        let sharp = |f: &VideoFrame, p: VideoStreamParams, w: u32, h: u32| {
            Resize::new(w, h)
                .with_filter(ResampleFilter::LanczosSharp)
                .apply(f, p)
                .unwrap()
        };
        let boxed = |f: &VideoFrame, p: VideoStreamParams, w: u32, h: u32| {
            Resize::new(w, h)
                .with_filter(ResampleFilter::Box)
                .apply(f, p)
                .unwrap()
        };
        // Below 3 : 1 on either axis, and on enlargement: one pass.
        for (w, h) in [(41u32, 31u32), (200, 150), (20, 31), (41, 10), (120, 90)] {
            let got = Thumbnail::new(w, h).apply(&src, p).unwrap();
            assert_eq!(
                got.planes[0].data,
                sharp(&src, p, w, h).planes[0].data,
                "{fmt:?} {w}x{h}"
            );
            assert_eq!(got.pts, Some(7));
        }
        // 3 : 1 up to 5 : 1 on the smaller factor: box to twice the target.
        for (w, h) in [(40u32, 30u32), (25, 19), (12, 30), (40, 5)] {
            let mid = boxed(&src, p, 2 * w, 2 * h);
            let want = sharp(&mid, params(fmt, 2 * w, 2 * h), w, h);
            let got = Thumbnail::new(w, h).apply(&src, p).unwrap();
            let d = worst(&got.planes[0].data, &want.planes[0].data, sample_bytes);
            assert!(d <= tol, "{fmt:?} {w}x{h}: off by {d}");
        }
        // From 5 : 1: point-sample to four times the target first.
        for (w, h) in [(24u32, 18u32), (7, 5), (1, 1), (10, 18)] {
            let s = Sample::new(4 * w, 4 * h).apply(&src, p).unwrap();
            let mid = boxed(&s, params(fmt, 4 * w, 4 * h), 2 * w, 2 * h);
            let want = sharp(&mid, params(fmt, 2 * w, 2 * h), w, h);
            let got = Thumbnail::new(w, h).apply(&src, p).unwrap();
            let d = worst(&got.planes[0].data, &want.planes[0].data, sample_bytes);
            assert!(d <= tol, "{fmt:?} {w}x{h}: off by {d}");
        }
    }
}

/// A 3 : 2 box reduction puts every third source centre exactly on a
/// box edge: the runs must be disjoint (pixels 0–1, then 2, then 3–4 …).
#[test]
fn box_filter_splits_shared_edge_pixels_into_disjoint_runs() {
    let data: Vec<u8> = (0..12).flat_map(|i| (i as f32).to_le_bytes()).collect();
    let src = VideoFrame {
        pts: None,
        planes: vec![VideoPlane { stride: 48, data }],
    };
    let run = |n: u32| -> Vec<f32> {
        Resize::new(n, 1)
            .with_filter(ResampleFilter::Box)
            .apply(&src, params(PixelFormat::GrayF32Le, 12, 1))
            .unwrap()
            .planes[0]
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    };
    // Measured: `magick … -filter Box -resize 8x1!` on the ramp 0..12.
    assert_eq!(run(8), [0.5, 2.0, 3.5, 5.0, 6.5, 8.0, 9.5, 11.0]);
    assert_eq!(run(6), [0.5, 2.5, 4.5, 6.5, 8.5, 10.5]);
    assert_eq!(run(4), [1.0, 4.0, 7.0, 10.0]);
}

#[test]
fn thumbnail_keeps_constants_on_planar_and_float_layouts() {
    // Yuv420P: three planes, each constant.
    let (w, h) = (64u32, 48u32);
    let yuv = VideoFrame {
        pts: None,
        planes: vec![
            VideoPlane {
                stride: 64,
                data: vec![90; 64 * 48],
            },
            VideoPlane {
                stride: 32,
                data: vec![40; 32 * 24],
            },
            VideoPlane {
                stride: 32,
                data: vec![200; 32 * 24],
            },
        ],
    };
    for (tw, th) in [(7u32, 5u32), (16, 12), (30, 30), (100, 100)] {
        let out = Thumbnail::new(tw, th)
            .apply(&yuv, params(PixelFormat::Yuv420P, w, h))
            .unwrap();
        assert_eq!(out.planes.len(), 3);
        assert_eq!(out.planes[0].data.len(), (tw * th) as usize);
        assert!(out.planes[0].data.iter().all(|&v| v == 90));
        assert!(out.planes[1].data.iter().all(|&v| v == 40));
        assert!(out.planes[2].data.iter().all(|&v| v == 200));
    }
    // Float: a value above 1 survives.
    let data: Vec<u8> = (0..40 * 40).flat_map(|_| 3.5f32.to_le_bytes()).collect();
    let f = VideoFrame {
        pts: None,
        planes: vec![VideoPlane { stride: 160, data }],
    };
    let out = Thumbnail::new(6, 6)
        .apply(&f, params(PixelFormat::GrayF32Le, 40, 40))
        .unwrap();
    for c in out.planes[0].data.as_chunks::<4>().0 {
        assert!((f32::from_le_bytes(*c) - 3.5).abs() < 1e-5);
    }
}

fn grey_f32(w: u32, values: &[f32]) -> VideoFrame {
    VideoFrame {
        pts: None,
        planes: vec![VideoPlane {
            stride: w as usize * 4,
            data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        }],
    }
}

fn f32s(f: &VideoFrame) -> Vec<f32> {
    f.planes[0]
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// The adaptive resize splits each 2 × 2 cell into two triangles along
/// the diagonal with the smaller intensity step. Both tables are what
/// `magick -size 2x2 … gray:q.f32 -adaptive-resize 8x8!` returned.
#[test]
fn adaptive_resize_interpolates_on_the_triangle_mesh() {
    let p = params(PixelFormat::GrayF32Le, 2, 2);
    // Equal diagonals: split along top-right – bottom-left.
    let out = AdaptiveResize::new(8, 8)
        .apply(&grey_f32(2, &[0.0, 1.0, 1.0, 0.0]), p)
        .unwrap();
    #[rustfmt::skip]
    let want: [f32; 64] = [
        0.000, 0.000, 0.125, 0.375, 0.625, 0.875, 1.000, 1.000,
        0.000, 0.000, 0.125, 0.375, 0.625, 0.875, 1.000, 1.000,
        0.125, 0.125, 0.250, 0.500, 0.750, 1.000, 0.875, 0.875,
        0.375, 0.375, 0.500, 0.750, 1.000, 0.750, 0.625, 0.625,
        0.625, 0.625, 0.750, 1.000, 0.750, 0.500, 0.375, 0.375,
        0.875, 0.875, 1.000, 0.750, 0.500, 0.250, 0.125, 0.125,
        1.000, 1.000, 0.875, 0.625, 0.375, 0.125, 0.000, 0.000,
        1.000, 1.000, 0.875, 0.625, 0.375, 0.125, 0.000, 0.000,
    ];
    for (i, (g, w)) in f32s(&out).iter().zip(&want).enumerate() {
        assert!((g - w).abs() < 1e-6, "cell {i}: {g} vs {w}");
    }
    let out = AdaptiveResize::new(8, 8)
        .apply(&grey_f32(2, &[0.0, 1.0, 1.0, 0.2]), p)
        .unwrap();
    #[rustfmt::skip]
    let want: [f32; 64] = [
        0.000, 0.000, 0.125, 0.375, 0.625, 0.875, 1.000, 1.000,
        0.000, 0.000, 0.125, 0.375, 0.625, 0.875, 1.000, 1.000,
        0.125, 0.125, 0.250, 0.500, 0.750, 1.000, 0.900, 0.900,
        0.375, 0.375, 0.500, 0.750, 1.000, 0.800, 0.700, 0.700,
        0.625, 0.625, 0.750, 1.000, 0.800, 0.600, 0.500, 0.500,
        0.875, 0.875, 1.000, 0.800, 0.600, 0.400, 0.300, 0.300,
        1.000, 1.000, 0.900, 0.700, 0.500, 0.300, 0.200, 0.200,
        1.000, 1.000, 0.900, 0.700, 0.500, 0.300, 0.200, 0.200,
    ];
    for (i, (g, w)) in f32s(&out).iter().zip(&want).enumerate() {
        assert!((g - w).abs() < 1e-6, "cell {i}: {g} vs {w}");
    }
    // The other diagonal: a bright ridge from top-left to bottom-right
    // stays a ridge (the bilinear blend would dip to 0.5 at the centre).
    let out = AdaptiveResize::new(8, 8)
        .apply(&grey_f32(2, &[1.0, 0.0, 0.2, 1.0]), p)
        .unwrap();
    let v = f32s(&out);
    for k in 1..7 {
        assert!(
            (v[k * 8 + k] - 1.0).abs() < 1e-6,
            "ridge at {k}: {}",
            v[k * 8 + k]
        );
    }
}

/// One row is plain linear interpolation at the output pixel's centre,
/// with no footprint widening on reduction; constants and coverage
/// weighting hold at every depth.
#[test]
fn adaptive_resize_reads_at_pixel_centres_and_weights_colour_by_coverage() {
    let (sw, dw) = (65u32, 100u32);
    let data: Vec<u8> = (0..sw)
        .flat_map(|x| ((x * x * 13) as u16).to_le_bytes())
        .collect();
    let src = VideoFrame {
        pts: None,
        planes: vec![VideoPlane {
            stride: sw as usize * 2,
            data,
        }],
    };
    let p = params(PixelFormat::Gray16Le, sw, 1);
    let out = AdaptiveResize::new(dw, 1).apply(&src, p).unwrap();
    let v = |i: i64| (i.clamp(0, sw as i64 - 1).pow(2) * 13) as f64;
    for (k, c) in out.planes[0].data.as_chunks::<2>().0.iter().enumerate() {
        let pos = (k as f64 + 0.5) * sw as f64 / dw as f64 - 0.5;
        let i = pos.floor();
        let t = pos - i;
        let want = v(i as i64) * (1.0 - t) + v(i as i64 + 1) * t;
        let got = u16::from_le_bytes(*c) as f64;
        assert!((got - want).abs() <= 1.0, "sample {k}: {got} vs {want}");
    }
    // 65 → 23 puts a read exactly on pixel 32: an impulse there comes
    // through whole; 65 → 32 reads between pixels 31/32 … and loses it
    // to half height (nothing is averaged in from further away).
    let mut imp = vec![0u8; 65 * 2];
    imp[64..66].copy_from_slice(&65535u16.to_le_bytes());
    let imp = VideoFrame {
        pts: None,
        planes: vec![VideoPlane {
            stride: 130,
            data: imp,
        }],
    };
    let peak = |n: u32| {
        AdaptiveResize::new(n, 1).apply(&imp, p).unwrap().planes[0]
            .data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .max()
            .unwrap()
    };
    assert_eq!(peak(23), 65535);
    // Constants stay constant on 8-bit, 16-bit and float layouts.
    for (fmt, px) in [
        (PixelFormat::Rgb24, vec![10u8, 200, 77]),
        (PixelFormat::Rgba, vec![10, 200, 77, 255]),
        (PixelFormat::Gray8, vec![131]),
        (PixelFormat::Rgb48Le, vec![1, 2, 3, 4, 5, 6]),
        (PixelFormat::Rgba64Le, vec![1, 2, 3, 4, 5, 6, 255, 255]),
        (PixelFormat::Gray16Le, vec![0x34, 0x12]),
    ] {
        let f = VideoFrame {
            pts: None,
            planes: vec![VideoPlane {
                stride: 9 * px.len(),
                data: px.repeat(9 * 7),
            }],
        };
        for (w, h) in [(4u32, 3u32), (20, 31), (9, 7)] {
            let out = AdaptiveResize::new(w, h)
                .apply(&f, params(fmt, 9, 7))
                .unwrap();
            assert_eq!(out.planes[0].data, px.repeat((w * h) as usize), "{fmt:?}");
        }
    }
    // A transparent pixel's colour does not leak into its neighbour.
    let rgba: Vec<u8> = [[255u8, 0, 0, 0], [0, 0, 255, 255]].concat();
    let f = VideoFrame {
        pts: None,
        planes: vec![VideoPlane {
            stride: 8,
            data: rgba,
        }],
    };
    let out = AdaptiveResize::new(8, 1)
        .apply(&f, params(PixelFormat::Rgba, 2, 1))
        .unwrap();
    for px in out.planes[0].data.as_chunks::<4>().0 {
        if px[3] > 0 {
            assert_eq!(&px[..3], &[0, 0, 255], "colour under alpha {}", px[3]);
        }
    }
}

#[test]
fn sample_offset_selects_the_pixel_inside_each_block() {
    // 10 → 5 on a ramp: offset 0 keeps the first of each pair (the tie
    // on the boundary goes down), offset 1 the last.
    let ramp: Vec<u8> = (0..10u8).map(|v| v * 10).collect();
    let src = VideoFrame {
        pts: None,
        planes: vec![VideoPlane {
            stride: 10,
            data: ramp,
        }],
    };
    let p = params(PixelFormat::Gray8, 10, 1);
    let run = |n: u32, o: f32| {
        Sample::new(n, 1)
            .with_offset(o, o)
            .apply(&src, p)
            .unwrap()
            .planes[0]
            .data
            .clone()
    };
    // Rows measured with `magick g10.png -define sample:offset=N -sample Dx1!`.
    assert_eq!(run(3, 0.5), [10, 40, 80]);
    assert_eq!(run(3, 0.25), [0, 40, 70]);
    assert_eq!(run(3, 0.75), [20, 50, 90]);
    assert_eq!(run(3, 0.0), [0, 30, 60]);
    assert_eq!(run(3, 1.0), [30, 60, 90]);
    assert_eq!(run(5, 0.5), [0, 20, 40, 60, 80]);
    assert_eq!(run(5, 1.0), [10, 30, 50, 70, 90]);
    assert_eq!(run(5, 0.0), [0, 10, 30, 50, 70]);
    assert_eq!(run(7, 0.5), [0, 20, 30, 40, 60, 70, 90]);
    assert_eq!(run(1, 0.5), [40]);
    assert_eq!(
        Sample::new(4, 4).apply(&src, p).unwrap().planes[0]
            .data
            .len(),
        16
    );
}

/// Every resizing operation gives the same bytes at every thread
/// budget, on opaque, translucent (with vacant pixels), deep, float and
/// planar pictures, in both directions of scale.
#[test]
fn every_resize_operation_is_identical_at_every_thread_budget() {
    use oxideav_core::ExecutionContext;
    use oxideav_image_filter::{Interpolation, Scale, with_execution_context};
    let (w, h) = (67u32, 53u32);
    let mut pictures: Vec<(PixelFormat, VideoFrame)> = vec![
        (PixelFormat::Rgb24, noise(w, h, 3, 1)),
        (PixelFormat::Rgb48Le, noise(w, h, 6, 2)),
        (PixelFormat::RgbaF32Le, float_noise(w, h, 4, 3)),
        (PixelFormat::Gray16Le, noise(w, h, 2, 4)),
    ];
    // Translucent with fully transparent pixels.
    let mut rgba = noise(w, h, 4, 5);
    for (i, px) in rgba.planes[0]
        .data
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .enumerate()
    {
        if i % 7 < 3 {
            px[3] = 0;
        }
    }
    pictures.push((PixelFormat::Rgba, rgba));
    // Planar 4:2:0.
    let (cw, chh) = (w.div_ceil(2), h.div_ceil(2));
    let mut yuv = noise(w, h, 1, 6);
    yuv.planes.push(noise(cw, chh, 1, 7).planes.remove(0));
    yuv.planes.push(noise(cw, chh, 1, 8).planes.remove(0));
    pictures.push((PixelFormat::Yuv420P, yuv));

    type Make = fn(u32, u32) -> Box<dyn ImageFilter>;
    let filters: [(&str, Make); 9] = [
        ("lanczos", |w, h| {
            Box::new(Resize::new(w, h).with_filter(ResampleFilter::Lanczos))
        }),
        ("area", |w, h| {
            Box::new(Resize::new(w, h).with_interpolation(Interpolation::Area))
        }),
        ("bicubic", |w, h| {
            Box::new(Resize::new(w, h).with_interpolation(Interpolation::Bicubic))
        }),
        ("bilinear", |w, h| {
            Box::new(Resize::new(w, h).with_interpolation(Interpolation::Bilinear))
        }),
        ("nearest", |w, h| {
            Box::new(Resize::new(w, h).with_interpolation(Interpolation::Nearest))
        }),
        ("thumbnail", |w, h| Box::new(Thumbnail::new(w, h))),
        ("scale", |w, h| Box::new(Scale::new(w, h))),
        ("sample", |w, h| Box::new(Sample::new(w, h))),
        ("adaptive", |w, h| Box::new(AdaptiveResize::new(w, h))),
    ];
    for (fmt, frame) in &pictures {
        for (name, make) in &filters {
            // 13 : 1 / 5 : 1 (every thumbnail stage), 3.5 : 1, mixed, enlarged.
            for (tw, th) in [(5u32, 4u32), (13, 10), (19, 15), (40, 90), (150, 101)] {
                let filter = make(tw, th);
                let p = params(*fmt, w, h);
                if !filter.accepted_pixel_formats().contains(fmt) {
                    continue;
                }
                let serial = filter.apply(frame, p).unwrap();
                for threads in [2usize, 3, 8] {
                    let ctx = ExecutionContext::with_threads(threads);
                    let par = with_execution_context(&ctx, || filter.apply(frame, p)).unwrap();
                    for (a, b) in serial.planes.iter().zip(&par.planes) {
                        assert_eq!(
                            a.data, b.data,
                            "{name} {fmt:?} to {tw}x{th} at {threads} threads"
                        );
                    }
                }
            }
        }
    }
}

/// The box average is exact in both directions and takes planar and
/// deep layouts in their own storage.
#[test]
fn scale_is_the_exact_box_average_at_every_depth() {
    use oxideav_image_filter::Scale;
    // 4 → 9 enlargement of a 16-bit ramp: output k covers [4k/9, 4(k+1)/9).
    let src: Vec<u16> = vec![1000, 5000, 20000, 65535];
    let frame = VideoFrame {
        pts: None,
        planes: vec![VideoPlane {
            stride: 8,
            data: src.iter().flat_map(|v| v.to_le_bytes()).collect(),
        }],
    };
    let out = Scale::new(9, 1)
        .apply(&frame, params(PixelFormat::Gray16Le, 4, 1))
        .unwrap();
    for (k, c) in out.planes[0].data.as_chunks::<2>().0.iter().enumerate() {
        let (a, b) = (k as f64 * 4.0 / 9.0, (k as f64 + 1.0) * 4.0 / 9.0);
        let mut want = 0.0;
        for (i, &v) in src.iter().enumerate() {
            let share = (b.min(i as f64 + 1.0) - a.max(i as f64)).max(0.0);
            want += share * v as f64;
        }
        want /= b - a;
        let got = u16::from_le_bytes(*c) as f64;
        assert!((got - want).abs() <= 0.51, "sample {k}: {got} vs {want}");
    }
    // 3 : 1 reduction of planar 4:2:0: every plane the mean of its blocks.
    let luma: Vec<u8> = (0..12 * 6).map(|i| (i * 3 % 251) as u8).collect();
    let chroma: Vec<u8> = (0..6 * 3).map(|i| (i * 13 % 251) as u8).collect();
    let yuv = VideoFrame {
        pts: None,
        planes: vec![
            VideoPlane {
                stride: 12,
                data: luma.clone(),
            },
            VideoPlane {
                stride: 6,
                data: chroma.clone(),
            },
            VideoPlane {
                stride: 6,
                data: chroma.clone(),
            },
        ],
    };
    let out = Scale::new(4, 2)
        .apply(&yuv, params(PixelFormat::Yuv420P, 12, 6))
        .unwrap();
    assert_eq!(out.planes[0].data.len(), 8);
    assert_eq!(out.planes[1].data.len(), 2);
    for y in 0..2 {
        for x in 0..4 {
            let mut sum = 0u32;
            for j in 0..3 {
                for i in 0..3 {
                    sum += luma[(y * 3 + j) * 12 + x * 3 + i] as u32;
                }
            }
            let want = (sum as f64 / 9.0).round();
            let got = out.planes[0].data[y * 4 + x] as f64;
            assert!((got - want).abs() <= 1.0, "luma {x},{y}: {got} vs {want}");
        }
    }
    // A float value above 1 is kept; a constant stays constant.
    let hdr: Vec<u8> = (0..7 * 5).flat_map(|_| 4.25f32.to_le_bytes()).collect();
    let f = VideoFrame {
        pts: None,
        planes: vec![VideoPlane {
            stride: 28,
            data: hdr,
        }],
    };
    for (tw, th) in [(3u32, 2u32), (16, 11)] {
        let out = Scale::new(tw, th)
            .apply(&f, params(PixelFormat::GrayF32Le, 7, 5))
            .unwrap();
        for c in out.planes[0].data.as_chunks::<4>().0 {
            assert!((f32::from_le_bytes(*c) - 4.25).abs() < 2e-6);
        }
    }
}
