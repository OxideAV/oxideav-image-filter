//! Resize kernels against `magick` (ImageMagick 7.1.2 Q16-HDRI).
//!
//! Two layers of evidence:
//!
//! 1. `tests/fixtures/magick_impulse.txt` holds magick's own response to
//!    a one-pixel impulse — a 65×1 picture enlarged to 520×1 (the kernel
//!    sampled every eighth of a pixel), the same impulse at pixel 0 (the
//!    edge rule), and a 65→23 shrink (the widening rule; the ratio puts no source centre exactly on a box edge, where magick's own rounding decides) — for every
//!    filter and for the expert defines (`blur`, `lobes`, `support`,
//!    `window`, `sigma`, `b` / `c`, the Kaiser `alpha`). The crate's
//!    resampler on the same picture must reproduce every sample to
//!    within `2e-5` (binary32 arithmetic against magick's doubles).
//! 2. When `magick` is on the path, the built-in `rose:` picture is
//!    resized live (shrunk and enlarged, 8-bit and 16-bit) with every
//!    filter and compared at PSNR ≥ 45 dB — the acceptance line of
//!    issue #10. Without the binary that layer is reported as skipped.

use std::process::Command;

use oxideav_core::{PixelFormat, VideoFrame, VideoPlane};
use oxideav_image_filter::{
    AdaptiveResize, FilterOptions, ImageFilter, Interpolation, ResampleFilter, Resize, Thumbnail,
    VideoStreamParams,
};

fn params(fmt: PixelFormat, w: u32, h: u32) -> VideoStreamParams {
    VideoStreamParams {
        format: fmt,
        width: w,
        height: h,
    }
}

/// A `n × 1` GrayF32Le impulse picture (white at `pos`).
fn impulse(n: u32, pos: u32) -> VideoFrame {
    let mut data = Vec::with_capacity(n as usize * 4);
    for x in 0..n {
        data.extend_from_slice(&(if x == pos { 1.0f32 } else { 0.0 }).to_le_bytes());
    }
    VideoFrame {
        pts: None,
        planes: vec![VideoPlane {
            stride: n as usize * 4,
            data,
        }],
    }
}

fn floats(f: &VideoFrame) -> Vec<f32> {
    f.planes[0]
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// Parse `filter:key=value|filter:key2=value2` into options.
fn options_from_defines(defs: &str) -> FilterOptions {
    let mut opts = FilterOptions::new();
    if defs == "-" {
        return opts;
    }
    for d in defs.split('|') {
        let d = d.strip_prefix("filter:").unwrap_or(d);
        let (k, v) = d.split_once('=').expect("define");
        opts = match k {
            "blur" => opts.with_blur(v.parse().unwrap()),
            "lobes" => opts.with_lobes(v.parse().unwrap()),
            "support" => opts.with_support(v.parse().unwrap()),
            "window" => opts.with_window(ResampleFilter::from_name(v).unwrap()),
            "sigma" => opts.with_sigma(v.parse().unwrap()),
            "b" => opts.with_b(v.parse().unwrap()),
            "c" => opts.with_c(v.parse().unwrap()),
            // magick's `filter:alpha` is the Kaiser β.
            "alpha" | "beta" => opts.with_kaiser_beta(v.parse().unwrap()),
            other => panic!("unknown define {other}"),
        };
    }
    opts
}

#[test]
fn every_filter_reproduces_magicks_impulse_response() {
    let fixture = include_str!("fixtures/magick_impulse.txt");
    let mut cases = 0usize;
    let mut worst = (0f32, String::new());
    let mut seen = std::collections::HashSet::new();
    for line in fixture
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
    {
        let mut it = line.split(' ');
        let name = it.next().unwrap();
        let defs = it.next().unwrap();
        let n: u32 = it.next().unwrap().parse().unwrap();
        let m: u32 = it.next().unwrap().parse().unwrap();
        let pos: u32 = it.next().unwrap().parse().unwrap();
        let i0: usize = it.next().unwrap().parse().unwrap();
        let expected: Vec<f32> = it.map(|v| v.parse().unwrap()).collect();
        let filter = ResampleFilter::from_name(name).unwrap_or_else(|| panic!("{name}"));
        seen.insert(filter);
        let out = Resize::new(m, 1)
            .with_filter(filter)
            .with_filter_options(options_from_defines(defs))
            .apply(&impulse(n, pos), params(PixelFormat::GrayF32Le, n, 1))
            .unwrap();
        let got = floats(&out);
        assert_eq!(got.len(), m as usize);
        // Outside the recorded window the response is zero (an edge
        // tap of the Gaussian excepted, see below).
        for (i, &v) in got.iter().enumerate() {
            if i < i0 || i >= i0 + expected.len() {
                assert!(
                    v.abs() < 5e-4,
                    "{name} {defs} {n}->{m}@{pos}: sample {i} = {v} outside magick's support"
                );
            }
        }
        for (k, &e) in expected.iter().enumerate() {
            let g = got[i0 + k];
            let d = (g - e).abs();
            // A source centre exactly on the support edge is in or out by
            // magick's own double rounding; only the Gaussian has a
            // non-zero weight there (`exp(−8)` at `4σ`), worth < 5e-4 of
            // an output sample. Forgive that case.
            let edge_tap = e.abs() < 5e-4 && g.abs() < 5e-4;
            if d > worst.0 && !edge_tap {
                worst = (d, format!("{name} {defs} {n}->{m}@{pos} sample {}", i0 + k));
            }
            assert!(
                d <= 2e-5 || edge_tap,
                "{name} {defs} {n}->{m}@{pos}: sample {} is {g}, magick says {e}",
                i0 + k
            );
        }
        cases += 1;
    }
    eprintln!(
        "impulse cases: {cases}, worst |Δ| = {:.2e} at {}",
        worst.0, worst.1
    );
    assert!(cases >= 130);
    assert_eq!(
        seen.len(),
        ResampleFilter::ALL.len(),
        "every filter is covered"
    );
}

#[test]
fn filter_names_round_trip_and_aliases_parse() {
    for &f in ResampleFilter::ALL {
        assert_eq!(ResampleFilter::from_name(f.name()), Some(f));
        assert_eq!(ResampleFilter::from_name(&f.name().to_lowercase()), Some(f));
    }
    assert_eq!(
        ResampleFilter::from_name("lanczos-sharp"),
        Some(ResampleFilter::LanczosSharp)
    );
    assert_eq!(
        ResampleFilter::from_name("Hanning"),
        Some(ResampleFilter::Hann)
    );
    assert_eq!(ResampleFilter::from_name("nope"), None);
    assert_eq!(
        Resize::new(3, 3)
            .with_filter(ResampleFilter::Robidoux)
            .interpolation(),
        Interpolation::Filter(ResampleFilter::Robidoux)
    );
}

/// `magick` on the path, or `None` (the live layer is then skipped).
fn magick() -> Option<String> {
    let ok = Command::new("magick").arg("-version").output().ok()?;
    // The reference build only (ImageMagick 7.1 Q16-HDRI): other builds
    // quantise between passes and drift from it.
    let v = String::from_utf8_lossy(&ok.stdout);
    (ok.status.success() && v.contains("ImageMagick 7.1") && v.contains("Q16-HDRI"))
        .then_some("magick".to_string())
}

/// `rose:` as packed RGB at `depth` (8 → Rgb24, 16 → Rgb48Le).
fn rose(bin: &str, depth: u32) -> Vec<u8> {
    Command::new(bin)
        .args([
            "rose:",
            "-depth",
            &depth.to_string(),
            "-endian",
            "LSB",
            "rgb:-",
        ])
        .output()
        .unwrap()
        .stdout
}

fn rose_resized(bin: &str, depth: u32, filter: ResampleFilter, w: u32, h: u32) -> Vec<u8> {
    Command::new(bin)
        .args([
            "rose:",
            "-filter",
            filter.name(),
            "-resize",
            &format!("{w}x{h}!"),
            "-depth",
            &depth.to_string(),
            "-endian",
            "LSB",
            "rgb:-",
        ])
        .output()
        .unwrap()
        .stdout
}

/// PSNR in dB of two packed samples streams of `bits` depth.
fn psnr(a: &[u8], b: &[u8], bits: u32) -> f64 {
    assert_eq!(a.len(), b.len());
    let full = ((1u32 << bits) - 1) as f64;
    let (va, vb): (Vec<f64>, Vec<f64>) = if bits == 8 {
        (
            a.iter().map(|&v| v as f64).collect(),
            b.iter().map(|&v| v as f64).collect(),
        )
    } else {
        (
            a.as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c) as f64)
                .collect(),
            b.as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c) as f64)
                .collect(),
        )
    };
    let mse = va
        .iter()
        .zip(&vb)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        / va.len() as f64;
    if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (full * full / mse).log10()
    }
}

#[test]
fn rose_resized_live_matches_magick_at_45db() {
    let Some(bin) = magick() else {
        eprintln!("magick not on the path: live rose: comparison skipped");
        return;
    };
    let (rw, rh) = (70u32, 46u32);
    let mut report = Vec::new();
    for &(depth, fmt, bits) in &[
        (8u32, PixelFormat::Rgb24, 8u32),
        (16, PixelFormat::Rgb48Le, 16),
    ] {
        let src = rose(&bin, depth);
        assert_eq!(src.len(), (rw * rh * 3) as usize * (depth / 8) as usize);
        let input = VideoFrame {
            pts: None,
            planes: vec![VideoPlane {
                stride: rw as usize * 3 * (depth / 8) as usize,
                data: src,
            }],
        };
        for &filter in ResampleFilter::ALL {
            for &(w, h) in &[(37u32, 23u32), (131, 91), (97, 29)] {
                let want = rose_resized(&bin, depth, filter, w, h);
                let got = Resize::new(w, h)
                    .with_filter(filter)
                    .apply(&input, params(fmt, rw, rh))
                    .unwrap();
                let db = psnr(&got.planes[0].data, &want, bits);
                report.push(format!("{} {depth}-bit {w}x{h}: {db:.1} dB", filter.name()));
                assert!(
                    db >= 45.0,
                    "{} at {depth} bits to {w}x{h}: PSNR {db:.2} dB < 45",
                    filter.name()
                );
            }
        }
    }
    eprintln!("{}", report.join("\n"));
}

/// A 600 × 450 picture with structure at every scale (smooth ramps, a
/// zone plate, hard edges and noise), as packed RGB of `bytes` bytes per
/// sample (little-endian), and with `alpha` a fourth varying channel.
fn test_card(bytes: usize, alpha: bool) -> (u32, u32, Vec<u8>) {
    let (w, h) = (600u32, 450u32);
    let mut out = Vec::with_capacity((w * h) as usize * 4 * bytes);
    let mut s = 12345u32;
    for y in 0..h {
        for x in 0..w {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let n = (s >> 16) as f64 / 65535.0;
            let (fx, fy) = (x as f64 / w as f64, y as f64 / h as f64);
            let r2 = (fx - 0.5).powi(2) + (fy - 0.5).powi(2);
            let zone = 0.5 + 0.5 * (r2 * 900.0).cos();
            let edge = if (x / 37 + y / 23) % 2 == 0 {
                0.85
            } else {
                0.1
            };
            let px = [
                0.6 * zone + 0.4 * fx,
                0.5 * edge + 0.5 * n,
                0.7 * fy + 0.3 * (1.0 - zone),
                0.25 + 0.75 * (0.5 + 0.5 * ((fx * 9.0).sin() * (fy * 7.0).cos())),
            ];
            for &v in &px[..if alpha { 4 } else { 3 }] {
                if bytes == 1 {
                    out.push((v * 255.0).round() as u8);
                } else {
                    out.extend_from_slice(&((v * 65535.0).round() as u16).to_le_bytes());
                }
            }
        }
    }
    (w, h, out)
}

/// Run `magick` on a raw picture file with `ops`, returning raw samples
/// of the same layout and depth.
fn magick_on(
    bin: &str,
    raw: &[u8],
    w: u32,
    h: u32,
    depth: u32,
    alpha: bool,
    ops: &[&str],
) -> Vec<u8> {
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let id = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path =
        std::env::temp_dir().join(format!("oxideav-if-resize-{}-{id}.raw", std::process::id()));
    std::fs::write(&path, raw).unwrap();
    let kind = if alpha { "rgba" } else { "rgb" };
    let mut args: Vec<String> = vec![
        "-size".into(),
        format!("{w}x{h}"),
        "-depth".into(),
        depth.to_string(),
        "-endian".into(),
        "LSB".into(),
        format!("{kind}:{}", path.display()),
    ];
    args.extend(ops.iter().map(|s| s.to_string()));
    args.extend([
        "-depth".into(),
        depth.to_string(),
        "-endian".into(),
        "LSB".into(),
        format!("{kind}:-"),
    ]);
    let out = Command::new(bin).args(&args).output().unwrap();
    let _ = std::fs::remove_file(&path);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

fn frame(data: Vec<u8>, stride: usize) -> VideoFrame {
    VideoFrame {
        pts: None,
        planes: vec![VideoPlane { stride, data }],
    }
}

/// Every named filter on integer and odd ratios, both directions, at 8
/// and 16 bits: the per-kernel figures the README quotes
/// (`IMF_PRINT_TABLE=1` prints the table).
#[test]
fn kernel_matrix_live_per_filter_psnr() {
    let Some(bin) = magick() else {
        eprintln!("magick not on the path: live kernel matrix skipped");
        return;
    };
    // (label, target) from the 600 × 450 card.
    let cases: [(&str, u32, u32); 8] = [
        ("1/2", 300, 225),
        ("1/3", 200, 150),
        ("1/5", 120, 90),
        ("0.37x", 223, 167),
        ("0.7x", 421, 316),
        ("2x", 1200, 900),
        ("3x", 1800, 1350),
        ("1.37x", 823, 617),
    ];
    let print = std::env::var_os("IMF_PRINT_TABLE").is_some();
    let mut table = String::new();
    for &filter in ResampleFilter::ALL {
        let mut row = format!("| `{}` |", filter.name());
        for &(depth, fmt, bytes) in &[
            (8u32, PixelFormat::Rgb24, 1usize),
            (16, PixelFormat::Rgb48Le, 2),
        ] {
            let (w, h, src) = test_card(bytes, false);
            let input = frame(src.clone(), w as usize * 3 * bytes);
            let (mut down, mut up) = (f64::INFINITY, f64::INFINITY);
            for &(label, tw, th) in &cases {
                let geo = format!("{tw}x{th}!");
                let want = magick_on(
                    &bin,
                    &src,
                    w,
                    h,
                    depth,
                    false,
                    &["-filter", filter.name(), "-resize", &geo],
                );
                let got = Resize::new(tw, th)
                    .with_filter(filter)
                    .apply(&input, params(fmt, w, h))
                    .unwrap();
                let db = psnr(&got.planes[0].data, &want, depth);
                assert!(
                    db >= 45.0,
                    "{} {depth}-bit {label}: PSNR {db:.2} dB < 45",
                    filter.name()
                );
                if tw < w {
                    down = down.min(db);
                } else {
                    up = up.min(db);
                }
            }
            let show = |v: f64| {
                if v.is_infinite() {
                    "identical".to_string()
                } else {
                    format!("{v:.1}")
                }
            };
            row += &format!(" {} | {} |", show(down), show(up));
        }
        table += &row;
        table.push('\n');
    }
    if print {
        println!("{table}");
    }
}

/// The staged thumbnail and the adaptive resize against the validator.
#[test]
fn thumbnail_and_adaptive_resize_live() {
    let Some(bin) = magick() else {
        eprintln!("magick not on the path: live thumbnail comparison skipped");
        return;
    };
    for &(depth, bytes) in &[(8u32, 1usize), (16, 2)] {
        for alpha in [false, true] {
            let fmt = match (bytes, alpha) {
                (1, false) => PixelFormat::Rgb24,
                (1, true) => PixelFormat::Rgba,
                (_, false) => PixelFormat::Rgb48Le,
                (_, true) => PixelFormat::Rgba64Le,
            };
            let ch = if alpha { 4 } else { 3 };
            let (w, h, src) = test_card(bytes, alpha);
            let input = frame(src.clone(), w as usize * ch * bytes);
            // Plain (< 3 : 1), box stage (3 … 5 : 1), sample stage (≥ 5 : 1),
            // unequal factors, enlargement.
            for (tw, th) in [
                (250u32, 190u32),
                (200, 150),
                (150, 112),
                (121, 91),
                (120, 90),
                (60, 45),
                (13, 7),
                (100, 150),
                (60, 112),
                (60, 90),
                (900, 700),
            ] {
                let geo = format!("{tw}x{th}!");
                let want = magick_on(&bin, &src, w, h, depth, alpha, &["-thumbnail", &geo]);
                let got = Thumbnail::new(tw, th)
                    .apply(&input, params(fmt, w, h))
                    .unwrap();
                let db = psnr(&got.planes[0].data, &want, depth);
                eprintln!("thumbnail {fmt:?} {geo}: {db:.1} dB");
                assert!(db >= 45.0, "thumbnail {fmt:?} {geo}: {db:.2} dB");
            }
            // With partial alpha the validator divides the interpolated
            // colour by the interpolated alpha without weighting it
            // first (a constant colour comes back scaled by 1 / alpha);
            // the comparison is on opaque pictures.
            if alpha {
                continue;
            }
            for (tw, th) in [
                (300u32, 225u32),
                (223, 167),
                (421, 316),
                (1200, 900),
                (823, 617),
                (77, 500),
            ] {
                let geo = format!("{tw}x{th}!");
                let want = magick_on(&bin, &src, w, h, depth, alpha, &["-adaptive-resize", &geo]);
                let got = AdaptiveResize::new(tw, th)
                    .apply(&input, params(fmt, w, h))
                    .unwrap();
                let db = psnr(&got.planes[0].data, &want, depth);
                eprintln!("adaptive-resize {fmt:?} {geo}: {db:.1} dB");
                assert!(db >= 45.0, "adaptive-resize {fmt:?} {geo}: {db:.2} dB");
            }
        }
    }
}
