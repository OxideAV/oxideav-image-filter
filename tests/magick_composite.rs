//! Composite operators against `magick dst src -compose OP -composite`,
//! live when the binary is on the path, on two 70 × 46 pictures with
//! partial alpha (`rose:` under a vertical alpha ramp; a red–blue
//! gradient under a horizontal alpha ramp). Issue #9's acceptance line:
//! PSNR ≥ 45 dB per operator. Operators whose recipe is documented as
//! approximate are reported, not asserted.

use std::process::Command;

use oxideav_core::{PixelFormat, VideoFrame, VideoPlane};
use oxideav_image_filter::{
    Composite, CompositeOp, Gravity, TwoInputImageFilter, VideoStreamParams,
};

/// `true` for the reference build (ImageMagick 7.1.2 Q16-HDRI).
fn is_reference_build(version: &[u8]) -> bool {
    let v = String::from_utf8_lossy(version);
    // The alpha conventions were measured on 7.1.2 Q16-HDRI (macOS /
    // Linux builds). The Windows build of the same version folds partial
    // alpha into Plus / Screen / LinearBurn / PinLight differently (16-27
    // dB from the others, cause not established), so the live layer is
    // not run there.
    !cfg!(windows) && v.contains("ImageMagick 7.1.2") && v.contains("Q16-HDRI")
}

fn magick() -> bool {
    Command::new("magick")
        .arg("-version")
        .output()
        .map(|o| o.status.success() && is_reference_build(&o.stdout))
        .unwrap_or(false)
}

fn run(args: &[&str]) -> Vec<u8> {
    let out = Command::new("magick").args(args).output().unwrap();
    assert!(
        out.status.success(),
        "magick {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

const W: u32 = 70;
const H: u32 = 46;
const P: VideoStreamParams = VideoStreamParams {
    format: PixelFormat::Rgba,
    width: W,
    height: H,
};

fn frame(rgba: Vec<u8>, w: u32) -> VideoFrame {
    VideoFrame {
        pts: None,
        planes: vec![VideoPlane {
            stride: w as usize * 4,
            data: rgba,
        }],
    }
}

fn run_strings(args: &[String]) -> Vec<u8> {
    let v: Vec<&str> = args.iter().map(String::as_str).collect();
    run(&v)
}

/// `rose:` with a top-to-bottom alpha ramp, written to `path`.
fn make_dst(path: &str) {
    let args: Vec<String> = [
        "rose:",
        "(",
        "-size",
        "70x46",
        "gradient:white-black",
        ")",
        "-alpha",
        "off",
        "-compose",
        "CopyOpacity",
        "-composite",
        "-depth",
        "8",
        path,
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    run_strings(&args);
}

/// A red–blue gradient with a left-to-right alpha ramp, written to `path`.
fn make_src(path: &str) {
    let args: Vec<String> = [
        "-size",
        "70x46",
        "gradient:red-blue",
        "(",
        "-size",
        "70x46",
        "gradient:black-white",
        "-rotate",
        "90",
        ")",
        "-alpha",
        "off",
        "-compose",
        "CopyOpacity",
        "-composite",
        "-depth",
        "8",
        path,
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    run_strings(&args);
}

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mse = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| {
            let d = x as f64 - y as f64;
            d * d
        })
        .sum::<f64>()
        / a.len() as f64;
    if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (255.0 * 255.0 / mse).log10()
    }
}

/// Operators defined here by their own mathematics because the
/// validator build's result is degenerate (see the `composite` module
/// docs): reported, not asserted. Every other operator is held to 45 dB.
const OWN: &[CompositeOp] = &[
    // Mid-grey on mid-grey comes out white in the validator.
    CompositeOp::SoftLight,
    // An empty picture / a fully transparent one in the validator.
    CompositeOp::DarkenIntensity,
    CompositeOp::LightenIntensity,
    // The validator weights the blue difference by a third.
    CompositeOp::Rmse,
    // The validator ignores the threshold and the amount.
    CompositeOp::Threshold,
];

/// Operators with a jump (a wrap or a threshold): where the two inputs
/// sit exactly on it the side taken is rounding noise on both sides, so
/// up to this many pixels (of 3220) may land on the other side.
const JUMPS: &[CompositeOp] = &[
    CompositeOp::HardMix,
    CompositeOp::ModulusAdd,
    CompositeOp::ModulusSubtract,
];
const JUMP_PIXELS: usize = 16;

/// PSNR over the pixels left after dropping at most [`JUMP_PIXELS`]
/// whose worst channel is off by more than a quarter of the range.
fn psnr_off_the_jump(a: &[u8], b: &[u8]) -> f64 {
    let far = |x: &[u8; 4], y: &[u8; 4]| x.iter().zip(y).any(|(&p, &q)| p.abs_diff(q) > 64);
    let (a, b) = (a.as_chunks::<4>().0, b.as_chunks::<4>().0);
    let jumps = a.iter().zip(b).filter(|(x, y)| far(x, y)).count();
    let (mut ka, mut kb) = (Vec::new(), Vec::new());
    for (x, y) in a.iter().zip(b) {
        if jumps > JUMP_PIXELS || !far(x, y) {
            ka.extend_from_slice(x);
            kb.extend_from_slice(y);
        }
    }
    psnr(&ka, &kb)
}

#[test]
fn every_operator_matches_magick_on_partial_alpha_pictures() {
    if !magick() {
        eprintln!("reference magick not on the path: live composite comparison skipped");
        return;
    }
    let dir = std::env::temp_dir();
    let dst_png = dir.join("oxideav_comp_dst.png");
    let src_png = dir.join("oxideav_comp_src.png");
    let (dst_s, src_s) = (dst_png.to_str().unwrap(), src_png.to_str().unwrap());
    make_dst(&format!("PNG32:{dst_s}"));
    make_src(&format!("PNG32:{src_s}"));
    let dst = frame(run(&[dst_s, "-depth", "8", "rgba:-"]), W);
    let src = frame(run(&[src_s, "-depth", "8", "rgba:-"]), W);
    assert_eq!(dst.planes[0].data.len(), (W * H * 4) as usize);

    let mut report = Vec::new();
    let mut failures = Vec::new();
    for &op in CompositeOp::ALL {
        let magick_name = match op {
            CompositeOp::Blend | CompositeOp::Dissolve => continue, // need args, below
            CompositeOp::Mathematics => continue,
            other => other.name(),
        };
        let want = run(&[
            dst_s,
            src_s,
            "-compose",
            magick_name,
            "-composite",
            "-depth",
            "8",
            "rgba:-",
        ]);
        let got = Composite::new(op).apply_two(&src, &dst, P).unwrap();
        let db = if JUMPS.contains(&op) {
            psnr_off_the_jump(&got.planes[0].data, &want)
        } else {
            psnr(&got.planes[0].data, &want)
        };
        report.push(format!("{:16} {db:6.1} dB", op.name()));
        if db < 45.0 && !OWN.contains(&op) {
            failures.push(format!("{} {db:.1} dB", op.name()));
        }
    }
    // Operators with arguments.
    for (op, args, define) in [
        (CompositeOp::Blend, vec![30.0f32], "30"),
        (CompositeOp::Blend, vec![40.0, 80.0], "40x80"),
        (CompositeOp::Dissolve, vec![60.0], "60"),
        (CompositeOp::Dissolve, vec![50.0, 70.0], "50x70"),
        (
            CompositeOp::Mathematics,
            vec![0.5, 0.25, 0.25, 0.1],
            "0.5,0.25,0.25,0.1",
        ),
        (CompositeOp::Modulate, vec![50.0], "50"),
        (CompositeOp::Modulate, vec![150.0, 50.0], "150,50"),
        (CompositeOp::Displace, vec![10.0], "10"),
        (CompositeOp::Displace, vec![10.0, 4.0], "10x4"),
        (CompositeOp::Distort, vec![12.0, 7.0], "12x7"),
        (CompositeOp::Blur, vec![3.0], "3"),
        (CompositeOp::Blur, vec![4.0, 1.5], "4x1.5"),
        (CompositeOp::Blur, vec![5.0, 1.0, 30.0], "5x1+30"),
    ] {
        let want = run(&[
            dst_s,
            src_s,
            "-define",
            &format!("compose:args={define}"),
            "-compose",
            op.name(),
            "-composite",
            "-depth",
            "8",
            "rgba:-",
        ]);
        let got = Composite::new(op)
            .with_args(args)
            .apply_two(&src, &dst, P)
            .unwrap();
        let db = psnr(&got.planes[0].data, &want);
        report.push(format!("{:16} args {define:14} {db:6.1} dB", op.name()));
        if db < 45.0 && !OWN.contains(&op) {
            failures.push(format!("{} args {define}: {db:.1} dB", op.name()));
        }
    }
    // Placement: a smaller overlay by geometry and by gravity.
    let small_png = dir.join("oxideav_comp_small.png");
    let small_s = small_png.to_str().unwrap();
    run(&[
        src_s,
        "-resize",
        "30x20!",
        "-depth",
        "8",
        &format!("PNG32:{small_s}"),
    ]);
    let small = frame(run(&[small_s, "-depth", "8", "rgba:-"]), 30);
    let sp = VideoStreamParams {
        format: PixelFormat::Rgba,
        width: 30,
        height: 20,
    };
    for (geometry, gravity, offset) in [
        ("+10+5", None, (10i64, 5i64)),
        ("-7-3", None, (-7, -3)),
        ("+0+0", Some(("southeast", Gravity::SouthEast)), (0, 0)),
        ("+4+2", Some(("center", Gravity::Centre)), (4, 2)),
    ] {
        let mut args = vec![dst_s, small_s];
        if let Some((g, _)) = gravity {
            args.extend(["-gravity", g]);
        }
        args.extend([
            "-geometry",
            geometry,
            "-compose",
            "Over",
            "-composite",
            "-depth",
            "8",
            "rgba:-",
        ]);
        let want = run(&args);
        let mut c = Composite::new(CompositeOp::Over).with_offset(offset.0, offset.1);
        if let Some((_, g)) = gravity {
            c = c.with_gravity(g);
        }
        let got = c.compose(&dst, P, &small, sp).unwrap();
        let db = psnr(&got.planes[0].data, &want);
        let g = &got.planes[0].data;
        let bad: Vec<usize> = (0..(W * H) as usize)
            .filter(|&i| g[i * 4..i * 4 + 4] != want[i * 4..i * 4 + 4])
            .collect();
        let bbox = bad
            .iter()
            .fold((W as usize, 0usize, H as usize, 0usize), |b, &i| {
                let (x, y) = (i % W as usize, i / W as usize);
                (b.0.min(x), b.1.max(x), b.2.min(y), b.3.max(y))
            });
        report.push(format!(
            "place {geometry} {:?}: {db:6.1} dB ({} pixels differ, x {}..{} y {}..{})",
            gravity.map(|g| g.0),
            bad.len(),
            bbox.0,
            bbox.1,
            bbox.2,
            bbox.3
        ));
        if db < 45.0 {
            failures.push(format!(
                "placement {geometry} {:?}: {db:.1} dB",
                gravity.map(|g| g.0)
            ));
        }
    }
    eprintln!("{}", report.join("\n"));
    for f in [dst_png, src_png, small_png] {
        let _ = std::fs::remove_file(f);
    }
    assert!(failures.is_empty(), "below 45 dB:\n{}", failures.join("\n"));
}
