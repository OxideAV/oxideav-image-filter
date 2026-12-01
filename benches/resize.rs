//! Resize throughput: 12 MP → 1 MP and 1 MP → 12 MP for each kernel
//! class and each depth.
//!
//! ```text
//! cargo bench --bench resize
//! ```
//!
//! prints milliseconds per call and megapixels per second (of the
//! larger of the two pictures). Environment:
//!
//! - `IMF_BENCH_RUNS` (default 3): calls per cell, the fastest reported.
//! - `IMF_BENCH_THREADS` (default 1): thread budget.
//! - `IMF_BENCH_ONLY`: comma-separated substrings of row names
//!   (`lanczos`, `rgba64`, `down`, …); a row runs when every `+`-joined
//!   part of one entry matches (`down+rgb24`).

use std::time::Instant;

use oxideav_core::{ExecutionContext, PixelFormat, VideoFrame, VideoPlane};
use oxideav_image_filter::{
    AdaptiveResize, ImageFilter, Interpolation, ResampleFilter, Resize, Sample, Scale, Thumbnail,
    VideoStreamParams, with_execution_context,
};

/// A picture with ramps and noise; `alpha` adds a varying fourth channel.
fn picture(w: u32, h: u32, fmt: PixelFormat) -> (VideoFrame, VideoStreamParams) {
    let (ch, bytes) = match fmt {
        PixelFormat::Rgb24 => (3usize, 1usize),
        PixelFormat::Rgba => (4, 1),
        PixelFormat::Rgb48Le => (3, 2),
        PixelFormat::Rgba64Le => (4, 2),
        PixelFormat::RgbF32Le => (3, 4),
        PixelFormat::RgbaF32Le => (4, 4),
        other => panic!("bench layout {other:?}"),
    };
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut data = Vec::with_capacity(w as usize * h as usize * ch * bytes);
    for y in 0..h {
        for x in 0..w {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let noise = (state >> 40) as u32 & 0x0fff;
            let px = [
                (x * 65535 / w).saturating_add(noise).min(65535),
                (y * 65535 / h).saturating_add(noise).min(65535),
                ((x + y) * 65535 / (w + h)).saturating_add(noise).min(65535),
                65535 - (noise << 2).min(30000),
            ];
            for &v in &px[..ch] {
                match bytes {
                    1 => data.push((v >> 8) as u8),
                    2 => data.extend_from_slice(&(v as u16).to_le_bytes()),
                    _ => data.extend_from_slice(&(v as f32 / 65535.0).to_le_bytes()),
                }
            }
        }
    }
    (
        VideoFrame {
            pts: None,
            planes: vec![VideoPlane {
                stride: w as usize * ch * bytes,
                data,
            }],
        },
        VideoStreamParams {
            format: fmt,
            width: w,
            height: h,
        },
    )
}

type Make = fn(u32, u32) -> Box<dyn ImageFilter>;

fn main() {
    let env = |k: &str| std::env::var(k).ok();
    let runs: usize = env("IMF_BENCH_RUNS")
        .and_then(|s| s.parse().ok())
        .unwrap_or(3);
    let threads: usize = env("IMF_BENCH_THREADS")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let only: Option<Vec<String>> =
        env("IMF_BENCH_ONLY").map(|s| s.split(',').map(str::to_owned).collect());
    let ctx = ExecutionContext::with_threads(threads);

    let kernels: [(&str, Make); 13] = [
        ("point", |w, h| {
            Box::new(Resize::new(w, h).with_interpolation(Interpolation::Nearest))
        }),
        ("sample", |w, h| Box::new(Sample::new(w, h))),
        ("area", |w, h| {
            Box::new(Resize::new(w, h).with_interpolation(Interpolation::Area))
        }),
        ("scale", |w, h| Box::new(Scale::new(w, h))),
        ("box", |w, h| {
            Box::new(Resize::new(w, h).with_filter(ResampleFilter::Box))
        }),
        ("bilinear", |w, h| {
            Box::new(Resize::new(w, h).with_interpolation(Interpolation::Bilinear))
        }),
        ("triangle", |w, h| {
            Box::new(Resize::new(w, h).with_filter(ResampleFilter::Triangle))
        }),
        ("bicubic", |w, h| {
            Box::new(Resize::new(w, h).with_interpolation(Interpolation::Bicubic))
        }),
        ("mitchell", |w, h| {
            Box::new(Resize::new(w, h).with_filter(ResampleFilter::Mitchell))
        }),
        ("lanczos3", |w, h| {
            Box::new(Resize::new(w, h).with_filter(ResampleFilter::Lanczos))
        }),
        ("kaiser", |w, h| {
            Box::new(Resize::new(w, h).with_filter(ResampleFilter::Kaiser))
        }),
        ("thumbnail", |w, h| Box::new(Thumbnail::new(w, h))),
        ("adaptive", |w, h| Box::new(AdaptiveResize::new(w, h))),
    ];
    let layouts = [
        ("rgb24", PixelFormat::Rgb24),
        ("rgba", PixelFormat::Rgba),
        ("rgb48", PixelFormat::Rgb48Le),
        ("rgba64", PixelFormat::Rgba64Le),
        ("rgbf32", PixelFormat::RgbF32Le),
        ("rgbaf32", PixelFormat::RgbaF32Le),
    ];
    let (big, small) = ((4000u32, 3000u32), (1155u32, 866u32));
    println!("threads {threads}, fastest of {runs}");
    println!("{:<34} {:>10} {:>10}", "row", "ms", "MP/s");
    for (dir, (sw, sh), (dw, dh)) in [("down 12>1", big, small), ("up 1>12", small, big)] {
        for (lname, fmt) in layouts {
            let mut input: Option<(VideoFrame, VideoStreamParams)> = None;
            for (kname, make) in &kernels {
                let row = format!("{dir} {kname} {lname}");
                if let Some(only) = &only
                    && !only
                        .iter()
                        .any(|entry| entry.split('+').all(|part| row.contains(part)))
                {
                    continue;
                }
                let (frame, params) = input.get_or_insert_with(|| picture(sw, sh, fmt));
                let filter = make(dw, dh);
                let mut best = f64::INFINITY;
                for _ in 0..runs {
                    let t = Instant::now();
                    let out = with_execution_context(&ctx, || filter.apply(frame, *params))
                        .expect("resize");
                    best = best.min(t.elapsed().as_secs_f64() * 1e3);
                    std::hint::black_box(out);
                }
                println!("{row:<34} {best:>10.1} {:>10.1}", 12.0 / (best / 1e3));
            }
        }
    }
}
