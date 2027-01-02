//! Local-mean-based adaptive threshold.
//!
//! For each sample, compare it against the mean of its `(2*radius+1)²`
//! local neighbourhood. If the sample is brighter than the local mean
//! by `offset` or more, emit `255`; otherwise emit `0`. The local mean
//! is computed with edge-clamped borders and a separable rolling-sum
//! pass per row, giving an `O(W*H)` cost regardless of radius.
//!
//! Use this instead of [`Threshold`](crate::threshold::Threshold) when
//! the input has spatially-varying illumination (e.g. a scanned page
//! with a dark left edge); a global cut-off would clip the bright
//! regions to all-white. The local mean tracks the lighting and keeps
//! the binarisation consistent across the frame.
//!
//! Output is `Gray8` for byte samples or `GrayF32Le` for float samples.
//! Float samples use an unrounded mean and
//! an offset in units of 1/255.
//! For `Rgb24` / `Rgba`
//! we collapse to a Rec. 601 luma proxy first; for planar YUV we use
//! plane 0 (the existing luma plane). YUV `Yuv420P` etc. work
//! directly.

use crate::{PixelFilter, VideoStreamParams};
use oxideav_core::{Error, PixelFormat, VideoFrame, VideoPlane};

/// Local-mean-based adaptive threshold.
///
/// `radius` is the half-extent of the square neighbourhood
/// (window side = `2*radius + 1`). `offset` is the threshold delta
/// applied above the local mean — bright biases the output toward
/// black, dark biases toward white.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct AdaptiveThreshold {
    pub radius: u32,
    pub offset: i32,
}

impl AdaptiveThreshold {
    /// Builder-style setter for [`radius`](Self::radius).
    pub fn with_radius(mut self, radius: u32) -> Self {
        self.radius = radius;
        self
    }
    /// Builder-style setter for [`offset`](Self::offset).
    pub fn with_offset(mut self, offset: i32) -> Self {
        self.offset = offset;
        self
    }
}

impl Default for AdaptiveThreshold {
    fn default() -> Self {
        Self {
            radius: 3,
            offset: 0,
        }
    }
}

impl AdaptiveThreshold {
    pub fn new(radius: u32, offset: i32) -> Self {
        Self { radius, offset }
    }
}

fn to_luma(input: &VideoFrame, w: usize, h: usize, format: PixelFormat) -> Result<Vec<u8>, Error> {
    if input.planes.is_empty() {
        return Err(Error::invalid(
            "oxideav-image-filter: AdaptiveThreshold requires a non-empty input plane",
        ));
    }
    match format {
        PixelFormat::Gray8 => {
            let src = &input.planes[0];
            let mut out = vec![0u8; w * h];
            for y in 0..h {
                let s = &src.data[y * src.stride..y * src.stride + w];
                out[y * w..(y + 1) * w].copy_from_slice(s);
            }
            Ok(out)
        }
        PixelFormat::Rgb24 | PixelFormat::Rgba => {
            let bpp = if format == PixelFormat::Rgb24 { 3 } else { 4 };
            let src = &input.planes[0];
            let row_bytes = w * bpp;
            let mut out = vec![0u8; w * h];
            for y in 0..h {
                let s = &src.data[y * src.stride..y * src.stride + row_bytes];
                for x in 0..w {
                    let base = x * bpp;
                    // Rec. 601 luma proxy.
                    let r = s[base] as u32;
                    let g = s[base + 1] as u32;
                    let b = s[base + 2] as u32;
                    out[y * w + x] = ((r * 77 + g * 150 + b * 29 + 128) / 256).min(255) as u8;
                }
            }
            Ok(out)
        }
        PixelFormat::Yuv420P
        | PixelFormat::Yuv422P
        | PixelFormat::Yuv444P
        | PixelFormat::YuvJ420P
        | PixelFormat::YuvJ422P
        | PixelFormat::YuvJ444P => {
            let src = &input.planes[0];
            let mut out = vec![0u8; w * h];
            for y in 0..h {
                let s = &src.data[y * src.stride..y * src.stride + w];
                out[y * w..(y + 1) * w].copy_from_slice(s);
            }
            Ok(out)
        }
        other => Err(Error::unsupported(format!(
            "oxideav-image-filter: AdaptiveThreshold does not yet handle {other:?}"
        ))),
    }
}

/// Compare to the rounded mean without a division per pixel. Since the
/// area is odd, rounding the mean down to a given value is equivalent
/// to allowing at most floor(area / 2) extra units in the sum.
fn threshold(luma: &[u8], width: usize, radius: u32, offset: i32) -> Vec<u8> {
    let mut out = Vec::with_capacity(luma.len());
    let area = (2 * i128::from(radius) + 1).pow(2);
    // A difference between byte samples never exceeds 255.
    let offset = offset.clamp(-256, 256);
    if let Ok(area) = i64::try_from(area)
        && area <= i64::MAX / 512
    {
        crate::local_stats::windows(
            luma,
            width,
            radius,
            |v| [i64::from(v)],
            |v, [sum]| {
                let limit = (i64::from(v) - i64::from(offset)) * area + area / 2;
                out.push(if sum <= limit { 255 } else { 0 });
            },
        );
    } else {
        crate::local_stats::windows(
            luma,
            width,
            radius,
            |v| [i128::from(v)],
            |v, [sum]| {
                let limit = (i128::from(v) - i128::from(offset)) * area + area / 2;
                out.push(if sum <= limit { 255 } else { 0 });
            },
        );
    }
    out
}

impl PixelFilter for AdaptiveThreshold {
    fn accepted_formats(&self) -> &'static [oxideav_core::PixelFormat] {
        crate::layout::CLASSIC_DEEP
    }

    /// A single grey plane in the working depth.
    fn output_format(&self, input: oxideav_core::PixelFormat) -> oxideav_core::PixelFormat {
        if crate::deep::is_float(input) {
            oxideav_core::PixelFormat::GrayF32Le
        } else {
            oxideav_core::PixelFormat::Gray8
        }
    }

    fn apply_pixels(
        &self,
        input: &VideoFrame,
        params: VideoStreamParams,
    ) -> Result<VideoFrame, Error> {
        let w = params.width as usize;
        let h = params.height as usize;
        if w == 0 || h == 0 {
            return Err(Error::invalid(
                "oxideav-image-filter: AdaptiveThreshold requires positive width and height",
            ));
        }
        if crate::deep::is_float(params.format) {
            let offset = f64::from(self.offset) / 255.0;
            return crate::deep::run(input, params, |img| {
                let luma = crate::local_stats::float_luma(
                    img,
                    [77.0 / 256.0, 150.0 / 256.0, 29.0 / 256.0],
                );
                let area = (2.0 * f64::from(self.radius) + 1.0).powi(2);
                let mut data = Vec::with_capacity(luma.len());
                crate::local_stats::float_windows(&luma, w, self.radius, |v, [sum, _]| {
                    data.push(if f64::from(v) >= sum / area + offset {
                        1.0
                    } else {
                        0.0
                    });
                });
                crate::deep::FloatImage::from_samples(params.width, params.height, 1, data)
            });
        }
        let luma = to_luma(input, w, h, params.format)?;
        let out = threshold(&luma, w, self.radius, self.offset);
        Ok(VideoFrame {
            pts: input.pts,
            planes: vec![VideoPlane {
                stride: w,
                data: out,
            }],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ImageFilter;

    fn gray(w: u32, h: u32, f: impl Fn(u32, u32) -> u8) -> VideoFrame {
        let mut data = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                data.push(f(x, y));
            }
        }
        VideoFrame {
            pts: None,
            planes: vec![VideoPlane {
                stride: w as usize,
                data,
            }],
        }
    }

    fn p_gray(w: u32, h: u32) -> VideoStreamParams {
        VideoStreamParams {
            format: PixelFormat::Gray8,
            width: w,
            height: h,
        }
    }

    #[test]
    fn constant_input_is_all_white_with_zero_offset() {
        // Constant image: every sample equals the local mean. With
        // offset = 0, the `>=` test wins for every pixel → 255.
        let input = gray(8, 8, |_, _| 128);
        let out = AdaptiveThreshold::new(2, 0)
            .apply(&input, p_gray(8, 8))
            .unwrap();
        assert!(out.planes[0].data.iter().all(|&v| v == 255));
    }

    #[test]
    fn constant_input_all_black_with_positive_offset() {
        // Sample equals local mean, but offset = +5 pushes the
        // threshold above the sample → 0 everywhere.
        let input = gray(8, 8, |_, _| 128);
        let out = AdaptiveThreshold::new(2, 5)
            .apply(&input, p_gray(8, 8))
            .unwrap();
        assert!(out.planes[0].data.iter().all(|&v| v == 0));
    }

    #[test]
    fn local_mean_tracks_illumination() {
        // Bright region on the right (200) and dark region on the
        // left (50). Within each region the samples are uniform so
        // the local-mean threshold collapses to global (sample == mean,
        // offset = 0 → 255 in both regions). Bump offset to +10 to
        // get all-zero. With offset = 0 every pixel passes.
        let input = gray(16, 4, |x, _| if x < 8 { 50 } else { 200 });
        let out = AdaptiveThreshold::new(1, 0)
            .apply(&input, p_gray(16, 4))
            .unwrap();
        // First row sample equals local mean ⇒ ≥ ⇒ 255.
        assert_eq!(out.planes[0].data[0], 255);
        assert_eq!(out.planes[0].data[15], 255);
    }

    #[test]
    fn ink_against_local_mean_goes_black() {
        // 8×8 white background with a small black square. With
        // radius = 2, the local mean inside the square will be close
        // to the white background (because most of the window is white),
        // so the dark pixel falls below the mean ⇒ 0.
        let input = gray(8, 8, |x, y| {
            if (3..=4).contains(&x) && (3..=4).contains(&y) {
                30
            } else {
                200
            }
        });
        let out = AdaptiveThreshold::new(2, 0)
            .apply(&input, p_gray(8, 8))
            .unwrap();
        // The ink pixels should be black; the background should be white.
        assert_eq!(out.planes[0].data[3 * 8 + 3], 0);
        assert_eq!(out.planes[0].data[0], 255);
    }

    #[test]
    fn shape_preserved() {
        let input = gray(5, 3, |_, _| 100);
        let out = AdaptiveThreshold::default()
            .apply(&input, p_gray(5, 3))
            .unwrap();
        assert_eq!(out.planes[0].stride, 5);
        assert_eq!(out.planes[0].data.len(), 15);
    }

    #[test]
    fn works_on_rgb_via_luma_proxy() {
        let mut data = Vec::with_capacity(4 * 4 * 3);
        for _ in 0..16 {
            data.extend_from_slice(&[100u8, 100, 100]);
        }
        let frame = VideoFrame {
            pts: None,
            planes: vec![VideoPlane { stride: 12, data }],
        };
        let out = AdaptiveThreshold::new(1, 0)
            .apply(
                &frame,
                VideoStreamParams {
                    format: PixelFormat::Rgb24,
                    width: 4,
                    height: 4,
                },
            )
            .unwrap();
        // Single-plane Gray8 output regardless of input.
        assert_eq!(out.planes.len(), 1);
        assert_eq!(out.planes[0].data.len(), 16);
    }

    #[test]
    fn replicated_edges_and_rounded_mean_match_direct_windows() {
        for (w, h) in [(1usize, 1usize), (1, 5), (3, 1), (4, 5), (7, 4)] {
            let src: Vec<_> = (0..w * h).map(|i| (i * 137 + 53) as u8).collect();
            for radius in 0..=9 {
                let r = radius as isize;
                let area = (2 * r + 1).pow(2);
                for offset in [-17, 0, 1, 30] {
                    let result = threshold(&src, w, radius, offset);
                    for i in 0..w * h {
                        let mut sum = 0;
                        for dy in -r..=r {
                            let y = (i / w).saturating_add_signed(dy).min(h - 1);
                            for dx in -r..=r {
                                let x = (i % w).saturating_add_signed(dx).min(w - 1);
                                sum += src[y * w + x] as isize;
                            }
                        }
                        let pass = src[i] as isize >= (sum + area / 2) / area + offset as isize;
                        assert_eq!(result[i], if pass { 255 } else { 0 }, "{w}x{h} i={i} r={r}");
                    }
                }
            }
        }
    }

    #[test]
    fn extreme_windows_and_offsets_never_wrap() {
        let src = [0, 255, 127, 128];
        for r in [4096, u32::MAX] {
            // The extra left-column tap at x=0 brings the mean just
            // below 127.5, so the rounded cutoff at (0,1) is 127.
            assert_eq!(threshold(&src, 2, r, 0), [0, 255, 255, 255]);
            assert_eq!(threshold(&src, 2, r, 1), [0, 255, 0, 0]);
            assert_eq!(threshold(&src, 2, r, i32::MAX), [0; 4]);
            assert_eq!(threshold(&src, 2, r, i32::MIN), [255; 4]);
            assert_eq!(threshold(&[212], 1, r, 1), [0]);
        }
    }

    #[test]
    fn float_windows_keep_fractional_means_and_infinite_mean() {
        let params = VideoStreamParams {
            width: 3,
            height: 1,
            format: PixelFormat::GrayF32Le,
        };
        let input = |mid| {
            crate::deep::FloatImage::from_samples(3, 1, 1, vec![0.25, mid, 0.75])
                .unwrap()
                .into_frame(Some(77))
        };
        for filter in [
            Box::new(AdaptiveThreshold::new(9, 0)) as Box<dyn ImageFilter>,
            Box::new(crate::Niblack::new().with_radius(9).with_k(0.0)),
        ] {
            let result = filter.apply(&input(0.4999), params).unwrap();
            assert_eq!(result.pts, Some(77));
            assert_eq!(
                crate::deep::FloatImage::from_frame(&result, params)
                    .unwrap()
                    .samples(),
                &[0., 0., 1.]
            );
            let infinite = filter.apply(&input(f32::INFINITY), params).unwrap();
            assert_eq!(
                crate::deep::FloatImage::from_frame(&infinite, params)
                    .unwrap()
                    .samples(),
                &[0., 1., 0.]
            );
        }
    }
}
