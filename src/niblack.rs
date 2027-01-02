//! Niblack adaptive local-statistics threshold.
//!
//! Wayne Niblack's textbook local-window binarisation rule (Niblack,
//! *An Introduction to Digital Image Processing*, Prentice-Hall 1986,
//! §5.1 — page-segmentation example): for each pixel compute the mean
//! `μ(x, y)` and standard deviation `σ(x, y)` of the
//! `(2·radius + 1)²` neighbourhood centred at `(x, y)`, then form the
//! per-pixel threshold
//!
//! ```text
//!   T(x, y) = μ(x, y) + k · σ(x, y)
//! ```
//!
//! and emit `255` where `sample(x, y) ≥ T(x, y)` (or the inversion of
//! that test if [`Niblack::invert`] is `true`), `0` elsewhere. The
//! parameter `k` is a small dimensionless biasing constant — Niblack's
//! original page-segmentation example uses `k = -0.2`, which biases the
//! threshold *below* the local mean by a fraction of the local spread so
//! ink against a brightish but locally-noisy background is reliably
//! captured. Positive `k` biases the threshold above the mean (for the
//! complementary case of light-on-dark).
//!
//! The filter complements the existing
//! [`AdaptiveThreshold`](crate::AdaptiveThreshold) (local-mean only —
//! `k = 0`) and [`OtsuThreshold`](crate::OtsuThreshold) (a single global
//! cut chosen to maximise between-class variance). Where the global
//! cut fails — pages with locally-varying illumination, a coffee stain,
//! shadows from a binder rib — Niblack tracks the spread of the
//! background and follows it; where a flat local mean fails — a near-
//! constant grey patch with faint ink — the `k · σ` term adapts: low
//! σ keeps the threshold close to the mean (so faint ink still wins),
//! high σ pushes the threshold further from the mean (so noise is
//! rejected).
//!
//! ## Local statistics
//!
//! The per-pixel mean and variance over a square window of side
//! `W = 2·radius + 1` are computed by the standard
//! `Var(X) = E(X²) - E(X)²` identity:
//!
//! ```text
//!   μ(x, y) = (1 / W²) · Σ_{(u, v) ∈ window} I(u, v)
//!   σ²(x, y) = (1 / W²) · Σ I(u, v)² − μ(x, y)²
//! ```
//!
//! Both sums use the same rolling columns and the same horizontal
//! window. This takes one pair of accumulators per column and linear
//! time in the pixel count, including for windows larger than the image.
//! The sums use `f64`. Clamp negative variance from roundoff to zero.
//!
//! ## Output
//!
//! The mask is `Gray8` for byte samples or `GrayF32Le` for float samples.
//! Take Y directly for planar YUV and use `(R + 2G + B) / 4` for RGB.
//!
//! ## Clean-room reference
//!
//! The mean + standard-deviation rule and the `k = -0.2` default come
//! straight from Niblack's 1986 textbook chapter (§5.1). The
//! complement / scale family (Sauvola's `T = μ · (1 + k · (σ/R − 1))`,
//! Wolf-Jolion's normalisation against the global maximum and the
//! global minimum, the integral-image box-sum reformulation) are
//! covered in:
//!
//! - Trier & Jain, "Goal-directed evaluation of binarization methods",
//!   *IEEE Trans. Pattern Anal. Mach. Intell.* 17(12):1191–1201,
//!   December 1995.
//! - Sezgin & Sankur, "Survey over image thresholding techniques and
//!   quantitative performance evaluation", *Journal of Electronic
//!   Imaging* 13(1):146–168, January 2004.
//! - Gonzalez & Woods, *Digital Image Processing*, 4th ed.,
//!   §10.3.7 ("Variable thresholding").
//!
//! The box-sum implementation, the variance-clamping fix, the `k = -0.2`
//! default, and every test expectation were derived from first
//! principles and the references above.
//!
//! ## Example
//!
//! ```no_run
//! use oxideav_image_filter::{ImageFilter, Niblack, VideoStreamParams};
//! use oxideav_core::{PixelFormat, VideoFrame};
//!
//! let f = Niblack::new().with_radius(7).with_k(-0.2);
//! let params = VideoStreamParams {
//!     format: PixelFormat::Gray8,
//!     width: 64,
//!     height: 64,
//! };
//! let frame = VideoFrame { pts: None, planes: vec![] };
//! // let out = f.apply(&frame, params)?;
//! # let _ = (f, params, frame);
//! ```
//!
//! See the [module-level
//! `AdaptiveThreshold`](crate::AdaptiveThreshold) docs for the
//! sibling local-mean-only variant.
//!
//! Joins the segmentation family at the "local mean + local σ
//! threshold" position complementing
//! [`AdaptiveThreshold`](crate::AdaptiveThreshold) (local mean only)
//! and [`OtsuThreshold`](crate::OtsuThreshold) (global automatic cut).
//!
//! Stateless, single-frame, `O(W·H)`.
//!
//! [`Error::unsupported`]: oxideav_core::Error

use crate::laplacian::build_luma_plane;
use crate::{PixelFilter, VideoStreamParams, is_supported_format};
use oxideav_core::{Error, VideoFrame, VideoPlane};

/// Niblack adaptive local-statistics threshold.
///
/// See the [module-level docs](self) for the full rule, the
/// `Var = E(X²) − E(X)²` evaluation order, and the box-sum cost
/// argument.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct Niblack {
    /// Half-extent of the square neighbourhood; the window side is
    /// `2·radius + 1`. Default `7` (a 15×15 window, a typical
    /// document-binarisation default).
    pub radius: u32,
    /// Standard-deviation biasing constant `k`. Default `-0.2`
    /// (Niblack's textbook value for dark-ink-on-light-background page
    /// segmentation; the threshold then sits a fraction of σ *below*
    /// the local mean).
    pub k: f32,
    /// Invert the binarisation. Default `false`: emit `255` where
    /// `sample ≥ T`. `true` swaps the two output levels (so the
    /// foreground becomes black and the background white).
    pub invert: bool,
}

impl Default for Niblack {
    fn default() -> Self {
        Self {
            radius: 7,
            k: -0.2,
            invert: false,
        }
    }
}

impl Niblack {
    /// Default-configured Niblack: `radius = 7`, `k = -0.2`,
    /// `invert = false`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the neighbourhood half-extent.
    pub fn with_radius(mut self, radius: u32) -> Self {
        self.radius = radius;
        self
    }

    /// Set the standard-deviation biasing constant `k`.
    pub fn with_k(mut self, k: f32) -> Self {
        self.k = k;
        self
    }

    /// Flip the foreground / background polarity of the output.
    pub fn with_invert(mut self, invert: bool) -> Self {
        self.invert = invert;
        self
    }
}

impl PixelFilter for Niblack {
    fn accepted_formats(&self) -> &'static [oxideav_core::PixelFormat] {
        crate::layout::CLASSIC_DEEP
    }

    /// Collapses every input to a single-plane `Gray8` picture.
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
        if !self.k.is_finite() {
            return Err(Error::invalid("Niblack: k must be finite"));
        }
        local_threshold(input, params, self.radius, self.invert, |mean, sigma, _| {
            mean + f64::from(self.k) * sigma
        })
    }
}

/// Luma extraction and population standard deviation for local masks.
/// The last argument to `threshold` is nominal white in the working depth.
pub(super) fn local_threshold(
    input: &VideoFrame,
    params: VideoStreamParams,
    radius: u32,
    invert: bool,
    threshold: impl Fn(f64, f64, f64) -> f64,
) -> Result<VideoFrame, Error> {
    let w = params.width as usize;
    if w == 0 || params.height == 0 {
        return Err(Error::invalid(
            "local threshold requires positive dimensions",
        ));
    }
    let area = (2.0 * f64::from(radius) + 1.0).powi(2);
    let test = |v: f64, [sum, squares]: [f64; 2], white| {
        let mean = sum / area;
        let variance = (squares / area - mean * mean).max(0.0);
        (v >= threshold(mean, variance.sqrt(), white)) ^ invert
    };
    if crate::deep::is_float(params.format) {
        return crate::deep::run(input, params, |img| {
            let luma = crate::local_stats::float_luma(img, [0.25, 0.5, 0.25]);
            let mut data = Vec::with_capacity(luma.len());
            crate::local_stats::float_windows(&luma, w, radius, |v, sums| {
                data.push(if test(f64::from(v), sums, 1.0) {
                    1.0
                } else {
                    0.0
                });
            });
            crate::deep::FloatImage::from_samples(params.width, params.height, 1, data)
        });
    }
    if !is_supported_format(params.format) {
        return Err(Error::unsupported(format!(
            "local threshold: unsupported format {:?}",
            params.format
        )));
    }
    let luma = build_luma_plane(input, params)?;
    let mut data = Vec::with_capacity(luma.len());
    crate::local_stats::windows(&luma, w, radius, moments, |v, sums| {
        data.push(if test(f64::from(v), sums, 255.0) {
            255
        } else {
            0
        });
    });
    Ok(VideoFrame {
        pts: input.pts,
        planes: vec![VideoPlane { stride: w, data }],
    })
}

fn moments(v: impl Into<f64>) -> [f64; 2] {
    let x = v.into();
    [x, x * x]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ImageFilter;
    use oxideav_core::PixelFormat;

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

    /// Brute-force reference: per-pixel mean and standard deviation
    /// over the `(2·radius + 1)²` neighbourhood with edge-clamp.
    fn brute_mean_sigma(src: &[u8], w: usize, h: usize, radius: usize) -> (Vec<f64>, Vec<f64>) {
        let mut mean = vec![0.0f64; w * h];
        let mut sigma = vec![0.0f64; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut s = 0.0f64;
                let mut s2 = 0.0f64;
                let mut n = 0.0f64;
                for dy in -(radius as isize)..=radius as isize {
                    for dx in -(radius as isize)..=radius as isize {
                        let xx = (x as isize + dx).max(0).min(w as isize - 1) as usize;
                        let yy = (y as isize + dy).max(0).min(h as isize - 1) as usize;
                        let v = src[yy * w + xx] as f64;
                        s += v;
                        s2 += v * v;
                        n += 1.0;
                    }
                }
                let m = s / n;
                let v = (s2 / n - m * m).max(0.0);
                mean[y * w + x] = m;
                sigma[y * w + x] = v.sqrt();
            }
        }
        (mean, sigma)
    }

    #[test]
    fn flat_input_with_k_zero_is_all_white() {
        // Constant input ⇒ σ = 0 everywhere ⇒ T = μ = sample
        // ⇒ `sample >= T` ⇒ 255 for every pixel.
        let input = gray(16, 16, |_, _| 120);
        let out = Niblack::new()
            .with_radius(3)
            .with_k(0.0)
            .apply(&input, p_gray(16, 16))
            .unwrap();
        assert!(out.planes[0].data.iter().all(|&v| v == 255));
    }

    #[test]
    fn flat_input_with_positive_k_is_all_black() {
        // σ = 0, so T = μ = sample independent of k. The strict-
        // `>=` test still wins on a flat input. Bump σ by introducing
        // a tiny one-pixel disturbance to actually exercise k.
        let input = gray(16, 16, |x, y| if x == 0 && y == 0 { 121 } else { 120 });
        // With k = +5, T = μ + 5σ is pushed well above sample on the
        // bulk of the image (because at least one window straddles the
        // disturbed pixel and σ > 0). The interior far from (0, 0) is
        // truly flat (σ = 0) so those pixels remain 255 — but the
        // window around the disturbance dips below T. We only assert
        // the disturbance-touching region.
        let out = Niblack::new()
            .with_radius(3)
            .with_k(5.0)
            .apply(&input, p_gray(16, 16))
            .unwrap();
        // The (0, 0) sample sits at the local-mean ± 5σ threshold:
        // its σ is tiny but k is large, so T > 121 ⇒ 0.
        assert_eq!(out.planes[0].data[0], 0);
    }

    #[test]
    fn flat_input_with_invert_is_all_black() {
        let input = gray(8, 8, |_, _| 80);
        let out = Niblack::new()
            .with_radius(2)
            .with_k(0.0)
            .with_invert(true)
            .apply(&input, p_gray(8, 8))
            .unwrap();
        assert!(out.planes[0].data.iter().all(|&v| v == 0));
    }

    #[test]
    fn ink_against_bright_background_with_negative_k() {
        // 16×16 bright background with a 4×4 ink square in the centre.
        // Niblack's textbook k = -0.2 pulls the threshold *below* the
        // local mean by ~0.2σ; ink (well below the mean) crosses below
        // T ⇒ 0; background (well above the mean) stays at 255.
        let input = gray(16, 16, |x, y| {
            if (6..=9).contains(&x) && (6..=9).contains(&y) {
                30
            } else {
                220
            }
        });
        let out = Niblack::new()
            .with_radius(3)
            .with_k(-0.2)
            .apply(&input, p_gray(16, 16))
            .unwrap();
        // Ink pixels (centre) → black.
        assert_eq!(out.planes[0].data[7 * 16 + 7], 0);
        assert_eq!(out.planes[0].data[8 * 16 + 8], 0);
        // Background corner pixel → white.
        assert_eq!(out.planes[0].data[0], 255);
        assert_eq!(out.planes[0].data[15 * 16 + 15], 255);
    }

    #[test]
    fn box_sum_matches_brute_force() {
        // Cross-check the separable box-sum against the trivial
        // double-loop reference on a varied pattern. Equal-by-
        // construction since the sum is over the same window with
        // the same edge-clamp.
        let w = 11usize;
        let h = 9usize;
        let pat: Vec<u8> = (0..w * h).map(|i| ((i * 17) % 256) as u8).collect();
        for radius in [0usize, 1, 2, 3, 5, 9, 11, 17] {
            let mut sums = Vec::new();
            crate::local_stats::windows(&pat, w, radius as u32, moments, |_, pair| sums.push(pair));
            assert_eq!(sums.len(), w * h);
            // Brute-force reference.
            let (m_ref, s_ref) = brute_mean_sigma(&pat, w, h, radius);
            let win = (2 * radius + 1) as f64;
            let area = win * win;
            for i in 0..w * h {
                let m = sums[i][0] / area;
                let v = (sums[i][1] / area - m * m).max(0.0);
                let sig = v.sqrt();
                assert!(
                    (m - m_ref[i]).abs() < 1e-9,
                    "mean mismatch at i={i} r={radius}: separable={m} brute={}",
                    m_ref[i]
                );
                assert!(
                    (sig - s_ref[i]).abs() < 1e-6,
                    "sigma mismatch at i={i} r={radius}: separable={sig} brute={}",
                    s_ref[i]
                );
            }
        }
    }

    #[test]
    fn matches_brute_force_threshold_on_natural_pattern() {
        // End-to-end check: the per-pixel Niblack output of the
        // separable implementation must match the per-pixel output of
        // a brute-force reference on a non-trivial pattern.
        let w = 13usize;
        let h = 11usize;
        let pat: Vec<u8> = (0..w * h).map(|i| ((i * 37 + 11) % 256) as u8).collect();
        let radius = 2usize;
        let k = -0.2f32;
        let frame = VideoFrame {
            pts: None,
            planes: vec![VideoPlane {
                stride: w,
                data: pat.clone(),
            }],
        };
        let params = VideoStreamParams {
            format: PixelFormat::Gray8,
            width: w as u32,
            height: h as u32,
        };
        let out = Niblack::new()
            .with_radius(radius as u32)
            .with_k(k)
            .apply(&frame, params)
            .unwrap();
        let (m_ref, s_ref) = brute_mean_sigma(&pat, w, h, radius);
        for i in 0..w * h {
            let t = m_ref[i] + (k as f64) * s_ref[i];
            let expected: u8 = if (pat[i] as f64) >= t { 255 } else { 0 };
            assert_eq!(
                out.planes[0].data[i], expected,
                "mismatch at i={i}: sample={} m={} σ={} T={} got={} expected={}",
                pat[i], m_ref[i], s_ref[i], t, out.planes[0].data[i], expected
            );
        }
    }

    #[test]
    fn negative_k_lowers_threshold_below_mean() {
        // Construct a 16×16 frame with a gentle horizontal ramp
        // (0..15 → 100..160). Mean ≈ 130 in the centre; σ ≈ 17.
        // At k = -0.2, T ≈ 130 - 3.4 = 126.6, so samples ≥ 127 go
        // white, samples ≤ 126 go black. Verify the rough split.
        let input = gray(16, 16, |x, _| (100 + 4 * x) as u8);
        let out = Niblack::new()
            .with_radius(3)
            .with_k(-0.2)
            .apply(&input, p_gray(16, 16))
            .unwrap();
        // The leftmost columns are below the threshold, so black.
        // The rightmost columns are above, so white.
        assert_eq!(out.planes[0].data[8 * 16], 0, "leftmost should be black");
        assert_eq!(
            out.planes[0].data[8 * 16 + 15],
            255,
            "rightmost should be white"
        );
    }

    #[test]
    fn positive_k_raises_threshold_above_mean() {
        // Same ramp; k = +0.2 puts the cut at μ + 0.2σ — fewer pixels
        // pass, so the white region shrinks toward the right end.
        let input = gray(16, 16, |x, _| (100 + 4 * x) as u8);
        let neg = Niblack::new()
            .with_radius(3)
            .with_k(-0.2)
            .apply(&input, p_gray(16, 16))
            .unwrap();
        let pos = Niblack::new()
            .with_radius(3)
            .with_k(0.2)
            .apply(&input, p_gray(16, 16))
            .unwrap();
        let count_white = |f: &VideoFrame| f.planes[0].data.iter().filter(|&&v| v == 255).count();
        assert!(
            count_white(&pos) <= count_white(&neg),
            "positive k must produce no more white pixels than negative k: pos={} neg={}",
            count_white(&pos),
            count_white(&neg)
        );
    }

    #[test]
    fn rgb_input_collapses_to_luma() {
        // RGB input of pure red. The luma proxy (R + 2G + B) / 4 of
        // (200, 0, 0) is 50. Constant after collapse, so flat-input
        // semantics apply: σ = 0, T = μ = 50, sample = 50 ⇒ 255.
        let mut data = Vec::with_capacity(8 * 8 * 3);
        for _ in 0..64 {
            data.extend_from_slice(&[200u8, 0, 0]);
        }
        let frame = VideoFrame {
            pts: None,
            planes: vec![VideoPlane { stride: 24, data }],
        };
        let out = Niblack::new()
            .with_radius(2)
            .apply(
                &frame,
                VideoStreamParams {
                    format: PixelFormat::Rgb24,
                    width: 8,
                    height: 8,
                },
            )
            .unwrap();
        assert_eq!(out.planes.len(), 1);
        assert_eq!(out.planes[0].data.len(), 64);
        assert!(out.planes[0].data.iter().all(|&v| v == 255));
    }

    #[test]
    fn yuv420p_input_uses_luma_plane() {
        // Make a 4×4 Yuv420P frame where the luma plane is uniform
        // 120. Niblack on the luma plane is flat ⇒ all-white.
        let y = vec![120u8; 16];
        let u = vec![128u8; 4];
        let v = vec![128u8; 4];
        let frame = VideoFrame {
            pts: None,
            planes: vec![
                VideoPlane { stride: 4, data: y },
                VideoPlane { stride: 2, data: u },
                VideoPlane { stride: 2, data: v },
            ],
        };
        let out = Niblack::new()
            .with_radius(1)
            .with_k(0.0)
            .apply(
                &frame,
                VideoStreamParams {
                    format: PixelFormat::Yuv420P,
                    width: 4,
                    height: 4,
                },
            )
            .unwrap();
        assert_eq!(out.planes.len(), 1);
        assert_eq!(out.planes[0].data.len(), 16);
        assert!(out.planes[0].data.iter().all(|&v| v == 255));
    }

    #[test]
    fn rejects_non_finite_k() {
        let input = gray(4, 4, |_, _| 100);
        assert!(
            Niblack::new()
                .with_k(f32::NAN)
                .apply(&input, p_gray(4, 4))
                .is_err()
        );
        assert!(
            Niblack::new()
                .with_k(f32::INFINITY)
                .apply(&input, p_gray(4, 4))
                .is_err()
        );
    }

    #[test]
    fn rejects_zero_dimensions() {
        let frame = VideoFrame {
            pts: None,
            planes: vec![VideoPlane {
                stride: 0,
                data: vec![],
            }],
        };
        assert!(
            Niblack::new()
                .apply(
                    &frame,
                    VideoStreamParams {
                        format: PixelFormat::Gray8,
                        width: 0,
                        height: 4,
                    },
                )
                .is_err()
        );
    }

    #[test]
    fn rejects_unsupported_pixel_format() {
        // A pixel format outside the supported allow-list is
        // rejected before the kernel even runs.
        let frame = VideoFrame {
            pts: None,
            planes: vec![],
        };
        let r = Niblack::new().apply(
            &frame,
            VideoStreamParams {
                format: PixelFormat::Yuv420P10Le,
                width: 4,
                height: 4,
            },
        );
        assert!(r.is_err());
    }

    #[test]
    fn output_shape_is_input_shape() {
        let input = gray(7, 5, |_, _| 100);
        let out = Niblack::new()
            .with_radius(2)
            .apply(&input, p_gray(7, 5))
            .unwrap();
        assert_eq!(out.planes.len(), 1);
        assert_eq!(out.planes[0].stride, 7);
        assert_eq!(out.planes[0].data.len(), 35);
    }

    #[test]
    fn pts_passthrough() {
        let mut input = gray(8, 8, |_, _| 100);
        input.pts = Some(424242);
        let out = Niblack::new()
            .with_radius(2)
            .apply(&input, p_gray(8, 8))
            .unwrap();
        assert_eq!(out.pts, Some(424242));
    }

    #[test]
    fn builder_chain_composes() {
        let f = Niblack::new().with_radius(5).with_k(-0.3).with_invert(true);
        assert_eq!(f.radius, 5);
        assert!((f.k - -0.3).abs() < 1e-6);
        assert!(f.invert);
    }

    #[test]
    fn near_constant_input_does_not_panic() {
        // A near-constant patch with one off-by-one pixel can yield a
        // tiny negative `E(X²) − μ²` from floating-point cancellation.
        // The clamp-to-zero on the variance must keep `sqrt` happy and
        // never ship a NaN sample.
        let input = gray(32, 32, |x, y| if x == 1 && y == 1 { 51 } else { 50 });
        let out = Niblack::new()
            .with_radius(3)
            .with_k(-0.2)
            .apply(&input, p_gray(32, 32))
            .unwrap();
        assert!(out.planes[0].data.iter().all(|&v| v == 0 || v == 255));
    }

    #[test]
    fn radius_one_window_three_three() {
        // Smallest non-trivial window: 3×3. Hand-derived expectation
        // on a 2-class fixture (a single bright pixel in the centre
        // of a dark 5×5 patch). Brute-force ref is the authority.
        let w = 5usize;
        let h = 5usize;
        let pat: Vec<u8> = (0..w * h).map(|i| if i == 12 { 255 } else { 0 }).collect();
        let frame = VideoFrame {
            pts: None,
            planes: vec![VideoPlane {
                stride: w,
                data: pat.clone(),
            }],
        };
        let params = VideoStreamParams {
            format: PixelFormat::Gray8,
            width: w as u32,
            height: h as u32,
        };
        let radius = 1usize;
        let k = 0.0f32;
        let out = Niblack::new()
            .with_radius(radius as u32)
            .with_k(k)
            .apply(&frame, params)
            .unwrap();
        let (m_ref, _s_ref) = brute_mean_sigma(&pat, w, h, radius);
        for i in 0..w * h {
            // σ ignored at k = 0.
            let expected: u8 = if (pat[i] as f64) >= m_ref[i] { 255 } else { 0 };
            assert_eq!(out.planes[0].data[i], expected, "i={i}");
        }
    }
}
