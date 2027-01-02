//! Sauvola local threshold for scanned pages with uneven lighting.
//!
//! Over each edge-replicated square window use the population standard
//! deviation `σ` and mean `μ` of the luma samples. The threshold is
//! `μ × (1 + k × (σ / range − 1))`. For positive `k` this lowers the
//! cutoff in low-contrast areas, keeping mild paper shading in the
//! background. The `sauvola` registry filter accepts `radius`, `k`,
//! `range` and `invert`.
//!
//! The luma calculation and rolling sums are shared with [`crate::Niblack`].
//! The mask is `Gray8` or `GrayF32Le` in the working depth.

use crate::{PixelFilter, VideoStreamParams};
use oxideav_core::{Error, PixelFormat, VideoFrame};

/// Binarise luma using a contrast-dependent fraction of the local mean.
///
/// ```
/// use oxideav_image_filter::Sauvola;
/// let mask = Sauvola::new().with_radius(12).with_k(0.3).with_invert(true);
/// ```
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct Sauvola {
    /// Half the window extent in pixels. Defaults to 7 (a 15×15 window).
    pub radius: u32,
    /// Dimensionless sensitivity. Defaults to 0.5.
    pub k: f32,
    /// Positive reference standard deviation in byte levels. Defaults to 128.
    /// Float input uses the corresponding fraction of nominal white.
    pub range: f32,
    /// Emit white for samples below the threshold. Defaults to false.
    pub invert: bool,
}

impl Default for Sauvola {
    fn default() -> Self {
        Self {
            radius: 7,
            k: 0.5,
            range: 128.,
            invert: false,
        }
    }
}

impl Sauvola {
    /// The default 15×15 mask.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the neighbourhood radius.
    pub fn with_radius(mut self, radius: u32) -> Self {
        self.radius = radius;
        self
    }

    /// Set the sensitivity. Zero gives a local mean threshold.
    pub fn with_k(mut self, k: f32) -> Self {
        self.k = k;
        self
    }

    /// Set the reference standard deviation in byte levels.
    pub fn with_range(mut self, range: f32) -> Self {
        self.range = range;
        self
    }

    /// Swap foreground and background.
    pub fn with_invert(mut self, invert: bool) -> Self {
        self.invert = invert;
        self
    }

    pub(crate) fn validate(&self) -> Result<(), Error> {
        if !self.range.is_finite() || self.range <= 0.0 {
            return Err(Error::invalid("sauvola: range must be finite and positive"));
        }
        if !self.k.is_finite() {
            return Err(Error::invalid("sauvola: k must be finite"));
        }
        Ok(())
    }
}

impl PixelFilter for Sauvola {
    fn accepted_formats(&self) -> &'static [PixelFormat] {
        crate::layout::CLASSIC_DEEP
    }

    fn output_format(&self, input: PixelFormat) -> PixelFormat {
        if crate::deep::is_float(input) {
            PixelFormat::GrayF32Le
        } else {
            PixelFormat::Gray8
        }
    }

    fn apply_pixels(
        &self,
        input: &VideoFrame,
        params: VideoStreamParams,
    ) -> Result<VideoFrame, Error> {
        self.validate()?;
        let k = f64::from(self.k);
        let range = f64::from(self.range) / 255.0;
        crate::niblack::local_threshold(
            input,
            params,
            self.radius,
            self.invert,
            |mean, sigma, white| mean * (1.0 + k * (sigma / (white * range) - 1.0)),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ImageFilter;
    use oxideav_core::VideoPlane;

    #[test]
    fn byte_and_float_masks_match_direct_windows() {
        let (w, h) = (6usize, 4usize);
        let mut pixels: Vec<u8> = (0..w * h).map(|i| (i * 71 + 13) as u8).collect();
        pixels[..w].copy_from_slice(&[25, 240, 233, 226, 241, 200]);
        let bytes = VideoFrame {
            pts: Some(14),
            planes: vec![VideoPlane {
                stride: w,
                data: pixels.clone(),
            }],
        };
        let float = crate::deep::FloatImage::from_samples(
            w as u32,
            h as u32,
            1,
            pixels.iter().map(|&v| f32::from(v) / 255.0).collect(),
        )
        .unwrap()
        .into_frame(Some(14));
        let byte_params = VideoStreamParams {
            width: w as u32,
            height: h as u32,
            format: PixelFormat::Gray8,
        };
        let float_params = VideoStreamParams {
            format: PixelFormat::GrayF32Le,
            ..byte_params
        };
        for r in [1isize, 3, 10] {
            let filter = Sauvola::new()
                .with_radius(r as u32)
                .with_k(0.375)
                .with_range(103.);
            let result = filter.apply(&bytes, byte_params).unwrap();
            let negative = filter.with_invert(true).apply(&bytes, byte_params).unwrap();
            let full = filter.apply(&float, float_params).unwrap();
            let full = crate::deep::FloatImage::from_frame(&full, float_params).unwrap();
            assert_eq!(result.pts, Some(14));
            for i in 0..pixels.len() {
                let mut window = vec![];
                for dy in -r..=r {
                    let y = (i / w).saturating_add_signed(dy).min(h - 1);
                    for dx in -r..=r {
                        let x = (i % w).saturating_add_signed(dx).min(w - 1);
                        window.push(f64::from(pixels[y * w + x]));
                    }
                }
                let n = window.len() as f64;
                let m = window.iter().sum::<f64>() / n;
                let sigma = (window.iter().map(|x| (x - m).powi(2)).sum::<f64>() / n).sqrt();
                let pass = f64::from(pixels[i]) >= m * (0.625 + 0.375 * sigma / 103.0);
                let expected = if pass { 255 } else { 0 };
                assert_eq!(result.planes[0].data[i], expected);
                assert_eq!(negative.planes[0].data[i], 255 - expected);
                assert_eq!(full.samples()[i], if pass { 1.0 } else { 0.0 });
            }
        }
    }

    #[test]
    fn zero_sensitivity_matches_mean_and_invalid_parameters_fail() {
        let input = VideoFrame {
            pts: None,
            planes: vec![VideoPlane {
                stride: 4,
                data: vec![0, 91, 107, 240],
            }],
        };
        let params = VideoStreamParams {
            width: 4,
            height: 1,
            format: PixelFormat::Gray8,
        };
        let mean = crate::Niblack::new()
            .with_k(0.)
            .apply(&input, params)
            .unwrap();
        let filter = Sauvola::new();
        let mask = filter.with_k(0.).apply(&input, params).unwrap();
        assert_eq!(mask.planes[0].data, mean.planes[0].data);
        for invalid in [
            filter.with_k(f32::NAN),
            filter.with_range(0.),
            filter.with_range(-1.),
            filter.with_range(f32::INFINITY),
        ] {
            assert!(invalid.apply(&input, params).is_err());
        }
    }
}
