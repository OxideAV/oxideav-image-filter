//! Point sampling and the exact box average.
//!
//! **Sample** ([`Sample`]) is point sampling with no filtering. Output
//! index `x` copies source index `⌈(x + o) · W / w⌉ − 1`, where `o` is
//! the sample position inside the output pixel (`½`, its centre, unless
//! [`Sample::with_offset`] moves it): the source pixel under that
//! point, a point that falls exactly on a source pixel boundary taking
//! the left (upper) one — and the same down the rows. The rule was
//! measured on a black-box resizer's point-sampling mode at offsets 0,
//! ¼, ½, ¾ and 1 and is bit-exact against it (`tests/magick_ops.rs`).
//! Positions are copied whole, so every byte-addressable layout
//! (palette indices, 16-bit and float samples, planar YUV with each
//! plane on its own grid) is taken as it is.
//!
//! **Scale** ([`Scale`]) is the exact box average in both directions:
//! output pixel `x` covers the source interval `[x · W / w, (x + 1) · W
//! / w)` and is the coverage-weighted mean of the source pixels it
//! overlaps (so an enlargement repeats pixels and blends only across
//! the boundaries). With alpha the colour is weighted by coverage ×
//! alpha. Matched within one 8-bit code against the same black-box
//! tool's box-averaging mode.

use oxideav_core::{Error, PixelFormat, VideoFrame, VideoPlane};

use crate::{PixelFilter, VideoStreamParams, deep, layout};

/// Point-sample to `width × height`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sample {
    /// Output width.
    pub width: u32,
    /// Output height.
    pub height: u32,
    /// Where inside an output pixel the sample is taken, per axis, in
    /// millionths of the pixel (500 000 is the centre).
    offset_ppm: [u32; 2],
}

/// Millionths in one pixel.
const PPM: u64 = 1_000_000;

impl Sample {
    /// Sample to `width × height` (each at least 1).
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width: width.max(1),
            height: height.max(1),
            offset_ppm: [500_000; 2],
        }
    }

    /// Take the sample at the fraction `(x, y)` of each output pixel
    /// instead of its centre: `0.0` is the pixel's left (top) edge,
    /// `0.5` the centre (the default), `1.0` its right (bottom) edge.
    /// Output index `k` then copies source index
    /// `⌈(k + offset) · S / D⌉ − 1` (clamped into the picture), so a
    /// 3 : 1 reduction with offset `0.0` keeps the first pixel of every
    /// three and with `1.0` the last. Values are clamped to `[0, 1]`.
    pub fn with_offset(mut self, x: f32, y: f32) -> Self {
        let ppm = |v: f32| {
            if v.is_finite() {
                (v.clamp(0.0, 1.0) as f64 * PPM as f64).round() as u32
            } else {
                500_000
            }
        };
        self.offset_ppm = [ppm(x), ppm(y)];
        self
    }

    /// The sample position inside an output pixel, per axis (`0.5` is
    /// the centre).
    pub fn offset(&self) -> (f32, f32) {
        (
            self.offset_ppm[0] as f32 / PPM as f32,
            self.offset_ppm[1] as f32 / PPM as f32,
        )
    }

    /// The source index output index `x` of `out` copies from `src`
    /// when the sample is taken at the pixel centre.
    pub fn source_index(x: u32, out: u32, src: u32) -> u32 {
        Self::source_index_at(x, out, src, 500_000)
    }

    /// [`source_index`](Self::source_index) for a sample taken
    /// `offset_ppm` millionths into the output pixel:
    /// `⌈(x + offset) · src / out⌉ − 1` in exact integer arithmetic.
    fn source_index_at(x: u32, out: u32, src: u32, offset_ppm: u32) -> u32 {
        let num = (x as u128 * PPM as u128 + offset_ppm as u128) * src as u128;
        let den = PPM as u128 * out.max(1) as u128;
        let idx = if num == 0 { 0 } else { (num - 1) / den };
        (idx as u64).min(src.saturating_sub(1) as u64) as u32
    }
}

/// Point-sample every image plane of a `sw × sh` picture in `fmt` to
/// `w × h`, each plane on its own grid (a subsampled chroma plane goes
/// from its own extent to its own extent). Whole sample positions are
/// copied, so any storage is taken as it is.
pub(crate) fn sample_planes(
    input: &VideoFrame,
    fmt: PixelFormat,
    (sw, sh): (u32, u32),
    (w, h): (u32, u32),
    offset_ppm: [u32; 2],
) -> Result<VideoFrame, Error> {
    let mut planes = Vec::with_capacity(input.planes.len());
    for (idx, src) in input.planes.iter().enumerate() {
        let (Some(sg), Some(dg)) = (
            layout::plane_geometry(fmt, idx, sw, sh),
            layout::plane_geometry(fmt, idx, w, h),
        ) else {
            return Err(Error::unsupported(format!(
                "oxideav-image-filter: Sample does not take {fmt:?}"
            )));
        };
        let bpp = sg.position_bytes;
        let cols: Vec<usize> = (0..dg.width)
            .map(|x| Sample::source_index_at(x, dg.width, sg.width, offset_ppm[0]) as usize * bpp)
            .collect();
        let stride = dg.row_bytes;
        let mut data = Vec::with_capacity(stride * dg.height as usize);
        for y in 0..dg.height {
            let sy = Sample::source_index_at(y, dg.height, sg.height, offset_ppm[1]) as usize;
            let row = &src.data[sy * src.stride..];
            for &c in &cols {
                data.extend_from_slice(&row[c..c + bpp]);
            }
        }
        planes.push(VideoPlane { stride, data });
    }
    Ok(VideoFrame {
        pts: input.pts,
        planes,
    })
}

impl PixelFilter for Sample {
    /// Every byte-addressable layout: positions are copied whole.
    fn accepted_formats(&self) -> &'static [PixelFormat] {
        layout::BYTE_ADDRESSABLE
    }

    fn apply_pixels(
        &self,
        input: &VideoFrame,
        params: VideoStreamParams,
    ) -> Result<VideoFrame, Error> {
        sample_planes(
            input,
            params.format,
            (params.width, params.height),
            (self.width, self.height),
            self.offset_ppm,
        )
    }
}

/// `(first source index, weights)` of each output index along one axis.
fn box_weights(src: u32, out: u32) -> Vec<(usize, Vec<f64>)> {
    let scale = src as f64 / out as f64;
    (0..out)
        .map(|x| {
            let (a, b) = (x as f64 * scale, (x + 1) as f64 * scale);
            let first = a.floor() as usize;
            let last = ((b.ceil() as usize).max(first + 1)).min(src as usize);
            let w = (first..last)
                .map(|i| (b.min(i as f64 + 1.0) - a.max(i as f64)).max(0.0) / scale)
                .collect();
            (first, w)
        })
        .collect()
}

/// Box-average to `width × height`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scale {
    /// Output width.
    pub width: u32,
    /// Output height.
    pub height: u32,
}

impl Scale {
    /// Scale to `width × height` (each at least 1).
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width: width.max(1),
            height: height.max(1),
        }
    }
}

impl PixelFilter for Scale {
    fn accepted_formats(&self) -> &'static [PixelFormat] {
        layout::PACKED_8BIT_DEEP
    }

    fn apply_pixels(
        &self,
        input: &VideoFrame,
        params: VideoStreamParams,
    ) -> Result<VideoFrame, Error> {
        deep::run_any(input, params, |img| {
            let (sw, sh, ch) = (img.width(), img.height(), img.channels());
            let alpha = ch == 4;
            let (w, h) = (self.width, self.height);
            let xs = box_weights(sw, w);
            let ys = box_weights(sh, h);
            let s = img.samples();
            // Premultiplied accumulation when there is alpha.
            let at = |x: usize, y: usize, c: usize| -> f64 {
                let px = &s[(y * sw as usize + x) * ch..][..ch];
                if alpha && c < 3 {
                    px[c] as f64 * px[3] as f64
                } else {
                    px[c] as f64
                }
            };
            // Horizontal pass into a `w × sh` buffer.
            let mut mid = vec![0.0f64; w as usize * sh as usize * ch];
            for y in 0..sh as usize {
                for (x, (first, wts)) in xs.iter().enumerate() {
                    for c in 0..ch {
                        mid[(y * w as usize + x) * ch + c] = wts
                            .iter()
                            .enumerate()
                            .map(|(k, wt)| wt * at(first + k, y, c))
                            .sum();
                    }
                }
            }
            let mut out = deep::FloatImage::new(w, h, ch);
            for (y, (first, wts)) in ys.iter().enumerate() {
                for x in 0..w as usize {
                    let mut acc = [0.0f64; 4];
                    for (k, wt) in wts.iter().enumerate() {
                        let row = &mid[((first + k) * w as usize + x) * ch..][..ch];
                        for c in 0..ch {
                            acc[c] += wt * row[c];
                        }
                    }
                    let px = out.pixel_mut(x as u32, y as u32);
                    for c in 0..ch {
                        px[c] = if alpha && c < 3 {
                            if acc[3] > 0.0 { acc[c] / acc[3] } else { 0.0 }
                        } else {
                            acc[c]
                        } as f32;
                    }
                }
            }
            Ok(out)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boundary_centres_take_the_lower_pixel() {
        let idx: Vec<u32> = (0..4).map(|x| Sample::source_index(x, 35, 70)).collect();
        assert_eq!(idx, [0, 2, 4, 6]);
        assert_eq!(Sample::source_index(9, 19, 70), 34);
        assert_eq!(Sample::source_index(0, 200, 1), 0);
        // Measured offsets on a 10 → 3 and a 10 → 5 reduction.
        let at = |out: u32, ppm: u32| -> Vec<u32> {
            (0..out)
                .map(|x| Sample::source_index_at(x, out, 10, ppm))
                .collect()
        };
        assert_eq!(at(3, 500_000), [1, 4, 8]);
        assert_eq!(at(3, 250_000), [0, 4, 7]);
        assert_eq!(at(3, 750_000), [2, 5, 9]);
        assert_eq!(at(3, 0), [0, 3, 6]);
        assert_eq!(at(3, 1_000_000), [3, 6, 9]);
        assert_eq!(at(5, 0), [0, 1, 3, 5, 7]);
        assert_eq!(at(5, 1_000_000), [1, 3, 5, 7, 9]);
        assert_eq!(at(5, 500_100), [1, 3, 5, 7, 9]);
        assert_eq!(at(20, 250_000)[..6], [0, 0, 1, 1, 2, 2]);
        assert_eq!(
            Sample::new(3, 3).with_offset(0.25, 2.0).offset(),
            (0.25, 1.0)
        );
        let w = box_weights(4, 9);
        assert_eq!(w[2].0, 0);
        assert!((w[2].1[0] - 0.25).abs() < 1e-12 && (w[2].1[1] - 0.75).abs() < 1e-12);
    }
}
