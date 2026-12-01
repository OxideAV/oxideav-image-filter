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

use crate::{PixelFilter, VideoStreamParams, layout};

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
    /// Every layout whose samples are magnitudes, each plane on its own
    /// grid.
    fn accepted_formats(&self) -> &'static [PixelFormat] {
        layout::BYTE_ADDRESSABLE_SAMPLED
    }

    fn apply_pixels(
        &self,
        input: &VideoFrame,
        params: VideoStreamParams,
    ) -> Result<VideoFrame, Error> {
        crate::resize::box_average(input, params, self.width, self.height)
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
    }
}
