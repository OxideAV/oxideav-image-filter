//! Hald colour lookup tables. A level L table stores L² values per
//! channel in an L³ by L³ image. Red changes fastest, followed by green
//! and then blue. Source alpha and timing pass through unchanged.
//!
//! [`HaldTable`] accepts an independent source size. [`HaldClut`] also
//! accepts the original same-size strip layout for compatibility.

use crate::{TwoInputPixelFilter, VideoStreamParams};
use oxideav_core::{Error, PixelFormat, VideoFrame, VideoPlane};

/// How to interpolate between entries of a [`HaldTable`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum HaldInterpolation {
    /// Read the closest lattice point.
    Nearest,
    /// Blend the eight corners of the enclosing cell.
    #[default]
    Trilinear,
    /// Blend the four corners of the containing tetrahedron.
    Tetrahedral,
}

/// Apply a standard Hald table on input 1 to a picture of any size on
/// input 0. Both inputs use the same pixel format.
///
/// ```
/// use oxideav_image_filter::{HaldTable, HaldInterpolation, TwoInputImageFilter};
/// # fn example(picture: &oxideav_core::VideoFrame, table: &oxideav_core::VideoFrame,
/// # params: oxideav_image_filter::VideoStreamParams) -> oxideav_core::Result<()> {
/// // A level 8 table has 64 entries per channel and a 512×512 raster.
/// let filter = HaldTable::new(8)?.with_interpolation(HaldInterpolation::Tetrahedral);
/// let graded = filter.apply_two(picture, table, params)?;
/// # Ok(()) }
/// ```
#[derive(Clone, Copy, Debug)]
pub struct HaldTable {
    grid: Grid,
    interpolation: HaldInterpolation,
}

impl HaldTable {
    /// Select a standard Hald level of at least two.
    pub fn new(level: u32) -> Result<Self, Error> {
        let side = level.checked_pow(3).filter(|_| level >= 2).ok_or_else(|| {
            Error::invalid("HaldTable: level must be at least 2 and its cube must fit u32")
        })?;
        Ok(Self {
            grid: Grid {
                side,
                points: level * level,
                rows_per_blue: level,
            },
            interpolation: HaldInterpolation::default(),
        })
    }

    /// Infer the level from a square table and verify the exact cube.
    pub fn from_size(width: u32, height: u32) -> Result<Self, Error> {
        if width == height
            && let Ok(table) = Self::new(f64::from(width).cbrt().round() as u32)
            && table.grid.side == width
        {
            return Ok(table);
        }
        Err(Error::invalid(format!(
            "HaldTable: expected a square with side L³ for L≥2, got {width}x{height}"
        )))
    }

    /// Set the interpolation method. The default is trilinear.
    pub fn with_interpolation(mut self, interpolation: HaldInterpolation) -> Self {
        self.interpolation = interpolation;
        self
    }

    pub(crate) fn legacy(side: u32) -> Result<Self, Error> {
        let points = side.isqrt();
        if points < 2 || points * points != side {
            return Err(Error::invalid(
                "HaldClut: expected an L² by L² strip table, L≥2",
            ));
        }
        Ok(Self {
            grid: Grid {
                side,
                points,
                rows_per_blue: 0,
            },
            interpolation: HaldInterpolation::default(),
        })
    }
}

/// Same-size colour grading. For a table smaller or larger than the
/// source, construct a [`HaldTable`] instead.
#[derive(Clone, Copy, Debug, Default)]
pub struct HaldClut;

impl HaldClut {
    /// Construct a stateless Hald CLUT applier.
    pub fn new() -> Self {
        Self
    }
}

#[derive(Clone, Copy, Debug)]
struct Grid {
    side: u32,
    points: u32,
    // A legacy strip stores all blue slices next to one another.
    rows_per_blue: u32,
}

impl Grid {
    #[inline]
    fn xy(self, [r, g, b]: [u32; 3]) -> (u32, u32) {
        let l = self.rows_per_blue;
        if l == 0 {
            (r + b * self.points, g)
        } else {
            // Split the green index at a row boundary. Each blue
            // slice occupies exactly L complete rows.
            (r + (g % l) * self.points, g / l + b * l)
        }
    }

    fn scale(self, v: f32) -> f32 {
        if v.is_nan() {
            0.0
        } else {
            v.clamp(0., 1.) * (self.points - 1) as f32
        }
    }
}

type Colour = [f32; 3];

#[inline]
fn mix(a: Colour, b: Colour, t: f32) -> Colour {
    std::array::from_fn(|i| a[i] * (1. - t) + b[i] * t)
}

impl HaldTable {
    #[inline]
    fn sample(self, coord: Colour, fetch: impl Fn(u32, u32) -> Colour) -> Colour {
        let at = |index| {
            let (x, y) = self.grid.xy(index);
            fetch(x, y)
        };
        if self.interpolation == HaldInterpolation::Nearest {
            return at(coord.map(|v| v.round() as u32));
        }
        let low = coord.map(|v| v as u32);
        let high = low.map(|v| (v + 1).min(self.grid.points - 1));
        let frac: Colour = std::array::from_fn(|i| coord[i] - low[i] as f32);
        if self.interpolation == HaldInterpolation::Tetrahedral {
            // Sort the fractional coordinates. The enclosing simplex
            // walks from the low vertex to the high one in this order.
            let mut axes = [0, 1, 2];
            for (i, j) in [(0, 1), (1, 2), (0, 1)] {
                if frac[axes[i]] < frac[axes[j]] {
                    axes.swap(i, j);
                }
            }
            let [a, b, c] = axes;
            let mut next = low;
            next[a] = high[a];
            let p1 = at(next);
            next[b] = high[b];
            let (p0, p2, p3) = (at(low), at(next), at(high));
            return std::array::from_fn(|i| {
                p0[i] * (1. - frac[a])
                    + p1[i] * (frac[a] - frac[b])
                    + p2[i] * (frac[b] - frac[c])
                    + p3[i] * frac[c]
            });
        }
        let row = |g, b| mix(at([low[0], g, b]), at([high[0], g, b]), frac[0]);
        let slice = |b| mix(row(low[1], b), row(high[1], b), frac[1]);
        mix(slice(low[2]), slice(high[2]), frac[2])
    }

    fn apply_float(
        self,
        src: &VideoFrame,
        dst: &VideoFrame,
        params: VideoStreamParams,
    ) -> Result<VideoFrame, Error> {
        use crate::deep::FloatImage;
        let mut img = FloatImage::from_frame(src, params)?;
        let cube = FloatImage::from_frame(dst, self.dst_params(params))?;
        let fetch = |x, y| {
            let p = cube.pixel(x, y);
            [p[0], p[1], p[2]]
        };
        img.map_pixels_in_place(|px| {
            let colour = self.sample([px[0], px[1], px[2]].map(|v| self.grid.scale(v)), fetch);
            px[..3].copy_from_slice(&colour);
        });
        Ok(img.into_frame(src.pts))
    }

    fn apply_bytes<const C: usize>(
        self,
        src: &VideoFrame,
        dst: &VideoFrame,
        params: VideoStreamParams,
    ) -> VideoFrame {
        let stride = params.width as usize * C;
        let input = &src.planes[0];
        let table = &dst.planes[0];
        let mut data = vec![0; stride * params.height as usize];
        let lut: [_; 256] =
            std::array::from_fn(|v| v as f32 * (self.grid.points - 1) as f32 / 255.);
        let fetch = |x: u32, y: u32| {
            let index = y as usize * table.stride + x as usize * C;
            let pixel = &table.data[index..index + 3];
            [pixel[0], pixel[1], pixel[2]].map(f32::from)
        };
        crate::exec::par_rows(&mut data, stride, |y, row| {
            let base = y * input.stride;
            let source = &input.data[base..base + stride];
            for (p, q) in source
                .as_chunks::<C>()
                .0
                .iter()
                .zip(row.as_chunks_mut::<C>().0)
            {
                let colour = self.sample([p[0], p[1], p[2]].map(|v| lut[v as usize]), fetch);
                q[..3].copy_from_slice(&colour.map(|v| v.round() as u8));
                if C == 4 {
                    q[3] = p[3];
                }
            }
        });
        VideoFrame {
            pts: src.pts,
            planes: vec![VideoPlane { stride, data }],
        }
    }
}

impl TwoInputPixelFilter for HaldTable {
    fn accepted_formats(&self) -> &'static [PixelFormat] {
        crate::layout::PACKED_RGB_DEEP
    }
    fn dst_params(&self, params: VideoStreamParams) -> VideoStreamParams {
        VideoStreamParams {
            width: self.grid.side,
            height: self.grid.side,
            ..params
        }
    }
    fn apply_two_pixels(
        &self,
        src: &VideoFrame,
        dst: &VideoFrame,
        params: VideoStreamParams,
    ) -> Result<VideoFrame, Error> {
        match params.format {
            PixelFormat::Rgb24 => Ok(self.apply_bytes::<3>(src, dst, params)),
            PixelFormat::Rgba => Ok(self.apply_bytes::<4>(src, dst, params)),
            PixelFormat::RgbF32Le | PixelFormat::RgbaF32Le => self.apply_float(src, dst, params),
            _ => Err(Error::unsupported("HaldTable requires packed RGB or RGBA")),
        }
    }
}

impl TwoInputPixelFilter for HaldClut {
    fn accepted_formats(&self) -> &'static [PixelFormat] {
        crate::layout::PACKED_RGB_DEEP
    }
    fn apply_two_pixels(
        &self,
        src: &VideoFrame,
        dst: &VideoFrame,
        params: VideoStreamParams,
    ) -> Result<VideoFrame, Error> {
        if params.width != params.height {
            return Err(Error::invalid("HaldClut: table must be square"));
        }
        // Preserve the old same-size strip API, including ambiguous sizes
        // like 64. HaldTable always selects the standard layout.
        let filter = HaldTable::legacy(params.width)
            .or_else(|_| HaldTable::from_size(params.width, params.height))?;
        filter.apply_two_pixels(src, dst, params)
    }
}
/// Build an identity Hald CLUT image of level `L` in `Rgb24` /
/// `Rgba`. Exposed for tests + downstream identity-pipeline scaffolding.
// Internal test-support LUT builder, not part of the stable filter API.
#[doc(hidden)]
pub fn build_identity_hald(l: u32, has_alpha: bool) -> (VideoFrame, u32) {
    let l = l.max(2);
    let side = l * l;
    let bpp = if has_alpha { 4 } else { 3 };
    let stride = (side as usize) * bpp;
    let mut data = vec![0u8; stride * side as usize];
    for cb in 0..l {
        for cg in 0..l {
            for cr in 0..l {
                let x = cr + (cb % l) * l;
                let y = cg + (cb / l) * l;
                let r = (cr * 255 / (l - 1)) as u8;
                let g = (cg * 255 / (l - 1)) as u8;
                let b = (cb * 255 / (l - 1)) as u8;
                let base = (y as usize) * stride + (x as usize) * bpp;
                data[base] = r;
                data[base + 1] = g;
                data[base + 2] = b;
                if has_alpha {
                    data[base + 3] = 255;
                }
            }
        }
    }
    let frame = VideoFrame {
        pts: None,
        planes: vec![VideoPlane { stride, data }],
    };
    (frame, side)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TwoInputImageFilter;

    #[test]
    fn identity_hald_clut_passes_input_through() {
        let l = 8u32;
        let (clut, side) = build_identity_hald(l, false);
        // Make a small RGB input where each pixel hits a distinct cube
        // sample. Use a 4×4 input and the 64×64 identity CLUT; both
        // ports must agree on shape per the trait contract, so mock
        // both at the CLUT's 64×64 shape.
        let w = side;
        let h = side;
        let mut data = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                data.extend_from_slice(&[
                    ((x * 255) / (w - 1)) as u8,
                    ((y * 255) / (h - 1)) as u8,
                    (((x + y) % 256) as u8),
                ]);
            }
        }
        let input = VideoFrame {
            pts: None,
            planes: vec![VideoPlane {
                stride: (w * 3) as usize,
                data,
            }],
        };
        let p = VideoStreamParams {
            format: PixelFormat::Rgb24,
            width: w,
            height: h,
        };
        let out = HaldClut::new().apply_two(&input, &clut, p).unwrap();
        // For an identity Hald CLUT every input ⇒ output (within
        // round-off).
        let mut max_err = 0i32;
        for (a, b) in input.planes[0].data.iter().zip(out.planes[0].data.iter()) {
            let d = (*a as i32 - *b as i32).abs();
            if d > max_err {
                max_err = d;
            }
        }
        assert!(
            max_err <= 2,
            "identity CLUT should be near-identity, max err = {max_err}"
        );
    }

    #[test]
    fn negative_clut_inverts_colour() {
        // Build an identity-then-inverted CLUT: every cube cell stores
        // the COMPLEMENT of its position. Output should be 255 - input.
        let l = 4u32;
        let side = l * l;
        let bpp = 3usize;
        let stride = (side as usize) * bpp;
        let mut data = vec![0u8; stride * side as usize];
        for cb in 0..l {
            for cg in 0..l {
                for cr in 0..l {
                    let x = cr + (cb % l) * l;
                    let y = cg + (cb / l) * l;
                    let r = 255 - (cr * 255 / (l - 1)) as u8;
                    let g = 255 - (cg * 255 / (l - 1)) as u8;
                    let b = 255 - (cb * 255 / (l - 1)) as u8;
                    let base = (y as usize) * stride + (x as usize) * bpp;
                    data[base] = r;
                    data[base + 1] = g;
                    data[base + 2] = b;
                }
            }
        }
        let clut = VideoFrame {
            pts: None,
            planes: vec![VideoPlane { stride, data }],
        };
        // Test on a side×side input filled with mid-grey.
        let inp_data = vec![128u8; (side * side * 3) as usize];
        let input = VideoFrame {
            pts: None,
            planes: vec![VideoPlane {
                stride: (side * 3) as usize,
                data: inp_data,
            }],
        };
        let p = VideoStreamParams {
            format: PixelFormat::Rgb24,
            width: side,
            height: side,
        };
        let out = HaldClut::new().apply_two(&input, &clut, p).unwrap();
        // For input 128, output ≈ 255 - 128 = 127 (within ±2).
        for chunk in out.planes[0].data.chunks(3) {
            for &v in chunk {
                assert!(
                    (v as i32 - 127).abs() <= 2,
                    "expected ~127 from inverted CLUT, got {v}"
                );
            }
        }
    }

    #[test]
    fn rejects_non_square_clut() {
        let dst = VideoFrame {
            pts: None,
            planes: vec![VideoPlane {
                stride: 9,
                data: vec![0; 9 * 6],
            }],
        };
        let input = dst.clone();
        let p = VideoStreamParams {
            format: PixelFormat::Rgb24,
            width: 3,
            height: 6,
        };
        let err = HaldClut::new().apply_two(&input, &dst, p).unwrap_err();
        assert!(format!("{err}").contains("HaldClut"));
    }

    #[test]
    fn rejects_yuv() {
        let dst = VideoFrame {
            pts: None,
            planes: vec![VideoPlane {
                stride: 4,
                data: vec![0; 16],
            }],
        };
        let input = dst.clone();
        let p = VideoStreamParams {
            format: PixelFormat::Yuv420P,
            width: 4,
            height: 4,
        };
        let err = HaldClut::new().apply_two(&input, &dst, p).unwrap_err();
        assert!(format!("{err}").contains("HaldClut"));
    }

    #[test]
    fn alpha_preserved_on_rgba() {
        let l = 4u32;
        let (clut, side) = build_identity_hald(l, true);
        // Input filled with A varying.
        let mut data = Vec::with_capacity((side * side * 4) as usize);
        for i in 0..(side * side) {
            data.extend_from_slice(&[100, 50, 200, (i % 256) as u8]);
        }
        let input = VideoFrame {
            pts: None,
            planes: vec![VideoPlane {
                stride: (side * 4) as usize,
                data,
            }],
        };
        let p = VideoStreamParams {
            format: PixelFormat::Rgba,
            width: side,
            height: side,
        };
        let out = HaldClut::new().apply_two(&input, &clut, p).unwrap();
        for i in 0..(side * side) as usize {
            assert_eq!(out.planes[0].data[i * 4 + 3], (i % 256) as u8);
        }
    }
}
