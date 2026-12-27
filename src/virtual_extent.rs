//! Virtual pixels for every filter: what a neighbourhood reads past the
//! picture's border.
//!
//! The filters of this crate repeat the border pixel when a window
//! reaches outside the picture. [`WithVirtualPixel`] runs any of them
//! under another rule — tile, mirror, a constant colour, … (the
//! [`VirtualPixel`] set of the distortion engine): the picture is
//! extended by a margin filled under the rule, the filter runs on the
//! extended picture, and the margin is cut off again. With a margin at
//! least as wide as the filter's reach, every output pixel is exactly
//! what the filter would compute on an unbounded picture continued by
//! the rule.
//!
//! [`VirtualExtent`] is the first half on its own: a picture grown by a
//! margin of virtual pixels.

use crate::deep::{self, FloatImage};
use crate::distort_image::{VirtualPixel, colour_in_layout};
use crate::resample_engine::{EdgeColours, Source};
use crate::{ImageFilter, PixelFilter, VideoStreamParams, layout};
use oxideav_core::{Error, PixelFormat, VideoFrame};

/// The largest margin accepted, per side.
const MAX_MARGIN: u32 = 1 << 14;

/// `img` grown by `margin.0` columns on the left and on the right and
/// `margin.1` rows above and below, the new pixels read under `rule`.
/// `background` (normalised RGBA) is the colour of the rules that read
/// one; on a picture without alpha the transparent rule reads black.
pub fn extend(
    img: &FloatImage,
    rule: VirtualPixel,
    margin: (u32, u32),
    background: [f32; 4],
) -> FloatImage {
    let (w, h, ch) = (img.width(), img.height(), img.channels());
    let (mx, my) = (margin.0.min(MAX_MARGIN), margin.1.min(MAX_MARGIN));
    if w == 0 || h == 0 || (mx == 0 && my == 0) {
        return img.clone();
    }
    let colours = EdgeColours {
        background: colour_in_layout(background, ch),
        black: colour_in_layout([0.0, 0.0, 0.0, 1.0], ch),
        white: colour_in_layout([1.0, 1.0, 1.0, 1.0], ch),
        gray: colour_in_layout([0.5, 0.5, 0.5, 1.0], ch),
        transparent: [0.0; 4],
    };
    let alpha = img.has_alpha().then(|| ch - 1);
    let src = Source::new(
        img.samples(),
        w as usize,
        h as usize,
        ch,
        alpha,
        1.0,
        rule,
        colours,
    );
    let (ow, oh) = (w + 2 * mx, h + 2 * my);
    let mut out = FloatImage::new(ow, oh, ch);
    let row_len = ow as usize * ch;
    let inner = w as usize * ch;
    for (oy, row) in out.samples_mut().chunks_exact_mut(row_len).enumerate() {
        let y = oy as i64 - my as i64;
        let inside_row = y >= 0 && y < h as i64;
        if inside_row {
            // The picture's own row, copied whole.
            let at = y as usize * inner;
            let start = mx as usize * ch;
            row[start..start + inner].copy_from_slice(&img.samples()[at..at + inner]);
        }
        for (ox, px) in row.chunks_exact_mut(ch).enumerate() {
            let x = ox as i64 - mx as i64;
            if inside_row && x >= 0 && x < w as i64 {
                continue;
            }
            px.copy_from_slice(&src.at(x, y)[..ch]);
        }
    }
    out
}

/// A picture grown by a margin of virtual pixels: `margin.0` columns on
/// each side, `margin.1` rows above and below.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VirtualExtent {
    /// The rule the margin is read under.
    pub rule: VirtualPixel,
    /// Columns added on each side, rows added above and below.
    pub margin: (u32, u32),
    /// Colour of the rules that read a background (normalised RGBA).
    pub background: [f32; 4],
}

impl VirtualExtent {
    /// Grow by `margin` pixels on every side under `rule`; white
    /// background.
    pub fn new(rule: VirtualPixel, margin: u32) -> Self {
        Self {
            rule,
            margin: (margin.min(MAX_MARGIN), margin.min(MAX_MARGIN)),
            background: [1.0; 4],
        }
    }

    /// Separate horizontal and vertical margins.
    pub fn with_margins(mut self, columns: u32, rows: u32) -> Self {
        self.margin = (columns.min(MAX_MARGIN), rows.min(MAX_MARGIN));
        self
    }

    /// Set the background colour (normalised RGBA).
    pub fn with_background(mut self, rgba: [f32; 4]) -> Self {
        self.background = rgba;
        self
    }

    /// The extent of the result for a `width × height` input.
    pub fn output_extent(&self, width: u32, height: u32) -> (u32, u32) {
        (
            width.saturating_add(2 * self.margin.0),
            height.saturating_add(2 * self.margin.1),
        )
    }
}

impl PixelFilter for VirtualExtent {
    fn accepted_formats(&self) -> &'static [PixelFormat] {
        layout::PACKED_8BIT_DEEP
    }

    fn apply_pixels(
        &self,
        input: &VideoFrame,
        params: VideoStreamParams,
    ) -> Result<VideoFrame, Error> {
        deep::run_any(input, params, |img| {
            Ok(extend(&img, self.rule, self.margin, self.background))
        })
    }
}

/// A filter run under a virtual-pixel rule: the picture is extended by
/// `margin` under the rule, filtered, and cut back to its extent.
///
/// The wrapped filter must keep the picture's extent and layout (a
/// blur, a convolution, a rank or morphology filter, a spread, …);
/// one that does not is refused with a typed error. Choose the margin
/// at least as wide as the filter's reach (the radius of its window):
/// a narrower one lets the filter's own edge handling show at the
/// border of the extended picture.
///
/// ```
/// use oxideav_image_filter::deep::FloatImage;
/// use oxideav_image_filter::{Blur, VirtualPixel, WithVirtualPixel};
///
/// let picture = FloatImage::new(32, 24, 3);
/// // A blur that wraps round the picture's edges (a seamless tile
/// // stays seamless).
/// let tiled = WithVirtualPixel::new(Blur::new(4).with_sigma(2.0), VirtualPixel::Tile, 4);
/// let out = tiled.apply_float(&picture)?;
/// assert_eq!((out.width(), out.height()), (32, 24));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct WithVirtualPixel<F> {
    /// The filter that runs on the extended picture.
    pub filter: F,
    /// How the picture continues past its border.
    pub extent: VirtualExtent,
}

impl<F: ImageFilter> WithVirtualPixel<F> {
    /// `filter` under `rule`, the picture extended by `margin` pixels on
    /// every side.
    pub fn new(filter: F, rule: VirtualPixel, margin: u32) -> Self {
        Self {
            filter,
            extent: VirtualExtent::new(rule, margin),
        }
    }

    /// Separate horizontal and vertical margins.
    pub fn with_margins(mut self, columns: u32, rows: u32) -> Self {
        self.extent = self.extent.with_margins(columns, rows);
        self
    }

    /// Set the background colour (normalised RGBA).
    pub fn with_background(mut self, rgba: [f32; 4]) -> Self {
        self.extent = self.extent.with_background(rgba);
        self
    }

    /// The operation on a float picture.
    pub fn apply_float(&self, img: &FloatImage) -> Result<FloatImage, Error> {
        let (w, h) = (img.width(), img.height());
        let grown = extend(
            img,
            self.extent.rule,
            self.extent.margin,
            self.extent.background,
        );
        let params = grown.params();
        let out = self.filter.apply(&grown.into_frame(None), params)?;
        // The filter's result, which must still be the extended picture.
        let kept = self
            .filter
            .output_pixel_format(params.format)
            .is_none_or(|f| f == params.format);
        let filtered = if kept {
            FloatImage::from_frame(&out, params).ok()
        } else {
            None
        }
        .ok_or_else(|| {
            Error::unsupported(
                "oxideav-image-filter: a virtual-pixel rule needs a filter that keeps the \
                 picture's extent and layout",
            )
        })?;
        if w == 0 || h == 0 {
            return Ok(filtered);
        }
        let (mx, my) = (
            (filtered.width() - w) as usize / 2,
            (filtered.height() - h) as usize / 2,
        );
        let ch = filtered.channels();
        let stride = filtered.width() as usize * ch;
        let mut data = Vec::with_capacity(w as usize * h as usize * ch);
        for row in filtered
            .samples()
            .chunks_exact(stride)
            .skip(my)
            .take(h as usize)
        {
            data.extend_from_slice(&row[mx * ch..(mx + w as usize) * ch]);
        }
        FloatImage::from_samples(w, h, ch, data)
    }
}

impl<F: ImageFilter> PixelFilter for WithVirtualPixel<F> {
    fn accepted_formats(&self) -> &'static [PixelFormat] {
        layout::PACKED_8BIT_DEEP
    }

    fn apply_pixels(
        &self,
        input: &VideoFrame,
        params: VideoStreamParams,
    ) -> Result<VideoFrame, Error> {
        deep::run_any(input, params, |img| self.apply_float(&img))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Blur, Convolve, Resize, Statistic, StatisticOp};

    fn ramp(w: u32, h: u32, ch: usize) -> FloatImage {
        let mut img = FloatImage::new(w, h, ch);
        for y in 0..h {
            for x in 0..w {
                for (c, v) in img.pixel_mut(x, y).iter_mut().enumerate() {
                    *v = ((x * 7 + y * 13 + c as u32 * 29) % 32) as f32 / 31.0;
                }
            }
        }
        img
    }

    #[test]
    fn the_margin_follows_each_rule() {
        let img = ramp(4, 3, 3);
        let at = |o: &FloatImage, x: i64, y: i64| o.pixel((x + 5) as u32, (y + 4) as u32).to_vec();
        let src = |x: u32, y: u32| img.pixel(x, y).to_vec();
        let grow = |rule| extend(&img, rule, (5, 4), [0.2, 0.4, 0.6, 1.0]);
        // The picture itself is untouched under every rule.
        for rule in [
            VirtualPixel::Edge,
            VirtualPixel::Tile,
            VirtualPixel::Mirror,
            VirtualPixel::Black,
            VirtualPixel::Random,
            VirtualPixel::Dither,
            VirtualPixel::CheckerTile,
        ] {
            let o = grow(rule);
            assert_eq!((o.width(), o.height()), (14, 11));
            for y in 0..3 {
                for x in 0..4 {
                    assert_eq!(at(&o, x as i64, y as i64), src(x, y), "{rule:?}");
                }
            }
        }
        let o = grow(VirtualPixel::Edge);
        assert_eq!(at(&o, -3, 1), src(0, 1));
        assert_eq!(at(&o, 6, -2), src(3, 0));
        let o = grow(VirtualPixel::Tile);
        assert_eq!(at(&o, -1, 0), src(3, 0));
        assert_eq!(at(&o, 5, 4), src(1, 1));
        let o = grow(VirtualPixel::Mirror);
        assert_eq!(at(&o, -1, 0), src(0, 0));
        assert_eq!(at(&o, -2, -1), src(1, 0));
        assert_eq!(at(&o, 4, 3), src(3, 2));
        let o = grow(VirtualPixel::Black);
        assert_eq!(at(&o, -1, 1), [0.0, 0.0, 0.0]);
        let o = grow(VirtualPixel::Background);
        assert_eq!(at(&o, 8, 6), [0.2, 0.4, 0.6]);
        let o = grow(VirtualPixel::HorizontalTile);
        assert_eq!(at(&o, -1, 1), src(3, 1));
        assert_eq!(at(&o, 1, -1), [0.2, 0.4, 0.6]);
        // Transparent on a picture with alpha.
        let rgba = ramp(4, 3, 4);
        let o = extend(&rgba, VirtualPixel::Transparent, (1, 1), [1.0; 4]);
        assert_eq!(o.pixel(0, 0), [0.0; 4]);
    }

    /// The edge rule is what the filters do by themselves.
    #[test]
    fn the_edge_rule_changes_nothing() {
        let img = ramp(17, 11, 3);
        let p = img.params();
        let blur = Blur::new(3).with_sigma(1.5);
        let plain =
            FloatImage::from_frame(&blur.apply(&img.clone().into_frame(None), p).unwrap(), p)
                .unwrap();
        let ruled = WithVirtualPixel::new(blur, VirtualPixel::Edge, 3)
            .apply_float(&img)
            .unwrap();
        for (a, b) in plain.samples().iter().zip(ruled.samples()) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
    }

    /// A box mean under the tile rule is the circular mean; under the
    /// mirror rule a flat-gradient picture keeps its border values
    /// reflected; under black the border darkens.
    #[test]
    fn a_window_reads_the_rule_past_the_border() {
        let img = ramp(9, 7, 1);
        let mean = || Convolve::new(3, vec![1.0 / 9.0; 9]).unwrap();
        let circular = |x: i64, y: i64| {
            let mut s = 0.0;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    s += img.pixel((x + dx).rem_euclid(9) as u32, (y + dy).rem_euclid(7) as u32)[0];
                }
            }
            s / 9.0
        };
        let tiled = WithVirtualPixel::new(mean(), VirtualPixel::Tile, 1)
            .apply_float(&img)
            .unwrap();
        for y in 0..7 {
            for x in 0..9 {
                let got = tiled.pixel(x, y)[0];
                assert!(
                    (got - circular(x as i64, y as i64)).abs() < 1e-5,
                    "({x}, {y})"
                );
            }
        }
        // Black past the border: the corner keeps four of nine taps.
        let white = FloatImage::from_samples(5, 5, 1, vec![1.0; 25]).unwrap();
        let dark = WithVirtualPixel::new(mean(), VirtualPixel::Black, 1)
            .apply_float(&white)
            .unwrap();
        assert!((dark.pixel(0, 0)[0] - 4.0 / 9.0).abs() < 1e-5);
        assert!((dark.pixel(2, 0)[0] - 6.0 / 9.0).abs() < 1e-5);
        assert!((dark.pixel(2, 2)[0] - 1.0).abs() < 1e-5);
        // A rank filter too: the maximum over a white margin is white.
        let lit = WithVirtualPixel::new(
            Statistic::new(StatisticOp::Max, 3, 3),
            VirtualPixel::White,
            1,
        )
        .apply_float(&ramp(6, 6, 3))
        .unwrap();
        for x in 0..6 {
            assert_eq!(lit.pixel(x, 0), [1.0, 1.0, 1.0]);
        }
    }

    #[test]
    fn eight_bit_frames_and_extent_changing_filters() {
        use oxideav_core::VideoPlane;
        let params = VideoStreamParams {
            format: PixelFormat::Rgb24,
            width: 8,
            height: 6,
        };
        let frame = VideoFrame {
            pts: Some(9),
            planes: vec![VideoPlane {
                stride: 24,
                data: (0..8 * 6 * 3).map(|i| (i * 5 % 256) as u8).collect(),
            }],
        };
        let out = WithVirtualPixel::new(Blur::new(2), VirtualPixel::Mirror, 2)
            .apply(&frame, params)
            .unwrap();
        assert_eq!(out.pts, Some(9));
        assert_eq!(out.planes[0].data.len(), 8 * 6 * 3);
        let grown = VirtualExtent::new(VirtualPixel::Tile, 3)
            .with_margins(3, 1)
            .apply(&frame, params)
            .unwrap();
        assert_eq!(grown.planes[0].data.len(), 14 * 8 * 3);
        // Tiled: the first margin pixel of row 1 is the last pixel of
        // the picture's row 0.
        assert_eq!(
            grown.planes[0].data[14 * 3 + 2 * 3..14 * 3 + 3 * 3],
            frame.planes[0].data[7 * 3..8 * 3]
        );
        // A resize does not keep the extent.
        let err = WithVirtualPixel::new(Resize::new(4, 4), VirtualPixel::Mirror, 2)
            .apply(&frame, params)
            .unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)), "{err:?}");
    }
}
