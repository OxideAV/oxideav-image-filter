//! The resize operations built on top of [`Resize`]: output-extent
//! rules ([`ResizeGeometry`]), the fast preview reduction
//! ([`Thumbnail`]) and the unfiltered mesh-interpolating resize
//! ([`AdaptiveResize`]).
//!
//! # Output extent
//!
//! A request is a box `W × H` (either side optional), a pair of
//! percentages, or a pixel count, plus a fit rule and a condition. With
//! `s_w = W / w` and `s_h = H / h` for a `w × h` picture:
//!
//! - [`FitMode::Fit`] scales by `min(s_w, s_h)` — the largest picture
//!   of the same shape inside the box. A missing side is unconstrained.
//! - [`FitMode::Fill`] scales by `max(s_w, s_h)` — the smallest picture
//!   of the same shape covering the box. A missing side equals the
//!   given one.
//! - [`FitMode::Exact`] takes `W × H` as they are; a missing side keeps
//!   the picture's own.
//! - A percentage pair scales each axis on its own.
//! - An area `A` scales both axes by `√(A / (w·h))`.
//!
//! Every computed dimension is rounded to the nearest integer, halves
//! up (`⌊v + ½⌋`), and is at least 1. [`ResizeCondition::ShrinkOnly`]
//! keeps, per axis, the smaller of the computed and the original
//! dimension; [`ResizeCondition::EnlargeOnly`] the larger. A percentage
//! request ignores the condition. These rules were measured on a
//! black-box resizer's geometry argument (192 request × extent cases,
//! `tests/resize_modes.rs` holds them tool-free); the one deliberate
//! difference is the floor of 1 where that tool reports an error for a
//! dimension that rounds to 0.

use oxideav_core::{Error, PixelFormat, VideoFrame};

use crate::{PixelFilter, ResampleFilter, Resize, VideoStreamParams, deep, exec, layout};

/// How a requested box relates to the output extent.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FitMode {
    /// Largest same-shape picture inside the box.
    #[default]
    Fit,
    /// Smallest same-shape picture covering the box.
    Fill,
    /// The box itself; the shape is not kept.
    Exact,
}

/// When a resize is carried out at all.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ResizeCondition {
    /// Always.
    #[default]
    Always,
    /// Only make a dimension smaller.
    ShrinkOnly,
    /// Only make a dimension larger.
    EnlargeOnly,
}

/// What the numbers of a [`ResizeGeometry`] mean.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Request {
    /// A box in pixels.
    Pixels(Option<f64>, Option<f64>),
    /// Per-axis percentages.
    Percent(f64, f64),
    /// A pixel count.
    Area(f64),
}

/// A resize request resolved against a picture's extent — see the
/// [module documentation](self) for the rules.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResizeGeometry {
    request: Request,
    mode: FitMode,
    condition: ResizeCondition,
}

impl ResizeGeometry {
    fn of(request: Request, mode: FitMode) -> Self {
        Self {
            request,
            mode,
            condition: ResizeCondition::Always,
        }
    }

    /// The largest same-shape picture inside `width × height`.
    pub fn fit(width: u32, height: u32) -> Self {
        Self::of(
            Request::Pixels(Some(width as f64), Some(height as f64)),
            FitMode::Fit,
        )
    }

    /// The smallest same-shape picture covering `width × height`.
    pub fn fill(width: u32, height: u32) -> Self {
        Self::of(
            Request::Pixels(Some(width as f64), Some(height as f64)),
            FitMode::Fill,
        )
    }

    /// Exactly `width × height`.
    pub fn exact(width: u32, height: u32) -> Self {
        Self::of(
            Request::Pixels(Some(width as f64), Some(height as f64)),
            FitMode::Exact,
        )
    }

    /// `width` wide, the height following the shape.
    pub fn width(width: u32) -> Self {
        Self::of(Request::Pixels(Some(width as f64), None), FitMode::Fit)
    }

    /// `height` high, the width following the shape.
    pub fn height(height: u32) -> Self {
        Self::of(Request::Pixels(None, Some(height as f64)), FitMode::Fit)
    }

    /// `x` percent of the width and `y` percent of the height.
    pub fn percent(x: f64, y: f64) -> Self {
        Self::of(Request::Percent(x, y), FitMode::Fit)
    }

    /// About `pixels` pixels in all, the shape kept.
    pub fn area(pixels: f64) -> Self {
        Self::of(Request::Area(pixels), FitMode::Fit)
    }

    /// Change the fit rule of a box request.
    pub fn with_mode(mut self, mode: FitMode) -> Self {
        self.mode = mode;
        self
    }

    /// Resize only when it shrinks / only when it enlarges.
    pub fn with_condition(mut self, condition: ResizeCondition) -> Self {
        self.condition = condition;
        self
    }

    /// The fit rule.
    pub fn mode(&self) -> FitMode {
        self.mode
    }

    /// The condition.
    pub fn condition(&self) -> ResizeCondition {
        self.condition
    }

    /// Parse the compact text form: `W`, `xH`, `WxH`, `N%`, `X%xY%`,
    /// `N@`, followed by any of the flags `!` (exact), `^` (fill), `>`
    /// (shrink only), `<` (enlarge only). Numbers may carry a fraction.
    /// `None` when the text is not such a request.
    pub fn parse(text: &str) -> Option<Self> {
        let mut body = String::new();
        let (mut exact, mut fill, mut percent, mut area) = (false, false, false, false);
        let mut condition = ResizeCondition::Always;
        for c in text.trim().chars() {
            match c {
                '!' => exact = true,
                '^' => fill = true,
                '%' => percent = true,
                '@' => area = true,
                '>' => condition = ResizeCondition::ShrinkOnly,
                '<' => condition = ResizeCondition::EnlargeOnly,
                c if c.is_ascii_digit() || c == '.' || c == 'x' || c == 'X' => body.push(c),
                _ => return None,
            }
        }
        let number = |s: &str| -> Option<Option<f64>> {
            if s.is_empty() {
                return Some(None);
            }
            let v: f64 = s.parse().ok()?;
            (v.is_finite() && v > 0.0).then_some(Some(v))
        };
        let (w, h, has_x) = match body.split_once(['x', 'X']) {
            Some((a, b)) => (number(a)?, number(b)?, true),
            None => (number(&body)?, None, false),
        };
        if w.is_none() && h.is_none() {
            return None;
        }
        let mode = if exact {
            FitMode::Exact
        } else if fill {
            FitMode::Fill
        } else {
            FitMode::Fit
        };
        let request = if area {
            Request::Area(w.or(h)?)
        } else if percent {
            match (w, h, has_x) {
                (Some(p), None, false) => Request::Percent(p, p),
                (w, h, _) => Request::Percent(w.unwrap_or(100.0), h.unwrap_or(100.0)),
            }
        } else {
            Request::Pixels(w, h)
        };
        Some(Self {
            request,
            mode,
            condition,
        })
    }

    /// The output extent for a `src_width × src_height` picture.
    pub fn resolve(&self, src_width: u32, src_height: u32) -> (u32, u32) {
        let (sw, sh) = (src_width.max(1) as f64, src_height.max(1) as f64);
        let (mut w, mut h) = match self.request {
            Request::Percent(x, y) => (sw * x / 100.0, sh * y / 100.0),
            Request::Area(a) => {
                let s = (a / (sw * sh)).sqrt();
                (sw * s, sh * s)
            }
            Request::Pixels(rw, rh) => match self.mode {
                FitMode::Exact => (rw.unwrap_or(sw), rh.unwrap_or(sh)),
                FitMode::Fit => {
                    let s = match (rw, rh) {
                        (Some(w), Some(h)) => (w / sw).min(h / sh),
                        (Some(w), None) => w / sw,
                        (None, Some(h)) => h / sh,
                        (None, None) => 1.0,
                    };
                    (sw * s, sh * s)
                }
                FitMode::Fill => {
                    let (bw, bh) = match (rw, rh) {
                        (Some(w), Some(h)) => (w, h),
                        (Some(v), None) | (None, Some(v)) => (v, v),
                        (None, None) => (sw, sh),
                    };
                    let s = (bw / sw).max(bh / sh);
                    (sw * s, sh * s)
                }
            },
        };
        let round = |v: f64| -> f64 {
            if v.is_finite() {
                (v + 0.5).floor().clamp(1.0, u32::MAX as f64)
            } else {
                1.0
            }
        };
        w = round(w);
        h = round(h);
        if !matches!(self.request, Request::Percent(..)) {
            match self.condition {
                ResizeCondition::ShrinkOnly => {
                    w = w.min(sw);
                    h = h.min(sh);
                }
                ResizeCondition::EnlargeOnly => {
                    w = w.max(sw);
                    h = h.max(sh);
                }
                ResizeCondition::Always => {}
            }
        }
        (w as u32, h as u32)
    }
}

impl Resize {
    /// A resize whose output extent is `geometry` resolved against a
    /// `src_width × src_height` picture.
    pub fn for_geometry(geometry: &ResizeGeometry, src_width: u32, src_height: u32) -> Self {
        let (w, h) = geometry.resolve(src_width, src_height);
        Self::new(w, h)
    }
}

/// Fast reduction for previews: a large reduction is done in stages, a
/// cheap one first, so the cost of the final high-quality pass does not
/// grow with the size of the source.
///
/// With `f = min(w / W, h / H)` the smaller of the two reduction
/// factors:
///
/// 1. `f ≥ 5`: point-sample ([`Sample`](crate::Sample), pixel-centre
///    rule) to `4W × 4H`;
/// 2. `f ≥ 3`: average with the box filter
///    ([`ResampleFilter::Box`]) to `2W × 2H`;
/// 3. always: resize to `W × H` with [`ResampleFilter::LanczosSharp`].
///
/// An enlargement or a reduction below 3 : 1 is therefore a plain
/// `LanczosSharp` resize. The stage thresholds, the intermediate
/// extents and the final kernel were measured on a black-box resizer's
/// thumbnail operation (impulse responses and 600 × 600 noise reduced
/// by 2.5 : 1 … 49 : 1, equal and unequal factors per axis) and
/// reproduce it; unlike that operation the output keeps the depth of
/// the input. The stages hand each other unrounded samples, and on a
/// packed layout with alpha the colour is weighted by coverage through
/// all of them.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Thumbnail {
    /// Output width.
    pub width: u32,
    /// Output height.
    pub height: u32,
}

impl Thumbnail {
    /// A thumbnail of exactly `width × height` (each at least 1); see
    /// [`ResizeGeometry`] for a box that keeps the picture's shape.
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width: width.max(1),
            height: height.max(1),
        }
    }

    /// A thumbnail whose extent is `geometry` resolved against a
    /// `src_width × src_height` picture.
    pub fn for_geometry(geometry: &ResizeGeometry, src_width: u32, src_height: u32) -> Self {
        let (w, h) = geometry.resolve(src_width, src_height);
        Self::new(w, h)
    }
}

impl PixelFilter for Thumbnail {
    fn accepted_formats(&self) -> &'static [PixelFormat] {
        layout::BYTE_ADDRESSABLE_SAMPLED
    }

    fn apply_pixels(
        &self,
        input: &VideoFrame,
        params: VideoStreamParams,
    ) -> Result<VideoFrame, Error> {
        Resize::new(self.width, self.height)
            .with_filter(ResampleFilter::LanczosSharp)
            .staged()
            .apply_pixels(input, params)
    }
}

/// Resize by mesh interpolation, with no widening of the footprint on
/// reduction: detail stays crisp where a filtered resize would soften
/// it, at the price of aliasing once the reduction passes 2 : 1 (source
/// pixels between the read positions are not seen).
///
/// Output `(x, y)` reads the source at `((x + ½)·w/W − ½, (y + ½)·h/H −
/// ½)`, edge pixels replicated. The four pixels around that point —
/// `a` top-left, `b` top-right, `c` bottom-left, `d` bottom-right, the
/// point at fraction `(u, v)` inside them — are split into two
/// triangles along the diagonal whose end pixels are closer in
/// intensity (`a–d` when `|L(a) − L(d)| < |L(b) − L(c)|`, else `b–c`),
/// and every channel is the plane through the three corners of the
/// triangle the point falls in:
///
/// ```text
///   b–c split:  u + v ≤ 1:  a + (b − a)·u + (c − a)·v
///               else:       d + (c − d)·(1 − u) + (b − d)·(1 − v)
///   a–d split:  u ≥ v:      a + (b − a)·u + (d − b)·v
///               else:       a + (c − a)·v + (d − c)·u
/// ```
///
/// so an edge running along either diagonal is not smeared across it,
/// as the bilinear blend of all four pixels would. `L` is Rec. 709
/// luma on the stored samples (`0.212656 R + 0.715158 G + 0.072186 B`),
/// the sample itself for a grey picture.
///
/// With alpha the colour is interpolated weighted by coverage
/// (premultiplied) and divided by the interpolated alpha, so a
/// transparent pixel's colour does not leak. On opaque pictures the
/// result reproduces a black-box resizer's adaptive resize to within
/// binary32 rounding (`tests/magick_resize.rs`; random float pictures
/// agree to `1e-7`); with partial alpha that tool returns colour
/// divided by alpha without the weighting (constant grey 0.5 at alpha
/// 0.2 comes back as 2.5), which is not reproduced.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdaptiveResize {
    /// Output width.
    pub width: u32,
    /// Output height.
    pub height: u32,
}

impl AdaptiveResize {
    /// Resize to exactly `width × height` (each at least 1).
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width: width.max(1),
            height: height.max(1),
        }
    }

    /// The extent is `geometry` resolved against a `src_width ×
    /// src_height` picture.
    pub fn for_geometry(geometry: &ResizeGeometry, src_width: u32, src_height: u32) -> Self {
        let (w, h) = geometry.resolve(src_width, src_height);
        Self::new(w, h)
    }
}

impl PixelFilter for AdaptiveResize {
    fn accepted_formats(&self) -> &'static [PixelFormat] {
        layout::PACKED_8BIT_DEEP
    }

    fn apply_pixels(
        &self,
        input: &VideoFrame,
        params: VideoStreamParams,
    ) -> Result<VideoFrame, Error> {
        let (dw, dh) = (self.width as usize, self.height as usize);
        deep::run_any(input, params, |img| {
            let (sw, sh, ch) = (img.width() as usize, img.height() as usize, img.channels());
            let mut out = deep::FloatImage::new(dw as u32, dh as u32, ch);
            if sw == 0 || sh == 0 {
                return Ok(out);
            }
            let src = img.samples();
            let alpha = (ch == 4).then_some(3usize);
            let luma = |p: &[f32]| -> f32 {
                if ch >= 3 {
                    0.212_656 * p[0] + 0.715_158 * p[1] + 0.072_186 * p[2]
                } else {
                    p[0]
                }
            };
            // Per output column: left source column, right source column, fraction.
            let axis = |n: usize, s: usize| -> Vec<(usize, usize, f32)> {
                (0..n)
                    .map(|k| {
                        let pos = (k as f64 + 0.5) * s as f64 / n as f64 - 0.5;
                        let base = pos.floor();
                        let i0 = (base.max(0.0) as usize).min(s - 1);
                        let i1 = ((base + 1.0).max(0.0) as usize).min(s - 1);
                        (i0, i1, (pos - base) as f32)
                    })
                    .collect()
            };
            let cols = axis(dw, sw);
            let rows = axis(dh, sh);
            exec::par_rows(out.samples_mut(), (dw * ch).max(1), |y, line| {
                let (y0, y1, v) = rows[y];
                let top = &src[y0 * sw * ch..(y0 + 1) * sw * ch];
                let bottom = &src[y1 * sw * ch..(y1 + 1) * sw * ch];
                for (px, &(x0, x1, u)) in line.chunks_exact_mut(ch).zip(&cols) {
                    let a = &top[x0 * ch..x0 * ch + ch];
                    let b = &top[x1 * ch..x1 * ch + ch];
                    let c = &bottom[x0 * ch..x0 * ch + ch];
                    let d = &bottom[x1 * ch..x1 * ch + ch];
                    let along_ad = (luma(a) - luma(d)).abs() < (luma(b) - luma(c)).abs();
                    let plane = |a: f32, b: f32, c: f32, d: f32| -> f32 {
                        if along_ad {
                            if u >= v {
                                a + (b - a) * u + (d - b) * v
                            } else {
                                a + (c - a) * v + (d - c) * u
                            }
                        } else if u + v <= 1.0 {
                            a + (b - a) * u + (c - a) * v
                        } else {
                            d + (c - d) * (1.0 - u) + (b - d) * (1.0 - v)
                        }
                    };
                    match alpha {
                        None => {
                            for (i, o) in px.iter_mut().enumerate() {
                                *o = plane(a[i], b[i], c[i], d[i]);
                            }
                        }
                        Some(ai) => {
                            let cover = plane(a[ai], b[ai], c[ai], d[ai]);
                            for i in 0..ai {
                                px[i] = if cover > 1e-6 {
                                    plane(a[i] * a[ai], b[i] * b[ai], c[i] * c[ai], d[i] * d[ai])
                                        / cover
                                } else {
                                    plane(a[i], b[i], c[i], d[i])
                                };
                            }
                            px[ai] = cover;
                        }
                    }
                }
            });
            Ok(out)
        })
    }
}
