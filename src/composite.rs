//! Compositing: Porter–Duff, the arithmetic and lighting blends, the
//! channel / colour-component copies, the map-driven operators and the
//! placement semantics of `-compose … -composite` (issue #9).
//!
//! The engine works on straight-alpha RGBA in binary32 (every layout
//! reaches it through the float hop) and was fixed black-box against the
//! `magick` binary (7.1.2 Q16-HDRI): `tests/magick_composite.rs` runs
//! every operator on two pictures with partial alpha and holds PSNR ≥
//! 45 dB. ImageMagick's own conventions, as measured:
//!
//! - the "mathematical" blends (`Multiply`, `Screen`, `Overlay`,
//!   `Darken`, …) form the union alpha `Sa + Da − Sa·Da` and the
//!   **premultiplied** colour `Sa·Da·B(Sc, Dc) + Sa·(1 − Da)·Sc +
//!   Da·(1 − Sa)·Dc`, which is stored as the straight colour without
//!   dividing by the alpha;
//! - the Porter–Duff operators follow their classic premultiplied
//!   algebra and do un-premultiply (`Over`, `Xor`, …);
//! - `In` / `Out` / `Atop` / `Xor` store their premultiplied colour;
//! - outside the overlay the source is transparent and the operator
//!   still applies (`compose:outside-overlay` = true); with
//!   [`Composite::with_outside_overlay`]`(false)` the destination is
//!   left as it is there.
//!
//! - `Difference`, `Exclusion`, `PegtopLight`, `Stamp`, `Negate`,
//!   `SoftBurn`, `SoftDodge` and `Freeze` each fold partial alpha in a
//!   way of their own, and `LinearDodge` / `LinearLight` clamp their
//!   blend before folding; these were fitted on a grid of `(Sc, Sa, Dc,
//!   Da)` probes and are stated beside the code in `Composite::pixel`.
//!
//! - `DivideDst` / `DivideSrc`, `ModulusAdd` / `ModulusSubtract`,
//!   `Reflect`, `HardMix` and `Blend` fold partial alpha as measured on
//!   the same probe grid (rules beside the code);
//! - `Hue`, `Saturate`, `Luminize`, `Colorize` and `Modulate` work in the
//!   hexagonal hue–chroma–luma model (chroma `max − min`, Rec. 601
//!   luma) and do not blend the colour by coverage;
//! - the map operators (`Displace`, `Distort`, `Blur`) take their scale
//!   from the arguments, half the map's extent by default for the first
//!   two.
//!
//! Five operators are defined here by their own mathematics, because the
//! validator build's result is degenerate; the live test reports them
//! without asserting: `SoftLight` (the validator returns white for
//! mid-grey on mid-grey; the piecewise soft-light curve it applies under
//! the name `PegtopLight` is kept for `SoftLight` too),
//! `DarkenIntensity` / `LightenIntensity` (an empty picture and a fully
//! transparent one there; here the whole pixel of lower / higher
//! intensity), `Rmse` (the blue difference weighted by a third there;
//! the root mean square of the three here) and `Threshold` (its
//! arguments are ignored there).

use crate::deep::{self, FloatImage};
use crate::gravity_translate::Gravity;
use crate::{PixelFilter, TwoInputImageFilter, TwoInputPixelFilter, VideoStreamParams, layout};
use oxideav_core::{Error, PixelFormat, VideoFrame};

/// A compositing operator — ImageMagick's `-compose` set.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompositeOp {
    /// Source over destination (Porter–Duff `src-over`).
    Over,
    /// Source where the destination is (`src-in`).
    In,
    /// Source where the destination is not (`src-out`).
    Out,
    /// Source atop the destination (`src-atop`).
    Atop,
    /// Either but not both.
    Xor,
    /// Premultiplied sum, clamped.
    Plus,
    /// `Sc · Dc`.
    Multiply,
    /// `Sc + Dc − Sc·Dc`.
    Screen,
    /// Hard light with the roles swapped.
    Overlay,
    /// `min(Sc, Dc)`.
    Darken,
    /// `max(Sc, Dc)`.
    Lighten,
    /// `|Sc − Dc|`.
    Difference,
    /// Multiply below half, screen above, keyed on the source.
    HardLight,
    /// The SVG soft-light curve.
    SoftLight,
    /// `Dc / (1 − Sc)`.
    ColorDodge,
    /// `1 − (1 − Dc) / Sc`.
    ColorBurn,
    /// Transparent black everywhere.
    Clear,
    /// The source (`Copy`, `Src`, `Replace`).
    Src,
    /// The destination untouched (`Dst`, `None`).
    Dst,
    /// Destination over source.
    DstOver,
    /// Destination where the source is.
    DstIn,
    /// Destination where the source is not.
    DstOut,
    /// Destination atop the source.
    DstAtop,
    /// `Sc − Dc` (`MinusDst`, the `Minus` default).
    MinusDst,
    /// `Dc − Sc`.
    MinusSrc,
    /// `Sc / Dc` (`DivideDst`, the `Divide` default).
    DivideDst,
    /// `Dc / Sc`.
    DivideSrc,
    /// Sum wrapped modulo 1.
    ModulusAdd,
    /// Difference wrapped modulo 1.
    ModulusSubtract,
    /// `Sc + Dc − 2·Sc·Dc`.
    Exclusion,
    /// `Sc + Dc − 1`.
    LinearBurn,
    /// `Sc + Dc`.
    LinearDodge,
    /// `Dc + 2·Sc − 1`.
    LinearLight,
    /// Colour burn below half, colour dodge above.
    VividLight,
    /// Darken below half, lighten above.
    PinLight,
    /// Vivid light thresholded to 0 or 1: white where `Sc + Dc > 1`.
    HardMix,
    /// Pegtop's soft light `(1 − 2Sc)·Dc² + 2·Sc·Dc`.
    PegtopLight,
    /// Soft burn.
    SoftBurn,
    /// Soft dodge.
    SoftDodge,
    /// `Dc + 2·Sc − 1` (stamp).
    Stamp,
    /// `1 − (1 − Dc)² / Sc`.
    Freeze,
    /// `Sc² / (1 − Dc)`.
    Reflect,
    /// `1 − |1 − Sc − Dc|`.
    Negate,
    /// `½ − ¼ cos(π Sc) − ¼ cos(π Dc)`.
    Interpolate,
    /// `A·Sc·Dc + B·Sc + C·Dc + D` with `A, B, C, D` from the args.
    Mathematics,
    /// Weighted sum `Sc·a% + Dc·b%` of the coverage-weighted pixels
    /// (`Blend`; `Average` is 50/50).
    Blend,
    /// Alphas scaled by `a%` / `b%`, then `Over`.
    Dissolve,
    /// Root mean square of the channel differences.
    Rmse,
    /// The whole pixel of lower intensity.
    DarkenIntensity,
    /// The whole pixel of higher intensity.
    LightenIntensity,
    /// Hue of the source, chroma and luma of the destination (the
    /// hexagonal hue–chroma–luma model).
    Hue,
    /// Chroma of the source, hue and luma of the destination.
    Saturate,
    /// Luma of the source, hue and chroma of the destination.
    Luminize,
    /// Hue and chroma of the source, luma of the destination.
    Colorize,
    /// The source's red into the destination.
    CopyRed,
    /// The source's green into the destination.
    CopyGreen,
    /// The source's blue into the destination.
    CopyBlue,
    /// The source's alpha (its intensity when it has none) into the
    /// destination (`CopyAlpha`, `CopyOpacity`).
    CopyAlpha,
    /// Alias of [`Self::CopyRed`] on an RGB picture.
    CopyCyan,
    /// Alias of [`Self::CopyGreen`] on an RGB picture.
    CopyMagenta,
    /// Alias of [`Self::CopyBlue`] on an RGB picture.
    CopyYellow,
    /// The source's black ink into the destination's; an RGB picture
    /// has none, so the destination is returned.
    CopyBlack,
    /// Destination made transparent where the source matches it within
    /// the fuzz (args: fuzz, default `0`).
    ChangeMask,
    /// Destination multiplied by the source's intensity.
    Bumpmap,
    /// Destination moved towards the source where they differ by more
    /// than the threshold (args: threshold, amount; default `0.05, 1`).
    Threshold,
    /// Source as a displacement map: destination read at `(x + (2·Sr −
    /// 1)·X, y + (2·Sg − 1)·Y)`, bilinear over coverage-weighted
    /// colour, the edge repeated (args: `X[, Y]` in pixels; by default
    /// half the map's extent less one, so a full value reaches from
    /// the centre to the edge). The map's alpha scales the result's.
    Displace,
    /// Source as an absolute lookup map: destination read at the map's
    /// centre plus `((2·Sr − 1)·X, (2·Sg − 1)·Y)` (args and defaults as
    /// for `Displace`).
    Distort,
    /// Source as a variable blur map: a Gaussian ellipse of deviations
    /// `Sr·X` by `Sg·Y` pixels, each at least one half, turned by the
    /// angle (args: `X[, Y[, degrees]]`; without arguments the
    /// destination is returned).
    Blur,
    /// The source's intensity in every channel.
    Intensity,
    /// Destination luma moved by `brightness·(2·I(S) − 1)` and chroma
    /// scaled by `saturation` (args: brightness %, saturation %; default
    /// `100, 100`).
    Modulate,
}

impl CompositeOp {
    /// Every operator.
    pub const ALL: &'static [CompositeOp] = &[
        Self::Over,
        Self::In,
        Self::Out,
        Self::Atop,
        Self::Xor,
        Self::Plus,
        Self::Multiply,
        Self::Screen,
        Self::Overlay,
        Self::Darken,
        Self::Lighten,
        Self::Difference,
        Self::HardLight,
        Self::SoftLight,
        Self::ColorDodge,
        Self::ColorBurn,
        Self::Clear,
        Self::Src,
        Self::Dst,
        Self::DstOver,
        Self::DstIn,
        Self::DstOut,
        Self::DstAtop,
        Self::MinusDst,
        Self::MinusSrc,
        Self::DivideDst,
        Self::DivideSrc,
        Self::ModulusAdd,
        Self::ModulusSubtract,
        Self::Exclusion,
        Self::LinearBurn,
        Self::LinearDodge,
        Self::LinearLight,
        Self::VividLight,
        Self::PinLight,
        Self::HardMix,
        Self::PegtopLight,
        Self::SoftBurn,
        Self::SoftDodge,
        Self::Stamp,
        Self::Freeze,
        Self::Reflect,
        Self::Negate,
        Self::Interpolate,
        Self::Mathematics,
        Self::Blend,
        Self::Dissolve,
        Self::Rmse,
        Self::DarkenIntensity,
        Self::LightenIntensity,
        Self::Hue,
        Self::Saturate,
        Self::Luminize,
        Self::Colorize,
        Self::CopyRed,
        Self::CopyGreen,
        Self::CopyBlue,
        Self::CopyAlpha,
        Self::CopyCyan,
        Self::CopyMagenta,
        Self::CopyYellow,
        Self::CopyBlack,
        Self::ChangeMask,
        Self::Bumpmap,
        Self::Threshold,
        Self::Displace,
        Self::Distort,
        Self::Blur,
        Self::Intensity,
        Self::Modulate,
    ];

    /// The operator's name as `-compose` spells it (lower-case).
    pub fn name(self) -> &'static str {
        match self {
            CompositeOp::Over => "over",
            CompositeOp::In => "in",
            CompositeOp::Out => "out",
            CompositeOp::Atop => "atop",
            CompositeOp::Xor => "xor",
            CompositeOp::Plus => "plus",
            CompositeOp::Multiply => "multiply",
            CompositeOp::Screen => "screen",
            CompositeOp::Overlay => "overlay",
            CompositeOp::Darken => "darken",
            CompositeOp::Lighten => "lighten",
            CompositeOp::Difference => "difference",
            CompositeOp::HardLight => "hardlight",
            CompositeOp::SoftLight => "softlight",
            CompositeOp::ColorDodge => "colordodge",
            CompositeOp::ColorBurn => "colorburn",
            CompositeOp::Clear => "clear",
            CompositeOp::Src => "src",
            CompositeOp::Dst => "dst",
            CompositeOp::DstOver => "dstover",
            CompositeOp::DstIn => "dstin",
            CompositeOp::DstOut => "dstout",
            CompositeOp::DstAtop => "dstatop",
            CompositeOp::MinusDst => "minusdst",
            CompositeOp::MinusSrc => "minussrc",
            CompositeOp::DivideDst => "dividedst",
            CompositeOp::DivideSrc => "dividesrc",
            CompositeOp::ModulusAdd => "modulusadd",
            CompositeOp::ModulusSubtract => "modulussubtract",
            CompositeOp::Exclusion => "exclusion",
            CompositeOp::LinearBurn => "linearburn",
            CompositeOp::LinearDodge => "lineardodge",
            CompositeOp::LinearLight => "linearlight",
            CompositeOp::VividLight => "vividlight",
            CompositeOp::PinLight => "pinlight",
            CompositeOp::HardMix => "hardmix",
            CompositeOp::PegtopLight => "pegtoplight",
            CompositeOp::SoftBurn => "softburn",
            CompositeOp::SoftDodge => "softdodge",
            CompositeOp::Stamp => "stamp",
            CompositeOp::Freeze => "freeze",
            CompositeOp::Reflect => "reflect",
            CompositeOp::Negate => "negate",
            CompositeOp::Interpolate => "interpolate",
            CompositeOp::Mathematics => "mathematics",
            CompositeOp::Blend => "blend",
            CompositeOp::Dissolve => "dissolve",
            CompositeOp::Rmse => "rmse",
            CompositeOp::DarkenIntensity => "darkenintensity",
            CompositeOp::LightenIntensity => "lightenintensity",
            CompositeOp::Hue => "hue",
            CompositeOp::Saturate => "saturate",
            CompositeOp::Luminize => "luminize",
            CompositeOp::Colorize => "colorize",
            CompositeOp::CopyRed => "copyred",
            CompositeOp::CopyGreen => "copygreen",
            CompositeOp::CopyBlue => "copyblue",
            CompositeOp::CopyAlpha => "copyalpha",
            CompositeOp::CopyCyan => "copycyan",
            CompositeOp::CopyMagenta => "copymagenta",
            CompositeOp::CopyYellow => "copyyellow",
            CompositeOp::CopyBlack => "copyblack",
            CompositeOp::ChangeMask => "changemask",
            CompositeOp::Bumpmap => "bumpmap",
            CompositeOp::Threshold => "threshold",
            CompositeOp::Displace => "displace",
            CompositeOp::Distort => "distort",
            CompositeOp::Blur => "blur",
            CompositeOp::Intensity => "intensity",
            CompositeOp::Modulate => "modulate",
        }
    }

    /// Parse an operator name: case-insensitive, `-` / `_` ignored, with
    /// the aliases `copy` / `replace` / `srcover` … (`Src`), `none`
    /// (`Dst`), `minus` / `divide` (the `…Dst` forms), `copyopacity`
    /// (`CopyAlpha`), `average` (`Blend`), `hard-light` and friends.
    pub fn from_name(s: &str) -> Option<Self> {
        let key: String = s
            .chars()
            .filter(|c| !matches!(c, '-' | '_' | ' '))
            .map(|c| c.to_ascii_lowercase())
            .collect();
        Self::ALL
            .iter()
            .copied()
            .find(|op| op.name() == key)
            .or(match key.as_str() {
                "srcover" => Some(Self::Over),
                "srcin" => Some(Self::In),
                "srcout" => Some(Self::Out),
                "srcatop" => Some(Self::Atop),
                "copy" | "replace" => Some(Self::Src),
                "none" => Some(Self::Dst),
                "minus" => Some(Self::MinusDst),
                "divide" => Some(Self::DivideDst),
                "copyopacity" => Some(Self::CopyAlpha),
                "average" => Some(Self::Blend),
                "add" => Some(Self::ModulusAdd),
                "subtract" => Some(Self::ModulusSubtract),
                _ => None,
            })
    }

    /// `true` for the operators that read the source as a map rather
    /// than as a picture to blend (`Displace`, `Distort`, `Blur`).
    pub fn is_map(self) -> bool {
        matches!(self, Self::Displace | Self::Distort | Self::Blur)
    }
}

/// Which destination channels the operator may write (the Imagick
/// `channel` argument); the others keep their destination value.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ChannelMask {
    /// Write red.
    pub red: bool,
    /// Write green.
    pub green: bool,
    /// Write blue.
    pub blue: bool,
    /// Write alpha.
    pub alpha: bool,
}

impl ChannelMask {
    /// Every channel.
    pub const ALL: ChannelMask = ChannelMask {
        red: true,
        green: true,
        blue: true,
        alpha: true,
    };

    /// The colour channels only.
    pub const RGB: ChannelMask = ChannelMask {
        red: true,
        green: true,
        blue: true,
        alpha: false,
    };

    /// Build a mask.
    pub fn new(red: bool, green: bool, blue: bool, alpha: bool) -> Self {
        Self {
            red,
            green,
            blue,
            alpha,
        }
    }
}

impl Default for ChannelMask {
    fn default() -> Self {
        Self::ALL
    }
}

/// Composite `src` (the overlay, port 0) onto `dst` (the background,
/// port 1) with a [`CompositeOp`].
///
/// As a two-input filter both pictures share one shape and the output
/// has that shape. [`Composite::compose`] takes pictures of different
/// extents and places the overlay by offset and gravity on the
/// destination, which sets the output extent — the `compositeImage`
/// surface.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct Composite {
    /// The operator.
    pub op: CompositeOp,
    /// Overlay offset on the destination, after gravity.
    pub offset: (i64, i64),
    /// Where the overlay sits before the offset (`None`: top-left).
    pub gravity: Option<Gravity>,
    /// `compose:args` — the operator's numeric arguments in their natural
    /// units (percentages for `Blend` / `Dissolve` / `Modulate`, the
    /// `A, B, C, D` of `Mathematics`, pixels for the maps, the fuzz of
    /// `ChangeMask`, the threshold / amount of `Threshold`).
    pub args: Vec<f32>,
    /// Channels the operator may write.
    pub channels: ChannelMask,
    /// Whether the operator also runs where the destination lies outside
    /// the overlay (with a transparent source), ImageMagick's default.
    pub outside_overlay: bool,
    /// Whether the overlay repeats across the whole destination
    /// (`true`) instead of being placed once. The tiling is anchored at
    /// the placement point (gravity + offset) and extends in every
    /// direction.
    pub tile: bool,
}

impl Composite {
    /// An operator with the defaults: no offset, every channel, the
    /// operator applied outside the overlay too.
    pub fn new(op: CompositeOp) -> Self {
        Self {
            op,
            offset: (0, 0),
            gravity: None,
            args: Vec::new(),
            channels: ChannelMask::ALL,
            outside_overlay: true,
            tile: false,
        }
    }

    /// Repeat the overlay across the destination (anchored at the
    /// placement point) instead of placing it once.
    pub fn with_tile(mut self, tile: bool) -> Self {
        self.tile = tile;
        self
    }

    /// Place the overlay at `(x, y)` (negative offsets allowed).
    pub fn with_offset(mut self, x: i64, y: i64) -> Self {
        self.offset = (x, y);
        self
    }

    /// Place the overlay by gravity (the offset is then relative to it).
    pub fn with_gravity(mut self, gravity: Gravity) -> Self {
        self.gravity = Some(gravity);
        self
    }

    /// Set `compose:args`.
    pub fn with_args(mut self, args: impl Into<Vec<f32>>) -> Self {
        self.args = args.into();
        self
    }

    /// Restrict the written channels.
    pub fn with_channels(mut self, channels: ChannelMask) -> Self {
        self.channels = channels;
        self
    }

    /// Whether the destination outside the overlay is composited against
    /// a transparent source (`true`, the default) or left untouched.
    pub fn with_outside_overlay(mut self, outside: bool) -> Self {
        self.outside_overlay = outside;
        self
    }

    fn arg(&self, i: usize, default: f32) -> f32 {
        self.args
            .get(i)
            .copied()
            .filter(|v| v.is_finite())
            .unwrap_or(default)
    }

    /// The overlay's top-left corner on a `dw × dh` destination for a
    /// `sw × sh` overlay.
    fn placement(&self, dw: u32, dh: u32, sw: u32, sh: u32) -> (i64, i64) {
        let (gx, gy) = match self.gravity {
            None => (0, 0),
            Some(g) => {
                let (dw, dh, sw, sh) = (dw as i64, dh as i64, sw as i64, sh as i64);
                let x = match g {
                    Gravity::NorthWest | Gravity::West | Gravity::SouthWest => 0,
                    Gravity::North | Gravity::Centre | Gravity::South => (dw - sw) / 2,
                    _ => dw - sw,
                };
                let y = match g {
                    Gravity::NorthWest | Gravity::North | Gravity::NorthEast => 0,
                    Gravity::West | Gravity::Centre | Gravity::East => (dh - sh) / 2,
                    _ => dh - sh,
                };
                (x, y)
            }
        };
        (gx + self.offset.0, gy + self.offset.1)
    }

    /// `compositeImage`: the overlay `src` (its own layout and extent)
    /// placed on the destination `dst`; the output has the destination's
    /// extent and layout (the packed 8-bit, 16-bit and float layouts;
    /// any other destination layout comes back as `RgbaF32Le`). With
    /// [`with_tile`](Self::with_tile) the overlay repeats across the
    /// destination from the placement point.
    pub fn compose(
        &self,
        dst: &VideoFrame,
        dst_params: VideoStreamParams,
        src: &VideoFrame,
        src_params: VideoStreamParams,
    ) -> Result<VideoFrame, Error> {
        let d = crate::measure::float_image_of(dst, dst_params)?;
        let s = crate::measure::float_image_of(src, src_params)?;
        let out = self.compose_float(&d, &s);
        Ok(match dst_params.format {
            PixelFormat::Gray8 | PixelFormat::Rgb24 | PixelFormat::Rgba => {
                deep::narrow_u8(&out.to_channels(d.channels()))
            }
            f if deep::is_float(f) => out.to_channels(d.channels()).into_frame(dst.pts),
            // The packed 16-bit words come back as words.
            PixelFormat::Gray16Le | PixelFormat::Rgb48Le | PixelFormat::Rgba64Le => {
                let ch = match dst_params.format {
                    PixelFormat::Gray16Le => 1,
                    PixelFormat::Rgb48Le => 3,
                    _ => 4,
                };
                let float = out.to_channels(ch).into_frame(dst.pts);
                crate::route::narrow_words(
                    &float,
                    dst_params.width as usize,
                    dst_params.height as usize,
                    ch,
                )
            }
            _ => out.into_frame(dst.pts),
        })
    }

    /// [`Composite::compose`] on float pictures; the result is RGBA of
    /// the destination's extent.
    pub fn compose_float(&self, dst: &FloatImage, src: &FloatImage) -> FloatImage {
        let d = dst.to_rgba();
        let s = src.to_rgba();
        let (dw, dh) = (d.width(), d.height());
        let (ox, oy) = self.placement(dw, dh, s.width(), s.height());
        let mut out = d.clone();
        // Map operators read the whole destination through the map.
        let map_ctx = MapContext::new(self, &d, &s, ox, oy);
        let (sw, sh) = (s.width() as i64, s.height() as i64);
        let tile = self.tile && sw > 0 && sh > 0;
        // The commonest operator skips the dispatch over all seventy.
        let plain_over = self.op == CompositeOp::Over;
        // Rows are independent: each output pixel reads only the two
        // input pictures.
        crate::exec::par_rows(out.samples_mut(), dw as usize * 4, |y, row| {
            let y = y as u32;
            for (x, o) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let x = x as u32;
                let (mut sx, mut sy) = (x as i64 - ox, y as i64 - oy);
                if tile {
                    sx = sx.rem_euclid(sw);
                    sy = sy.rem_euclid(sh);
                }
                let inside = sx >= 0 && sy >= 0 && sx < sw && sy < sh;
                if !inside && !self.outside_overlay {
                    continue;
                }
                let sp: [f32; 4] = if inside {
                    let p = s.pixel(sx as u32, sy as u32);
                    [p[0], p[1], p[2], p[3]]
                } else {
                    [0.0; 4]
                };
                let dpx = d.pixel(x, y);
                let dp = [dpx[0], dpx[1], dpx[2], dpx[3]];
                let r = if plain_over {
                    over(sp, dp)
                } else if self.op.is_map() {
                    // A map says nothing outside its own extent.
                    if inside {
                        map_ctx.sample(self.op, x, y, sp, dp)
                    } else {
                        dp
                    }
                } else {
                    self.pixel(sp, dp)
                };
                if self.channels.red {
                    o[0] = r[0];
                }
                if self.channels.green {
                    o[1] = r[1];
                }
                if self.channels.blue {
                    o[2] = r[2];
                }
                if self.channels.alpha {
                    o[3] = r[3];
                }
            }
        });
        out
    }

    /// One pixel: `s` and `d` straight RGBA.
    fn pixel(&self, s: [f32; 4], d: [f32; 4]) -> [f32; 4] {
        use CompositeOp as O;
        let (sa, da) = (s[3], d[3]);
        match self.op {
            O::Clear => [0.0; 4],
            O::Src => s,
            O::Dst => d,
            O::Over => over(s, d),
            O::DstOver => {
                let o = over(d, s);
                if o[3] <= 0.0 {
                    [d[0], d[1], d[2], 0.0]
                } else {
                    o
                }
            }
            // Porter–Duff other than Over: magick stores the premultiplied
            // result colour as it is (measured: In of an opaque source on
            // a half-covered destination gives Sc·Da, not Sc).
            O::In => premult([s[0], s[1], s[2]], sa * da, sa * da),
            // The destination forms keep the straight colour (measured).
            // (black where the result is transparent).
            O::DstIn => straight_or_clear([d[0], d[1], d[2]], sa * da),
            O::Out => premult([s[0], s[1], s[2]], sa * (1.0 - da), sa * (1.0 - da)),
            O::DstOut => straight_or_clear([d[0], d[1], d[2]], da * (1.0 - sa)),
            O::Atop => {
                let mut o = [0.0; 4];
                for c in 0..3 {
                    o[c] = s[c] * sa * da + d[c] * da * (1.0 - sa);
                }
                o[3] = da;
                o
            }
            O::DstAtop => {
                let mut o = [0.0; 4];
                for c in 0..3 {
                    o[c] = d[c] * da * sa + s[c] * sa * (1.0 - da);
                }
                o[3] = sa;
                o
            }
            O::Xor => {
                let mut o = [0.0; 4];
                for c in 0..3 {
                    o[c] = s[c] * sa * (1.0 - da) + d[c] * da * (1.0 - sa);
                }
                o[3] = sa * (1.0 - da) + da * (1.0 - sa);
                o
            }
            O::Plus => {
                let mut o = [0.0; 4];
                for c in 0..3 {
                    o[c] = (s[c] * sa + d[c] * da).min(1.0);
                }
                o[3] = (sa + da).min(1.0);
                o
            }
            O::Blend => {
                // The weighted sum of the premultiplied pixels, divided
                // by the resulting alpha held to 1 (measured).
                let a = self.arg(0, 50.0) / 100.0;
                let b = self.arg(1, 100.0 - a * 100.0) / 100.0;
                let alpha = (sa * a + da * b).clamp(0.0, 1.0);
                let mut o = [0.0; 4];
                if alpha > 0.0 {
                    for c in 0..3 {
                        o[c] = ((s[c] * sa * a + d[c] * da * b) / alpha).clamp(0.0, 1.0);
                    }
                }
                o[3] = alpha;
                o
            }
            O::Dissolve => {
                let a = self.arg(0, 50.0) / 100.0;
                let b = self.arg(1, 100.0) / 100.0;
                over(
                    [s[0], s[1], s[2], (sa * a).min(1.0)],
                    [d[0], d[1], d[2], (da * b).min(1.0)],
                )
            }
            O::Rmse => {
                let v = ((0..3).map(|c| (s[c] - d[c]).powi(2)).sum::<f32>() / 3.0).sqrt();
                // The larger alpha (measured).
                [v, v, v, sa.max(da)]
            }
            // The whole pixel (colour and alpha) whose intensity is the
            // lower / the higher. Defined here: the validator build
            // returns an empty picture for the first and a transparent
            // one for the second.
            O::DarkenIntensity => {
                if intensity(s) < intensity(d) {
                    s
                } else {
                    d
                }
            }
            O::LightenIntensity => {
                if intensity(s) > intensity(d) {
                    s
                } else {
                    d
                }
            }
            // Hue, chroma and luma exchanged in the hexagonal
            // hue–chroma–luma model (chroma `max − min`, Rec. 601 luma,
            // the result clamped per channel). The colour is not blended
            // by coverage: a transparent source leaves the destination, a
            // transparent destination gives the source, anything else the
            // exchanged colour under the larger alpha (measured).
            O::Hue | O::Saturate | O::Luminize | O::Colorize => {
                if sa <= 0.0 {
                    return d;
                }
                if da <= 0.0 {
                    return s;
                }
                let (hs, cs, ls) = rgb_to_hcl(s[0], s[1], s[2]);
                let (hd, cd, ld) = rgb_to_hcl(d[0], d[1], d[2]);
                let (h, chroma, l) = match self.op {
                    O::Hue => (hs, cd, ld),
                    O::Saturate => (hd, cs, ld),
                    O::Luminize => (hd, cd, ls),
                    _ => (hs, cs, ld),
                };
                let [r, g, b] = hcl_to_rgb(h, chroma, l);
                [r, g, b, sa.max(da)]
            }
            O::CopyRed | O::CopyCyan => [s[0], d[1], d[2], da],
            O::CopyGreen | O::CopyMagenta => [d[0], s[1], d[2], da],
            O::CopyBlue | O::CopyYellow => [d[0], d[1], s[2], da],
            O::CopyAlpha => [d[0], d[1], d[2], sa],
            // An RGB picture has no black channel: nothing is copied.
            O::CopyBlack => d,
            // The source's intensity becomes the destination's alpha
            // (measured).
            O::Intensity => [d[0], d[1], d[2], intensity(s)],
            O::ChangeMask => {
                let fuzz = self.arg(0, 0.0);
                let same = (0..4).all(|c| (s[c] - d[c]).abs() <= fuzz + 1e-6);
                if same { [d[0], d[1], d[2], 0.0] } else { d }
            }
            O::Bumpmap => {
                // Colour and alpha alike are scaled; under a transparent
                // source only the alpha is (measured).
                let i = intensity(s);
                if sa <= 0.0 {
                    [d[0], d[1], d[2], da * i]
                } else {
                    [d[0] * i, d[1] * i, d[2] * i, da * i]
                }
            }
            O::Threshold => {
                let threshold = self.arg(0, 0.05);
                let amount = self.arg(1, 1.0);
                let mut o = d;
                for c in 0..3 {
                    let delta = s[c] - d[c];
                    if delta.abs() >= threshold {
                        o[c] = d[c] + delta * amount;
                    }
                    // Folded as Da·B + Sa(1 − Da)·Sc, opaque (measured).
                    o[c] = (da * o[c] + sa * (1.0 - da) * s[c]).clamp(0.0, 1.0);
                }
                o[3] = 1.0;
                o
            }
            O::Modulate => {
                // In hue–chroma–luma: the destination's luma moved by
                // `brightness · (2·I(S) − 1)` and its chroma scaled by
                // `saturation`; a transparent source changes nothing
                // (measured).
                if sa <= 0.0 {
                    return d;
                }
                let bright = self.arg(0, 100.0) / 100.0;
                let satur = self.arg(1, 100.0) / 100.0;
                let (h, chroma, l) = rgb_to_hcl(d[0], d[1], d[2]);
                let [r, g, b] =
                    hcl_to_rgb(h, chroma * satur, l + bright * (2.0 * intensity(s) - 1.0));
                [r, g, b, da]
            }
            O::Displace | O::Distort | O::Blur => d,
            // The mathematical blends. The union alpha everywhere; the
            // colour in the convention measured per operator:
            //   - `Premult`: Sa·Da·B(Sc, Dc) + Sa(1−Da)Sc + Da(1−Sa)Dc stored
            //     as it is (Multiply, Screen, Lighten, LinearBurn, …);
            //   - `Divided`: the same divided by the union alpha (Overlay,
            //     HardLight, ColorDodge, LinearDodge, LinearLight, PinLight,
            //     Minus, …);
            //   - `OnPremult`: B(Sa·Sc, Da·Dc) + Sa(1−Da)Sc + Da(1−Sa)Dc
            //     (Darken);
            //   - `PremultOnly`: B(Sa·Sc, Da·Dc) alone (Interpolate,
            //     ModulusAdd, ModulusSubtract).
            // Operators whose folding of partial alpha was measured on a
            // grid of (Sc, Sa, Dc, Da) and fits none of the four shared
            // conventions. `B` is the operator's blend function, `U` the
            // union alpha, `Sca = Sa·Sc`, `Dca = Da·Dc`.
            // Where one of these reads a straight colour, the colour of a
            // fully transparent pixel counts as zero (measured).
            //   Difference: B(Sc, Dc) as it is; alpha |Sa − Da|.
            O::Difference | O::Exclusion | O::PegtopLight | O::Negate
                if (sa <= 0.0 && s[..3] != [0.0; 3]) || (da <= 0.0 && d[..3] != [0.0; 3]) =>
            {
                let clear = |p: [f32; 4]| if p[3] <= 0.0 { [0.0; 4] } else { p };
                self.pixel(clear(s), clear(d))
            }
            // PegtopLight on a transparent destination is the source.
            O::PegtopLight if da <= 0.0 => s,
            O::Difference => {
                let mut o = [0.0; 4];
                for c in 0..3 {
                    o[c] = blend(O::Difference, s[c], d[c], &self.args);
                }
                o[3] = (sa - da).abs();
                o
            }
            //   Exclusion: U · B(Sca, Dc).
            O::Exclusion => {
                let a = over_alpha(sa, da);
                let mut o = [0.0; 4];
                for c in 0..3 {
                    o[c] = (a * blend(O::Exclusion, s[c] * sa, d[c], &self.args)).clamp(0.0, 1.0);
                }
                o[3] = a;
                o
            }
            //   PegtopLight: (Sa·Da·B(Sca, Dc) + Da(1 − Sa)·Dc) / U.
            O::PegtopLight => {
                let a = over_alpha(sa, da);
                let mut o = [0.0; 4];
                for c in 0..3 {
                    let v = sa * da * blend(O::PegtopLight, s[c] * sa, d[c], &self.args)
                        + da * (1.0 - sa) * d[c];
                    o[c] = if a > 0.0 {
                        (v / a).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                }
                o[3] = a;
                o
            }
            //   Stamp: B(Sca, Dca); alpha Sa + Da² − 1.
            O::Stamp => {
                let mut o = [0.0; 4];
                for c in 0..3 {
                    o[c] = blend(O::Stamp, s[c] * sa, d[c] * da, &self.args);
                }
                o[3] = (sa + da * da - 1.0).clamp(0.0, 1.0);
                o
            }
            //   Negate: Da · B(Sc, Dc); alpha 1 − Sa − Da.
            O::Negate => {
                let mut o = [0.0; 4];
                for c in 0..3 {
                    o[c] = da * blend(O::Negate, s[c], d[c], &self.args);
                }
                o[3] = (1.0 - sa - da).clamp(0.0, 1.0);
                o
            }
            //   SoftBurn, SoftDodge, Freeze: B(Sca, Dca) / U; Freeze runs
            //   its curve on the alphas too.
            O::SoftBurn | O::SoftDodge | O::Freeze => {
                let a = over_alpha(sa, da);
                let mut o = [0.0; 4];
                for c in 0..3 {
                    let v = blend(self.op, s[c] * sa, d[c] * da, &self.args);
                    o[c] = if a > 0.0 {
                        (v / a).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                }
                o[3] = if self.op == O::Freeze {
                    // (An opaque source on a clear destination stays
                    // opaque: measured.)
                    if da <= 0.0 && sa >= 1.0 {
                        1.0
                    } else {
                        blend(O::Freeze, sa, da, &self.args)
                    }
                } else {
                    a
                };
                o
            }
            //   DivideDst: Sca / Dca + Sca(1 − Da) + Dca(1 − Sa); over a
            //   zero destination the source on white, Sca + 1 − Sa.
            //   DivideSrc: Dca / Sca + the same terms; 1 − Da over a zero
            //   destination, white under a zero source.
            O::DivideDst | O::DivideSrc => {
                let mut o = [0.0; 4];
                for c in 0..3 {
                    let (sca, dca) = (s[c] * sa, d[c] * da);
                    let terms = sca * (1.0 - da) + dca * (1.0 - sa);
                    o[c] = if dca <= 0.0 {
                        if self.op == O::DivideDst {
                            sca + 1.0 - sa
                        } else {
                            1.0 - da
                        }
                    } else if self.op == O::DivideDst {
                        sca / dca + terms
                    } else if sca <= 0.0 {
                        1.0
                    } else {
                        dca / sca + terms
                    }
                    .clamp(0.0, 1.0);
                }
                o[3] = over_alpha(sa, da);
                o
            }
            //   ModulusAdd / ModulusSubtract: Sca ± Dca and Sa ± Da, each
            //   wrapped into [0, 1); a whole colour wraps to 0, a whole
            //   alpha of 1 or more stays 1.
            O::ModulusAdd | O::ModulusSubtract => {
                let sign = if self.op == O::ModulusAdd { 1.0 } else { -1.0 };
                let mut o = [0.0; 4];
                for c in 0..3 {
                    o[c] = wrap_unit(s[c] * sa + sign * d[c] * da, 0.0);
                }
                o[3] = wrap_unit(sa + sign * da, 1.0);
                o
            }
            //   Reflect: U · B(Sc, Dc) with B = Sc² / (1 − Dc) left
            //   unclamped (1 on a full destination); the curve on the
            //   alphas too, 0 under a transparent source.
            O::Reflect => {
                let a = over_alpha(sa, da);
                let curve = |x: f32, y: f32| if y >= 1.0 { 1.0 } else { x * x / (1.0 - y) };
                let mut o = [0.0; 4];
                for c in 0..3 {
                    let sc = if sa <= 0.0 { 0.0 } else { s[c] };
                    let dc = if da <= 0.0 { 0.0 } else { d[c] };
                    o[c] = (a * curve(sc, dc)).clamp(0.0, 1.0);
                }
                o[3] = if sa <= 0.0 {
                    0.0
                } else {
                    curve(sa, da).clamp(0.0, 1.0)
                };
                o
            }
            op => {
                let a = over_alpha(sa, da);
                let mut o = [0.0; 4];
                for c in 0..3 {
                    let terms = sa * (1.0 - da) * s[c] + da * (1.0 - sa) * d[c];
                    o[c] = match convention(op) {
                        Convention::Premult => sa * da * blend(op, s[c], d[c], &self.args) + terms,
                        Convention::Divided => {
                            // LinearDodge and LinearLight clamp their
                            // blend before the alphas are folded in
                            // (measured); the others after.
                            let b = if matches!(op, O::LinearDodge | O::LinearLight) {
                                blend(op, s[c], d[c], &self.args)
                            } else {
                                blend_raw(op, s[c], d[c], &self.args)
                            };
                            let v = sa * da * b + terms;
                            if a > 0.0 { v / a } else { 0.0 }
                        }
                        Convention::OnPremult => {
                            blend(op, s[c] * sa, d[c] * da, &self.args) + terms
                        }
                        Convention::PremultOnly => blend(op, s[c] * sa, d[c] * da, &self.args),
                    }
                    .clamp(0.0, 1.0);
                }
                o[3] = match op {
                    // Interpolate runs its curve on the alphas too
                    // (measured).
                    O::Interpolate => blend(op, sa, da, &self.args),
                    _ => a,
                };
                o
            }
        }
    }
}

/// A colour scaled by `weight` with alpha `a` (the premultiplied form
/// magick stores for the non-Over Porter–Duff operators).
#[inline]
fn premult(c: [f32; 3], weight: f32, a: f32) -> [f32; 4] {
    [c[0] * weight, c[1] * weight, c[2] * weight, a]
}

/// A straight colour with alpha `a`, cleared to black when `a` is 0.
#[inline]
fn straight_or_clear(c: [f32; 3], a: f32) -> [f32; 4] {
    if a <= 0.0 {
        [0.0; 4]
    } else {
        [c[0], c[1], c[2], a]
    }
}

/// The union alpha `Sa + Da − Sa·Da`.
#[inline]
fn over_alpha(sa: f32, da: f32) -> f32 {
    sa + da - sa * da
}

/// Porter–Duff over: `s` over `d`, straight colour out.
#[inline]
fn over(s: [f32; 4], d: [f32; 4]) -> [f32; 4] {
    let (sa, da) = (s[3], d[3]);
    let a = sa + da * (1.0 - sa);
    if a <= 0.0 {
        // Both transparent: magick keeps the destination's colour.
        return [d[0], d[1], d[2], 0.0];
    }
    let mut o = [0.0; 4];
    for c in 0..3 {
        o[c] = (s[c] * sa + d[c] * da * (1.0 - sa)) / a;
    }
    o[3] = a;
    o
}

/// `v` wrapped into `[0, 1)`. A value within rounding of a whole number
/// counts as that number, which wraps to `whole` when it is 1 or more
/// and to 0 otherwise — the wrap is discontinuous there, and binary32
/// noise would otherwise pick the side.
#[inline]
fn wrap_unit(v: f32, whole: f32) -> f32 {
    let r = v.round();
    if (v - r).abs() < 1e-6 {
        if r >= 1.0 { whole } else { 0.0 }
    } else {
        v - v.floor()
    }
}

/// Rec. 709 intensity of a straight RGBA pixel.
#[inline]
fn intensity(p: [f32; 4]) -> f32 {
    0.212_656 * p[0] + 0.715_158 * p[1] + 0.072_186 * p[2]
}

/// How a mathematical operator combines its blend with the alphas
/// (measured against `magick`, see the module docs).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Convention {
    Premult,
    Divided,
    OnPremult,
    PremultOnly,
}

fn convention(op: CompositeOp) -> Convention {
    use CompositeOp as O;
    match op {
        O::Overlay
        | O::HardLight
        | O::SoftLight
        | O::ColorDodge
        | O::ColorBurn
        | O::SoftBurn
        | O::SoftDodge
        | O::LinearDodge
        | O::LinearLight
        | O::VividLight
        | O::PinLight
        | O::HardMix
        | O::MinusDst
        | O::MinusSrc
        | O::PegtopLight
        | O::Freeze
        | O::Mathematics => Convention::Divided,
        O::Darken => Convention::OnPremult,
        O::Interpolate | O::Negate | O::Exclusion => Convention::PremultOnly,
        _ => Convention::Premult,
    }
}

/// [`blend`] without the final clamp (the `Divided` convention clamps
/// after the division).
fn blend_raw(op: CompositeOp, s: f32, d: f32, args: &[f32]) -> f32 {
    blend_inner(op, s, d, args)
}

/// The per-channel blend function `B(Sc, Dc)` of a mathematical operator,
/// clamped to `[0, 1]`.
fn blend(op: CompositeOp, s: f32, d: f32, args: &[f32]) -> f32 {
    blend_inner(op, s, d, args).clamp(0.0, 1.0)
}

fn blend_inner(op: CompositeOp, s: f32, d: f32, args: &[f32]) -> f32 {
    use CompositeOp as O;
    match op {
        O::Multiply => s * d,
        O::Screen => s + d - s * d,
        O::Overlay => hard_light(d, s),
        O::Darken => s.min(d),
        O::Lighten => s.max(d),
        O::Difference => (s - d).abs(),
        O::HardLight => hard_light(s, d),
        O::SoftLight => soft_light(s, d),
        O::ColorDodge => color_dodge(s, d),
        O::ColorBurn => color_burn(s, d),
        O::MinusDst => s - d,
        O::MinusSrc => d - s,
        O::Exclusion => s + d - 2.0 * s * d,
        O::LinearBurn => s + d - 1.0,
        O::LinearDodge => s + d,
        O::LinearLight => d + 2.0 * s - 1.0,
        O::VividLight => {
            if s < 0.5 {
                color_burn(2.0 * s, d)
            } else {
                color_dodge(2.0 * s - 1.0, d)
            }
        }
        O::PinLight => {
            if s < 0.5 {
                d.min(2.0 * s)
            } else {
                d.max(2.0 * s - 1.0)
            }
        }
        // Vivid light thresholded at one half, which is `Sc + Dc > 1`;
        // a full source is white over anything (measured).
        O::HardMix => {
            if s >= 1.0 || s + d > 1.0 + 1e-6 {
                1.0
            } else {
                0.0
            }
        }
        // Measured on a 21 × 21 opaque grid: the validator's PegtopLight
        // is the piecewise soft-light curve (quadratic below a source of
        // one half, towards the square root above it).
        O::PegtopLight => soft_light(s, d),
        // `magick` 7.1.2 computes SoftBurn / SoftDodge as ColorBurn /
        // ColorDodge, Stamp as `Sc + Dc − 1`, Freeze as `1 − (1 − Sc)² /
        // Dc` and Reflect as `Sc² / (1 − Dc)` (measured on opaque pictures).
        // A full source burns any non-zero destination to white (measured).
        O::SoftBurn => {
            if s >= 1.0 {
                if d > 0.0 { 1.0 } else { 0.0 }
            } else {
                color_burn(s, d)
            }
        }
        O::SoftDodge => color_dodge(s, d),
        O::Stamp => s + d - 1.0,
        O::Freeze => {
            if d <= 0.0 {
                0.0
            } else {
                1.0 - (1.0 - s) * (1.0 - s) / d
            }
        }
        O::Negate => 1.0 - (1.0 - s - d).abs(),
        O::Interpolate => {
            let pi = std::f32::consts::PI;
            0.5 - 0.25 * (pi * s).cos() - 0.25 * (pi * d).cos()
        }
        O::Mathematics => {
            let a = |i: usize| args.get(i).copied().unwrap_or(0.0);
            a(0) * s * d + a(1) * s + a(2) * d + a(3)
        }
        _ => s,
    }
}

#[inline]
fn hard_light(s: f32, d: f32) -> f32 {
    if s < 0.5 {
        2.0 * s * d
    } else {
        let (s2, dd) = (2.0 * s - 1.0, d);
        s2 + dd - s2 * dd
    }
}

/// The SVG / W3C soft-light curve.
#[inline]
fn soft_light(s: f32, d: f32) -> f32 {
    if s <= 0.5 {
        d - (1.0 - 2.0 * s) * d * (1.0 - d)
    } else {
        let dd = if d <= 0.25 {
            ((16.0 * d - 12.0) * d + 4.0) * d
        } else {
            d.sqrt()
        };
        d + (2.0 * s - 1.0) * (dd - d)
    }
}

#[inline]
fn color_dodge(s: f32, d: f32) -> f32 {
    if d <= 0.0 {
        0.0
    } else if s >= 1.0 {
        1.0
    } else {
        (d / (1.0 - s)).min(1.0)
    }
}

#[inline]
fn color_burn(s: f32, d: f32) -> f32 {
    // A black source burns to black even over white (measured).
    if s <= 0.0 {
        0.0
    } else if d >= 1.0 {
        1.0
    } else {
        1.0 - ((1.0 - d) / s).min(1.0)
    }
}

/// Hue (in sextants, `[0, 6)`), chroma (`max − min`) and Rec. 601 luma
/// of a colour: the hexagonal hue–chroma–luma model.
fn rgb_to_hcl(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let chroma = max - min;
    let hue = if chroma <= 0.0 {
        0.0
    } else if max == r {
        ((g - b) / chroma).rem_euclid(6.0)
    } else if max == g {
        (b - r) / chroma + 2.0
    } else {
        (r - g) / chroma + 4.0
    };
    (hue, chroma, luma601(r, g, b))
}

/// The colour of a hue, chroma and luma, each channel clamped to
/// `[0, 1]` (no gamut mapping).
fn hcl_to_rgb(hue: f32, chroma: f32, luma: f32) -> [f32; 3] {
    let x = chroma * (1.0 - (hue.rem_euclid(2.0) - 1.0).abs());
    let (r, g, b) = match (hue as i32).rem_euclid(6) {
        0 => (chroma, x, 0.0),
        1 => (x, chroma, 0.0),
        2 => (0.0, chroma, x),
        3 => (0.0, x, chroma),
        4 => (x, 0.0, chroma),
        _ => (chroma, 0.0, x),
    };
    let m = luma - luma601(r, g, b);
    [
        (r + m).clamp(0.0, 1.0),
        (g + m).clamp(0.0, 1.0),
        (b + m).clamp(0.0, 1.0),
    ]
}

#[inline]
fn luma601(r: f32, g: f32, b: f32) -> f32 {
    0.298_839 * r + 0.586_811 * g + 0.114_350 * b
}

/// State for the map operators: the destination they read through the
/// source, the map's scale arguments and its centre on the destination.
struct MapContext<'a> {
    dst: &'a FloatImage,
    /// Horizontal / vertical scale: pixels of displacement at a full
    /// map value (`Displace`, `Distort`), the standard deviation at a
    /// full map value (`Blur`).
    sx: f32,
    sy: f32,
    /// The map's centre on the destination (`Distort`).
    centre: (f32, f32),
    /// Cosine and sine of the blur ellipse's turn.
    turn: (f32, f32),
    /// `Blur` without arguments leaves the destination as it is.
    identity: bool,
}

impl<'a> MapContext<'a> {
    fn new(c: &Composite, dst: &'a FloatImage, src: &FloatImage, ox: i64, oy: i64) -> Self {
        // Half the map's extent by default: a full map value reaches
        // from the centre to the edge (measured).
        let half = (
            (src.width().max(1) - 1) as f32 * 0.5,
            (src.height().max(1) - 1) as f32 * 0.5,
        );
        let blur = c.op == CompositeOp::Blur;
        let sx = c.arg(0, if blur { 0.0 } else { half.0 });
        let sy = c.arg(
            1,
            if c.args.is_empty() && !blur {
                half.1
            } else {
                sx
            },
        );
        let angle = if blur {
            c.arg(2, 0.0).to_radians()
        } else {
            0.0
        };
        Self {
            dst,
            sx,
            sy,
            centre: (ox as f32 + half.0, oy as f32 + half.1),
            turn: (angle.cos(), angle.sin()),
            identity: blur && sx <= 0.0 && sy <= 0.0,
        }
    }

    /// The destination at the continuous position `(px, py)`: bilinear
    /// over coverage-weighted colour, positions outside the picture
    /// reading its edge.
    fn lookup(&self, px: f32, py: f32) -> [f32; 4] {
        let (w, h) = (self.dst.width() as i64, self.dst.height() as i64);
        let px = if px.is_nan() {
            0.0
        } else {
            px.clamp(0.0, (w - 1) as f32)
        };
        let py = if py.is_nan() {
            0.0
        } else {
            py.clamp(0.0, (h - 1) as f32)
        };
        let (x0, y0) = (px.floor(), py.floor());
        let (fx, fy) = (px - x0, py - y0);
        let (x0, y0) = (x0 as i64, y0 as i64);
        let mut acc = [0.0f32; 4];
        for (dy, wy) in [(0, 1.0 - fy), (1, fy)] {
            for (dx, wx) in [(0, 1.0 - fx), (1, fx)] {
                let weight = wx * wy;
                if weight <= 0.0 {
                    continue;
                }
                let p = self
                    .dst
                    .pixel((x0 + dx).min(w - 1) as u32, (y0 + dy).min(h - 1) as u32);
                let a = p[3] * weight;
                acc[0] += p[0] * a;
                acc[1] += p[1] * a;
                acc[2] += p[2] * a;
                acc[3] += a;
            }
        }
        unpremultiply(acc)
    }

    fn sample(&self, op: CompositeOp, x: u32, y: u32, s: [f32; 4], d: [f32; 4]) -> [f32; 4] {
        match op {
            // The destination read at an offset of `(Sr − ½, Sg − ½)`
            // times twice the scale; the map's alpha scales the result's.
            CompositeOp::Displace => {
                let mut o = self.lookup(
                    x as f32 + (s[0] - 0.5) * 2.0 * self.sx,
                    y as f32 + (s[1] - 0.5) * 2.0 * self.sy,
                );
                o[3] *= s[3];
                o
            }
            // The same offset taken from the map's centre instead of
            // from the pixel: an absolute lookup.
            CompositeOp::Distort => {
                let mut o = self.lookup(
                    self.centre.0 + (s[0] - 0.5) * 2.0 * self.sx,
                    self.centre.1 + (s[1] - 0.5) * 2.0 * self.sy,
                );
                o[3] *= s[3];
                o
            }
            // A Gaussian ellipse of deviations `Sr·X` by `Sg·Y` (at
            // least half a pixel each), turned by the third argument,
            // cut at three deviations; colour weighted by coverage.
            CompositeOp::Blur => {
                if self.identity {
                    return d;
                }
                let (sigx, sigy) = ((s[0] * self.sx).max(0.5), (s[1] * self.sy).max(0.5));
                let reach = (3.0 * sigx.max(sigy)).ceil().min(4096.0) as i64;
                let (cos, sin) = self.turn;
                let (ix, iy) = (1.0 / (sigx * sigx), 1.0 / (sigy * sigy));
                let mut acc = [0.0f32; 4];
                let mut wsum = 0.0f32;
                for dy in -reach..=reach {
                    for dx in -reach..=reach {
                        let (fx, fy) = (dx as f32, dy as f32);
                        let (u, v) = (fx * cos + fy * sin, fy * cos - fx * sin);
                        let q = u * u * ix + v * v * iy;
                        if q > 9.0 {
                            continue;
                        }
                        let weight = (-0.5 * q).exp();
                        let (px, py) = (x as i64 + dx, y as i64 + dy);
                        let a = weight * self.dst.sample_clamped(px, py, 3);
                        for (c, slot) in acc.iter_mut().take(3).enumerate() {
                            *slot += a * self.dst.sample_clamped(px, py, c);
                        }
                        acc[3] += a;
                        wsum += weight;
                    }
                }
                acc[3] /= wsum;
                let n = 1.0 / wsum;
                unpremultiply([acc[0] * n, acc[1] * n, acc[2] * n, acc[3]])
            }
            _ => d,
        }
    }
}

/// A coverage-weighted sum back to straight colour (black when nothing
/// is covered).
#[inline]
fn unpremultiply(p: [f32; 4]) -> [f32; 4] {
    if p[3] <= 0.0 {
        [0.0; 4]
    } else {
        [p[0] / p[3], p[1] / p[3], p[2] / p[3], p[3]]
    }
}

impl TwoInputPixelFilter for Composite {
    fn accepted_formats(&self) -> &'static [oxideav_core::PixelFormat] {
        layout::PACKED_8BIT_DEEP
    }

    fn apply_two_pixels(
        &self,
        src: &VideoFrame,
        dst: &VideoFrame,
        params: VideoStreamParams,
    ) -> Result<VideoFrame, Error> {
        let d = to_float(dst, params)?;
        let s = to_float(src, params)?;
        let out = self.compose_float(&d, &s).to_channels(d.channels());
        Ok(if deep::is_float(params.format) {
            out.into_frame(src.pts)
        } else {
            let mut f = deep::narrow_u8(&out);
            f.pts = src.pts;
            f
        })
    }
}

fn to_float(frame: &VideoFrame, params: VideoStreamParams) -> Result<FloatImage, Error> {
    if deep::is_float(params.format) {
        FloatImage::from_frame(frame, params)
    } else {
        deep::widen_u8(frame, params)
    }
}

impl PixelFilter for Composite {
    fn accepted_formats(&self) -> &'static [oxideav_core::PixelFormat] {
        layout::PACKED_8BIT_DEEP
    }

    /// The picture composited onto itself.
    fn apply_pixels(
        &self,
        input: &VideoFrame,
        params: VideoStreamParams,
    ) -> Result<VideoFrame, Error> {
        let dst = VideoFrame {
            pts: input.pts,
            planes: input.planes.clone(),
        };
        self.apply_two(input, &dst, params)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxideav_core::VideoPlane;

    fn rgba(w: u32, h: u32, px: impl Fn(u32, u32) -> [u8; 4]) -> VideoFrame {
        let mut data = Vec::new();
        for y in 0..h {
            for x in 0..w {
                data.extend_from_slice(&px(x, y));
            }
        }
        VideoFrame {
            pts: None,
            planes: vec![VideoPlane {
                stride: w as usize * 4,
                data,
            }],
        }
    }

    fn p(w: u32, h: u32) -> VideoStreamParams {
        VideoStreamParams {
            format: PixelFormat::Rgba,
            width: w,
            height: h,
        }
    }

    #[test]
    fn names_round_trip_with_aliases() {
        for &op in CompositeOp::ALL {
            assert_eq!(CompositeOp::from_name(op.name()), Some(op), "{op:?}");
        }
        assert_eq!(CompositeOp::from_name("Src-Over"), Some(CompositeOp::Over));
        assert_eq!(
            CompositeOp::from_name("CopyOpacity"),
            Some(CompositeOp::CopyAlpha)
        );
        assert_eq!(CompositeOp::from_name("Minus"), Some(CompositeOp::MinusDst));
        assert_eq!(
            CompositeOp::from_name("hard_light"),
            Some(CompositeOp::HardLight)
        );
        assert_eq!(CompositeOp::from_name("nope"), None);
    }

    #[test]
    fn over_of_opaque_source_is_the_source_and_clear_clears() {
        let src = rgba(2, 2, |_, _| [10, 20, 30, 255]);
        let dst = rgba(2, 2, |_, _| [200, 200, 200, 255]);
        let out = Composite::new(CompositeOp::Over)
            .apply_two(&src, &dst, p(2, 2))
            .unwrap();
        assert_eq!(&out.planes[0].data[..4], &[10, 20, 30, 255]);
        let out = Composite::new(CompositeOp::Clear)
            .apply_two(&src, &dst, p(2, 2))
            .unwrap();
        assert_eq!(&out.planes[0].data[..4], &[0, 0, 0, 0]);
        let out = Composite::new(CompositeOp::Dst)
            .apply_two(&src, &dst, p(2, 2))
            .unwrap();
        assert_eq!(&out.planes[0].data[..4], &[200, 200, 200, 255]);
    }

    #[test]
    fn half_transparent_over_blends_and_keeps_union_alpha() {
        let src = rgba(1, 1, |_, _| [255, 0, 0, 128]);
        let dst = rgba(1, 1, |_, _| [0, 0, 255, 255]);
        let out = Composite::new(CompositeOp::Over)
            .apply_two(&src, &dst, p(1, 1))
            .unwrap();
        let o = &out.planes[0].data;
        assert_eq!(o[3], 255);
        assert!(
            (o[0] as i32 - 128).abs() <= 1 && (o[2] as i32 - 127).abs() <= 1,
            "{o:?}"
        );
        let out = Composite::new(CompositeOp::Multiply)
            .apply_two(&src, &dst, p(1, 1))
            .unwrap();
        // Sa·Da·(1·0) + Sa·(1−Da)·1 + Da·(1−Sa)·0 = 0 for red … the measured
        // ImageMagick form; blue = Da·(1−Sa)·1 = 0.498.
        let o = &out.planes[0].data;
        assert_eq!(o[0], 0);
        assert!((o[2] as i32 - 127).abs() <= 1, "{o:?}");
        assert_eq!(o[3], 255);
    }

    #[test]
    fn placement_offset_gravity_and_outside_overlay() {
        let dst = rgba(6, 4, |_, _| [0, 0, 0, 255]);
        let src = rgba(2, 2, |_, _| [255, 255, 255, 255]);
        let dp = p(6, 4);
        let sp = p(2, 2);
        // Offset placement: the overlay lands at (3, 1).
        let out = Composite::new(CompositeOp::Over)
            .with_offset(3, 1)
            .compose(&dst, dp, &src, sp)
            .unwrap();
        let px = |x: usize, y: usize| out.planes[0].data[(y * 6 + x) * 4];
        assert_eq!(px(3, 1), 255);
        assert_eq!(px(4, 2), 255);
        assert_eq!(px(2, 1), 0);
        assert_eq!(px(5, 3), 0);
        // Gravity south-east with a negative offset.
        let out = Composite::new(CompositeOp::Over)
            .with_gravity(Gravity::SouthEast)
            .with_offset(-1, 0)
            .compose(&dst, dp, &src, sp)
            .unwrap();
        let px = |x: usize, y: usize| out.planes[0].data[(y * 6 + x) * 4];
        assert_eq!(px(3, 2), 255);
        assert_eq!(px(4, 3), 255);
        assert_eq!(px(5, 3), 0);
        // Src outside the overlay: cleared by default, kept when asked.
        let out = Composite::new(CompositeOp::Src)
            .compose(&dst, dp, &src, sp)
            .unwrap();
        assert_eq!(
            out.planes[0].data[(3 * 6 + 5) * 4 + 3],
            0,
            "transparent outside the overlay"
        );
        let out = Composite::new(CompositeOp::Src)
            .with_outside_overlay(false)
            .compose(&dst, dp, &src, sp)
            .unwrap();
        assert_eq!(out.planes[0].data[(3 * 6 + 5) * 4 + 3], 255);
        // Channel mask: only green written.
        let out = Composite::new(CompositeOp::Src)
            .with_channels(ChannelMask::new(false, true, false, false))
            .compose(&dst, dp, &src, sp)
            .unwrap();
        assert_eq!(&out.planes[0].data[..4], &[0, 255, 0, 255]);
        // A gray destination comes back as gray.
        let gdst = VideoFrame {
            pts: None,
            planes: vec![VideoPlane {
                stride: 6,
                data: vec![0; 24],
            }],
        };
        let out = Composite::new(CompositeOp::Over)
            .compose(
                &gdst,
                VideoStreamParams {
                    format: PixelFormat::Gray8,
                    width: 6,
                    height: 4,
                },
                &src,
                sp,
            )
            .unwrap();
        assert_eq!(out.planes[0].stride, 6);
        assert_eq!(out.planes[0].data[0], 255);
        assert_eq!(out.planes[0].data[5], 0);
    }

    #[test]
    fn copy_channels_and_change_mask() {
        let src = rgba(1, 1, |_, _| [10, 20, 30, 40]);
        let dst = rgba(1, 1, |_, _| [100, 110, 120, 255]);
        let run = |op| {
            Composite::new(op)
                .apply_two(&src, &dst, p(1, 1))
                .unwrap()
                .planes[0]
                .data
                .clone()
        };
        assert_eq!(run(CompositeOp::CopyRed), vec![10, 110, 120, 255]);
        assert_eq!(run(CompositeOp::CopyGreen), vec![100, 20, 120, 255]);
        assert_eq!(run(CompositeOp::CopyBlue), vec![100, 110, 30, 255]);
        assert_eq!(run(CompositeOp::CopyAlpha), vec![100, 110, 120, 40]);
        assert_eq!(run(CompositeOp::ChangeMask), vec![100, 110, 120, 255]);
        let same = Composite::new(CompositeOp::ChangeMask)
            .apply_two(&dst, &dst, p(1, 1))
            .unwrap();
        assert_eq!(same.planes[0].data[3], 0);
    }

    /// One source pixel on one destination pixel, in binary32.
    fn one(c: Composite, s: [f32; 4], d: [f32; 4]) -> [f32; 4] {
        let s = FloatImage::from_samples(1, 1, 4, s.to_vec()).unwrap();
        let d = FloatImage::from_samples(1, 1, 4, d.to_vec()).unwrap();
        let o = c.compose_float(&d, &s);
        let p = o.pixel(0, 0);
        [p[0], p[1], p[2], p[3]]
    }

    fn near(what: &str, got: [f32; 4], want: [f32; 4]) {
        for c in 0..4 {
            assert!(
                (got[c] - want[c]).abs() < 1.5e-3,
                "{what}: {got:?} is not {want:?}"
            );
        }
    }

    #[test]
    fn quotients_and_their_zero_divisor_rules() {
        use CompositeOp as O;
        let grey = |c: f32, a: f32| [c, c, c, a];
        // Sca / Dca + Sca(1 − Da) + Dca(1 − Sa), union alpha.
        near(
            "divide",
            one(
                Composite::new(O::DivideDst),
                grey(0.2, 0.45),
                grey(0.45, 0.7),
            ),
            grey(0.486, 0.835),
        );
        near(
            "divide by an opaque colour",
            one(
                Composite::new(O::DivideDst),
                grey(0.2, 1.0),
                grey(0.45, 1.0),
            ),
            grey(0.2 / 0.45, 1.0),
        );
        // A zero destination: the source on white / black.
        near(
            "dividedst by zero",
            one(
                Composite::new(O::DivideDst),
                grey(0.2, 0.45),
                grey(0.0, 0.7),
            ),
            grey(0.64, 0.835),
        );
        near(
            "dividesrc of zero",
            one(
                Composite::new(O::DivideSrc),
                grey(0.2, 0.45),
                grey(0.0, 0.7),
            ),
            grey(0.3, 0.835),
        );
        near(
            "dividesrc by zero",
            one(
                Composite::new(O::DivideSrc),
                grey(0.0, 0.45),
                grey(0.2, 0.7),
            ),
            grey(1.0, 0.835),
        );
        near(
            "dividesrc",
            one(
                Composite::new(O::DivideSrc),
                grey(0.7, 1.0),
                grey(0.45, 1.0),
            ),
            grey(0.45 / 0.7, 1.0),
        );
    }

    #[test]
    fn modulus_wraps_weighted_colour_and_alpha() {
        use CompositeOp as O;
        let grey = |c: f32, a: f32| [c, c, c, a];
        near(
            "add",
            one(
                Composite::new(O::ModulusAdd),
                grey(0.7, 0.45),
                grey(1.0, 0.7),
            ),
            grey(0.015, 0.15),
        );
        near(
            "add, opaque",
            one(
                Composite::new(O::ModulusAdd),
                grey(0.7, 1.0),
                grey(0.45, 1.0),
            ),
            grey(0.15, 1.0),
        );
        // A whole colour wraps to 0, a whole alpha stays 1.
        near(
            "add to one",
            one(
                Composite::new(O::ModulusAdd),
                grey(1.0, 1.0),
                grey(0.0, 0.0),
            ),
            grey(0.0, 1.0),
        );
        near(
            "subtract",
            one(
                Composite::new(O::ModulusSubtract),
                grey(0.2, 0.45),
                grey(1.0, 0.7),
            ),
            grey(0.39, 0.75),
        );
        near(
            "subtract, opaque",
            one(
                Composite::new(O::ModulusSubtract),
                grey(0.2, 1.0),
                grey(0.45, 1.0),
            ),
            grey(0.75, 0.0),
        );
    }

    #[test]
    fn reflect_hard_mix_blend_and_bumpmap() {
        use CompositeOp as O;
        let grey = |c: f32, a: f32| [c, c, c, a];
        near(
            "reflect",
            one(Composite::new(O::Reflect), grey(0.7, 0.45), grey(0.45, 0.7)),
            grey(0.835 * 0.49 / 0.55, 0.2025 / 0.3),
        );
        near(
            "reflect under a clear source",
            one(Composite::new(O::Reflect), grey(0.7, 0.0), grey(1.0, 0.7)),
            grey(0.7, 0.0),
        );
        // Hard mix: white where the colours sum past one.
        for (s, d, want) in [
            (0.7, 0.45, 1.0),
            (0.2, 0.45, 0.0),
            (1.0, 0.0, 1.0),
            (0.0, 1.0, 0.0),
        ] {
            near(
                "hardmix",
                one(Composite::new(O::HardMix), grey(s, 1.0), grey(d, 1.0)),
                grey(want, 1.0),
            );
        }
        // Blend: weighted premultiplied sum over the alpha held to 1.
        near(
            "blend 30",
            one(
                Composite::new(O::Blend).with_args([30.0]),
                grey(0.2, 0.45),
                grey(0.45, 0.7),
            ),
            grey(0.396, 0.625),
        );
        near(
            "blend 40x80",
            one(
                Composite::new(O::Blend).with_args([40.0, 80.0]),
                grey(0.2, 1.0),
                grey(0.45, 1.0),
            ),
            grey(0.44, 1.0),
        );
        // Bumpmap scales colour and alpha by the source's intensity.
        near(
            "bumpmap",
            one(
                Composite::new(O::Bumpmap),
                [0.5, 0.5, 0.5, 1.0],
                [0.8, 0.4, 0.2, 0.6],
            ),
            [0.4, 0.2, 0.1, 0.3],
        );
        let d = [0.8, 0.4, 0.2, 0.6];
        near(
            "copyblack on rgb",
            one(Composite::new(O::CopyBlack), [0.1, 0.9, 0.3, 1.0], d),
            d,
        );
    }

    #[test]
    fn hue_chroma_luma_exchanges() {
        use CompositeOp as O;
        let s = [0.623, 0.742, 0.795, 1.0];
        let d = [0.357, 0.258, 0.298, 1.0];
        near(
            "hue",
            one(Composite::new(O::Hue), s, d),
            [0.241, 0.309, 0.340, 1.0],
        );
        near(
            "saturate",
            one(Composite::new(O::Saturate), s, d),
            [0.405, 0.233, 0.303, 1.0],
        );
        near(
            "luminize",
            one(Composite::new(O::Luminize), s, d),
            [0.777, 0.678, 0.718, 1.0],
        );
        near(
            "colorize",
            one(Composite::new(O::Colorize), s, d),
            [0.203, 0.322, 0.375, 1.0],
        );
        // Coverage does not blend the colour; the larger alpha stands.
        let (ps, pd) = ([s[0], s[1], s[2], 0.2], [d[0], d[1], d[2], 0.7]);
        near(
            "luminize, partial",
            one(Composite::new(O::Luminize), ps, pd),
            [0.777, 0.678, 0.718, 0.7],
        );
        let clear = [s[0], s[1], s[2], 0.0];
        near(
            "hue, clear source",
            one(Composite::new(O::Hue), clear, pd),
            pd,
        );
        near(
            "hue, clear destination",
            one(Composite::new(O::Hue), ps, [d[0], d[1], d[2], 0.0]),
            ps,
        );
        // Luma is kept by the three that take the destination's.
        for op in [O::Hue, O::Saturate, O::Colorize] {
            let o = one(
                Composite::new(op),
                [0.3, 0.5, 0.6, 1.0],
                [0.5, 0.45, 0.4, 1.0],
            );
            assert!((luma601(o[0], o[1], o[2]) - luma601(0.5, 0.45, 0.4)).abs() < 1e-4);
        }
        // Modulate: luma moved by the source's intensity about mid-grey,
        // chroma scaled.
        near(
            "modulate 150,50",
            one(Composite::new(O::Modulate).with_args([150.0, 50.0]), s, d),
            [0.986, 0.936, 0.956, 1.0],
        );
        let mid = [0.5, 0.5, 0.5, 1.0];
        near(
            "modulate by mid-grey",
            one(Composite::new(O::Modulate), mid, d),
            d,
        );
    }

    /// A destination whose red and green are its coordinates over 64.
    fn coordinates(w: u32, h: u32) -> FloatImage {
        let mut data = Vec::new();
        for y in 0..h {
            for x in 0..w {
                data.extend([x as f32 / 64.0, y as f32 / 64.0, 0.25, 1.0]);
            }
        }
        FloatImage::from_samples(w, h, 4, data).unwrap()
    }

    fn flat_map(w: u32, h: u32, px: [f32; 4]) -> FloatImage {
        FloatImage::from_samples(w, h, 4, px.repeat((w * h) as usize)).unwrap()
    }

    #[test]
    fn displace_and_distort_read_the_destination_through_the_map() {
        use CompositeOp as O;
        let (w, h) = (40, 30);
        let dst = coordinates(w, h);
        let at = |o: &FloatImage, x: u32, y: u32| {
            let p = o.pixel(x, y);
            (p[0] * 64.0, p[1] * 64.0, p[3])
        };
        let close = |got: (f32, f32, f32), want: (f32, f32, f32)| {
            assert!(
                (got.0 - want.0).abs() < 1e-3
                    && (got.1 - want.1).abs() < 1e-3
                    && (got.2 - want.2).abs() < 1e-4,
                "{got:?} is not {want:?}"
            );
        };
        // Without arguments a full map value reaches half the extent.
        let map = flat_map(w, h, [0.75, 0.5, 0.5, 1.0]);
        let o = Composite::new(O::Displace).compose_float(&dst, &map);
        close(at(&o, 20, 15), (29.75, 15.0, 1.0));
        close(at(&o, 5, 7), (14.75, 7.0, 1.0));
        // Pixels of displacement at a full map value; the map's alpha
        // scales the result's; positions past the edge read the edge.
        let map = flat_map(w, h, [0.0, 0.75, 0.5, 0.5]);
        let o = Composite::new(O::Displace)
            .with_args([10.0, 4.0])
            .compose_float(&dst, &map);
        close(at(&o, 20, 15), (10.0, 17.0, 0.5));
        close(at(&o, 5, 7), (0.0, 9.0, 0.5));
        // Distort: the same offset from the map's centre, for every pixel.
        let map = flat_map(w, h, [0.75, 0.25, 0.5, 1.0]);
        let o = Composite::new(O::Distort)
            .with_args([10.0, 4.0])
            .compose_float(&dst, &map);
        close(at(&o, 20, 15), (24.5, 12.5, 1.0));
        close(at(&o, 5, 7), (24.5, 12.5, 1.0));
        let o = Composite::new(O::Distort).compose_float(&dst, &map);
        close(at(&o, 3, 3), (29.25, 7.25, 1.0));
    }

    #[test]
    fn blur_map_spreads_by_the_map_value() {
        use CompositeOp as O;
        let (w, h) = (41, 31);
        let mut dst = flat_map(w, h, [0.0, 0.0, 0.0, 1.0]);
        dst.pixel_mut(20, 15)[..3].copy_from_slice(&[1.0; 3]);
        let spread = |map: [f32; 4], args: &[f32]| {
            let o = Composite::new(O::Blur)
                .with_args(args.to_vec())
                .compose_float(&dst, &flat_map(w, h, map));
            let (mut n, mut xx, mut yy, mut xy) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for y in 0..h {
                for x in 0..w {
                    let v = o.pixel(x, y)[0] as f64;
                    let (dx, dy) = (x as f64 - 20.0, y as f64 - 15.0);
                    n += v;
                    xx += v * dx * dx;
                    yy += v * dy * dy;
                    xy += v * dx * dy;
                }
            }
            (o, n, (xx / n).sqrt(), (yy / n).sqrt(), xy / n)
        };
        // No arguments: the destination as it is.
        let (o, ..) = spread([1.0, 1.0, 0.0, 1.0], &[]);
        assert_eq!(o.samples(), dst.samples());
        // Deviations Sr·X by Sg·Y.
        let (_, n, sx, sy, _) = spread([1.0, 0.5, 0.0, 1.0], &[3.0, 4.0]);
        assert!((n - 1.0).abs() < 1e-3, "mass {n}");
        assert!(
            (sx - 2.92).abs() < 0.1 && (sy - 1.97).abs() < 0.1,
            "{sx} {sy}"
        );
        // A zero map value still blurs by half a pixel.
        let (o, n, ..) = spread([0.0, 0.0, 0.0, 1.0], &[5.0]);
        assert!((n - 1.0).abs() < 1e-4);
        assert!((o.pixel(20, 15)[0] - 0.6193).abs() < 1e-3);
        assert!((o.pixel(21, 15)[0] - 0.0838).abs() < 1e-3);
        assert_eq!(o.pixel(22, 15)[0], 0.0);
        // The third argument turns the ellipse.
        let (.., cov) = spread([0.5, 1.0, 0.0, 1.0], &[3.0, 3.0, 30.0]);
        assert!((cov + 2.9).abs() < 0.3, "covariance {cov}");
    }
}
