//! Rescale a frame to arbitrary dimensions.
//!
//! Every byte-addressable layout is taken: each image plane is unpacked
//! to `f32` samples by its storage ([`SampleKind`]), resampled on its
//! own grid — a subsampled chroma plane goes from `ceil(W/sx) ×
//! ceil(H/sy)` to `ceil(W'/sx) × ceil(H'/sy)`, never through the luma
//! grid — and quantised back to the plane's own depth: 8-bit to
//! `0..=255`, a 10/12/14/16-bit word to `0..=2^bits − 1`, a binary32
//! sample left unclamped. `Pal8` keeps its indices under
//! [`Interpolation::Nearest`] (indices are identifiers, not
//! magnitudes); the interpolating kernels take it through the
//! packed-RGB hop and emit `Rgba`.

use crate::layout::{self, PlaneGeometry, SampleKind};
use crate::resize_stream::{
    Bilinear, Contribs, Mesh, Prep, RowSource, Rows, Samples, Separable, Transfer, pack_row,
};
use crate::{PixelFilter, VideoStreamParams};
use oxideav_core::{Error, PixelFormat, VideoFrame, VideoPlane};

/// How samples are reconstructed during rescale.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Interpolation {
    /// Nearest-neighbour — fast, blocky. Good for pixel art.
    Nearest,
    /// Bilinear — smooth, default for natural images.
    #[default]
    Bilinear,
    /// Bicubic — separable 4-tap cubic convolution using the uniform
    /// Catmull-Rom cubic of `docs/image/filter/curve-interpolation.md`
    /// §3.1 (`m_i = (p_{i+1} − p_{i−1}) / 2`). Sharper than bilinear on
    /// upscale (it preserves more high-frequency detail because the
    /// interpolating cubic has a steeper transition band) and can ring
    /// slightly at hard edges (the cubic's negative side-lobes), which
    /// is the standard quality/overshoot trade for cubic reconstruction.
    /// Border taps clamp to the nearest in-bounds sample.
    Bicubic,
    /// Area-average ("box") resampling — every output pixel is the mean
    /// of the source pixels its footprint covers. This is the correct
    /// **downscale** kernel: a point-sampling kernel (nearest / bilinear /
    /// bicubic) reads only a few source taps per output pixel and so
    /// aliases when the scale factor drops below ~0.5, whereas the area
    /// average integrates the *entire* shrinking footprint and is
    /// alias-free by construction. The footprint is the half-open source
    /// interval `[x·sx, (x+1)·sx)` weighted by fractional pixel coverage
    /// at the two ragged ends, so non-integer ratios are handled exactly.
    /// On upscale (footprint < 1 px) it degenerates to nearest-neighbour.
    Area,
    /// Lanczos windowed-sinc resampling with lobe count `a` (`a = 2` and
    /// `a = 3` are the usual choices; `a = 3` is the sharper default).
    ///
    /// The ideal band-limited reconstruction kernel is the normalised
    /// cardinal sine `sinc(x) = sin(πx)/(πx)`, whose infinite support is
    /// impractical. Lanczos truncates it with a second, wider sinc window
    /// so the kernel has compact support `[−a, a]`:
    ///
    /// ```text
    ///   L(x) = sinc(x) · sinc(x / a)     for |x| < a
    ///        = 0                          otherwise
    /// ```
    ///
    /// `L(0) = 1` and `L(k) = 0` at every non-zero integer `k`, so the
    /// kernel *interpolates* the samples (an unscaled unit-scale pass
    /// reproduces the input exactly at integer positions). Unlike the
    /// point-sampling kernels above, this variant runs through the general
    /// separable driver that **scales the kernel by the resampling ratio on
    /// downscale** (`weight(x) = L(x / s) / s` for shrink factor `s > 1`),
    /// so the reconstruction filter doubles as the anti-alias low-pass and
    /// is alias-free below 0.5× the way [`Interpolation::Area`] is — while
    /// keeping the sharper windowed-sinc frequency response on upscale.
    /// Border taps clamp to the nearest in-bounds sample; the per-output
    /// weights are renormalised to sum to 1 so flat input reproduces
    /// exactly even against a clamped edge.
    Lanczos {
        /// Number of sinc lobes on each side of the centre (support
        /// radius). Clamped to `1..=8`; `0` is treated as `1`.
        a: u8,
    },
    /// Separable cubic convolution from the two-parameter Mitchell–Netravali
    /// family `BC(B, C)`. `Mitchell = BC(1/3, 1/3)` is the balanced default
    /// (a good blur/ring compromise for photographic resampling); the
    /// uniform Catmull–Rom of [`Interpolation::Bicubic`] is `BC(0, 1/2)`.
    ///
    /// The piecewise cubic (support `[−2, 2]`) is
    ///
    /// ```text
    ///   6·k(x) = (12−9B−6C)|x|³ + (−18+12B+6C)|x|²           + (6−2B)       , |x|<1
    ///          = (−B−6C)|x|³    + (6B+30C)|x|²   + (−12B−48C)|x| + (8B+24C)  , 1≤|x|<2
    ///          = 0                                                          , |x|≥2
    /// ```
    ///
    /// with `B = C = 1/3`. Runs through the same anti-aliasing separable
    /// driver as [`Interpolation::Lanczos`] (kernel scaled by the shrink
    /// ratio on downscale), so it low-passes correctly when shrinking.
    Mitchell,
    /// Separable cubic B-spline reconstruction — the `BC(1, 0)` member of
    /// the Mitchell–Netravali family (see [`Interpolation::Mitchell`] for
    /// the shared piecewise form). This kernel is everywhere non-negative,
    /// so it never rings or overshoots, at the cost of being the softest of
    /// the cubics: `k(0) = 2/3`, `k(±1) = 1/6`, so it does **not**
    /// interpolate the samples (it approximates them, blurring slightly).
    /// The right choice when smoothness matters more than edge sharpness.
    /// Runs through the anti-aliasing separable driver.
    BSpline,
    /// One of the named resize filters, tuned by
    /// [`Resize::with_filter_options`]. [`ResampleFilter::Point`] is the
    /// point-sampling path ([`Interpolation::Nearest`]); every other
    /// filter runs through the separable pipeline with the reduction-side
    /// widening and the measured tap-range and edge rules.
    Filter(ResampleFilter),
}

/// Rescale to `target_width × target_height`.
#[derive(Clone, Debug)]
pub struct Resize {
    target_width: u32,
    target_height: u32,
    interp: Interpolation,
    options: FilterOptions,
    cylindrical: bool,
    linear_light: bool,
    /// Staged reduction (see [`crate::Thumbnail`]): a point-sampling and
    /// a box-averaging stage ahead of the kernel when the reduction is
    /// large.
    staged: bool,
}

/// The layouts whose samples are RGB or grey intensities (and alpha):
/// the ones a linear-light resize works on directly. Everything else
/// reaches it through a conversion to one of these.
const INTENSITY_LAYOUTS: &[PixelFormat] = &[
    PixelFormat::Rgba,
    PixelFormat::Rgb24,
    PixelFormat::Gray8,
    PixelFormat::Bgr24,
    PixelFormat::Bgra,
    PixelFormat::Argb,
    PixelFormat::Abgr,
    PixelFormat::Ya8,
    PixelFormat::Gbrp8,
    PixelFormat::Gbrap8,
    PixelFormat::RgbaF32Le,
    PixelFormat::RgbF32Le,
    PixelFormat::GrayF32Le,
    PixelFormat::GbrpF32Le,
    PixelFormat::GbrapF32Le,
    PixelFormat::Rgb48Le,
    PixelFormat::Rgba64Le,
    PixelFormat::Gray16Le,
    PixelFormat::Gray10Le,
    PixelFormat::Gray12Le,
    PixelFormat::Ya16Le,
    PixelFormat::Gbrp10Le,
    PixelFormat::Gbrap10Le,
    PixelFormat::Gbrp12Le,
    PixelFormat::Gbrap12Le,
    PixelFormat::Gbrp14Le,
    PixelFormat::Gbrap14Le,
    PixelFormat::Gbrp16Le,
    PixelFormat::Gbrap16Le,
];

/// `true` for the planar GBR layouts that carry alpha as a fourth plane.
fn has_alpha_plane(fmt: PixelFormat) -> bool {
    matches!(
        fmt,
        PixelFormat::Gbrap8
            | PixelFormat::Gbrap10Le
            | PixelFormat::Gbrap12Le
            | PixelFormat::Gbrap14Le
            | PixelFormat::Gbrap16Le
            | PixelFormat::GbrapF32Le
    )
}

impl Resize {
    /// Create a resize filter targeting the given output dimensions.
    pub fn new(target_width: u32, target_height: u32) -> Self {
        Self {
            target_width: target_width.max(1),
            target_height: target_height.max(1),
            interp: Interpolation::default(),
            options: FilterOptions::new(),
            cylindrical: false,
            linear_light: false,
            staged: false,
        }
    }

    /// Reduce in stages when the reduction is large: with both
    /// reduction factors at least 5, point-sample to four times the
    /// target first; with both at least 3, box-average to twice the
    /// target; then the kernel. The stages hand each other unrounded
    /// samples.
    pub(crate) fn staged(mut self) -> Self {
        self.staged = true;
        self
    }

    /// Apply the kernel cylindrically instead of separably: every output
    /// pixel gathers the source pixels inside an ellipse (the kernel's
    /// disc stretched by the two scale factors) weighted by the kernel
    /// evaluated at the radial distance, in one pass. The response is
    /// the same in every direction — diagonals are treated like rows and
    /// columns — at a higher cost per pixel than the two separable
    /// passes. A windowed sinc takes its radial (jinc) form; the point
    /// and nearest selectors stay point reads and
    /// [`Interpolation::Area`] stays the exact rectangle average.
    pub fn with_cylindrical(mut self, cylindrical: bool) -> Self {
        self.cylindrical = cylindrical;
        self
    }

    /// Resample in linear light: the colour samples are taken through
    /// the sRGB decoding curve before the kernel and back through the
    /// encoding curve after it (alpha is left as it is), so averaging
    /// mixes light, not code values — a fine dark / bright pattern
    /// shrinks to the tone it has when seen from afar instead of a
    /// darker one. Layouts that are not RGB or grey intensities (YUV,
    /// CMYK) are converted to RGB for the resize and back.
    pub fn with_linear_light(mut self, linear_light: bool) -> Self {
        self.linear_light = linear_light;
        self
    }

    /// `true` when the kernel is applied cylindrically.
    pub fn cylindrical(&self) -> bool {
        self.cylindrical
    }

    /// `true` when the resize runs in linear light.
    pub fn linear_light(&self) -> bool {
        self.linear_light
    }

    /// The radial filter the cylindrical path uses for the selector
    /// (`None` for the point reads).
    fn radial_filter(&self) -> Option<(ResampleFilter, FilterOptions)> {
        let o = self.options;
        Some(match self.interp {
            // Point reads have no footprint, and the area average is the
            // exact integral over the output pixel's own rectangle.
            Interpolation::Nearest
            | Interpolation::Area
            | Interpolation::Filter(ResampleFilter::Point) => return None,
            Interpolation::Bilinear => (ResampleFilter::Triangle, o),
            Interpolation::Bicubic => (ResampleFilter::Catrom, o),
            Interpolation::Lanczos { a } => (
                ResampleFilter::Lanczos,
                FilterOptions::new().with_lobes(a.clamp(1, 8) as u32),
            ),
            Interpolation::Mitchell => (ResampleFilter::Mitchell, o),
            Interpolation::BSpline => (ResampleFilter::Cubic, o),
            Interpolation::Filter(f) => (f, o),
        })
    }

    /// Choose the interpolation kernel.
    pub fn with_interpolation(mut self, interp: Interpolation) -> Self {
        self.interp = interp;
        self
    }

    /// Choose one of the named filters.
    pub fn with_filter(mut self, filter: ResampleFilter) -> Self {
        self.interp = Interpolation::Filter(filter);
        self
    }

    /// Expert overrides for a named filter (blur, support, lobes, window,
    /// sigma, `B` / `C`, Kaiser `β`).
    pub fn with_filter_options(mut self, options: FilterOptions) -> Self {
        self.options = options;
        self
    }

    /// The output extent.
    pub fn target(&self) -> (u32, u32) {
        (self.target_width, self.target_height)
    }

    /// The selected kernel.
    pub fn interpolation(&self) -> Interpolation {
        self.interp
    }

    /// `true` when the kernel point-samples (no averaging): `Nearest`
    /// and the `Point` filter.
    fn is_point_sampling(&self) -> bool {
        matches!(
            self.interp,
            Interpolation::Nearest | Interpolation::Filter(ResampleFilter::Point)
        )
    }
}

impl PixelFilter for Resize {
    /// Every byte-addressable layout for the nearest-neighbour kernel;
    /// every byte-addressable layout but `Pal8` for the interpolating
    /// kernels (a palette index cannot be averaged — `Pal8` then takes
    /// the packed-RGB hop and the output is `Rgba`).
    fn accepted_formats(&self) -> &'static [PixelFormat] {
        if self.is_point_sampling() {
            layout::BYTE_ADDRESSABLE
        } else if self.linear_light {
            INTENSITY_LAYOUTS
        } else {
            layout::BYTE_ADDRESSABLE_SAMPLED
        }
    }

    fn apply_pixels(
        &self,
        input: &VideoFrame,
        params: VideoStreamParams,
    ) -> Result<VideoFrame, Error> {
        let fmt = params.format;
        let kind = layout::sample_kind(fmt).ok_or_else(|| {
            Error::unsupported(format!(
                "oxideav-image-filter: Resize does not take {fmt:?}"
            ))
        })?;
        if fmt == PixelFormat::Pal8 && !self.is_point_sampling() {
            return Err(Error::unsupported(
                "oxideav-image-filter: Resize takes Pal8 with Interpolation::Nearest only \
                 (palette indices are identifiers, not magnitudes)",
            ));
        }
        let new_w = self.target_width;
        let new_h = self.target_height;

        let mut new_planes: Vec<VideoPlane> = Vec::with_capacity(input.planes.len());
        for (idx, plane) in input.planes.iter().enumerate() {
            let src_g =
                layout::plane_geometry(fmt, idx, params.width, params.height).ok_or_else(|| {
                    Error::invalid(format!(
                        "oxideav-image-filter: Resize: {fmt:?} has no plane {idx}"
                    ))
                })?;
            let dst_g = layout::plane_geometry(fmt, idx, new_w, new_h).unwrap_or(src_g);
            let (dw, dh) = (dst_g.width as usize, dst_g.height as usize);
            let plane_ch = (src_g.position_bytes / kind.bytes()).max(1);
            let alpha_index = packed_alpha_index(fmt);
            // Linear light: decode the intensity samples (never alpha).
            let linear = self.linear_light
                && !self.is_point_sampling()
                && !(has_alpha_plane(fmt) && idx == 3);
            // The cylindrical resize gathers each output pixel from a
            // disc of the whole plane.
            if self.cylindrical
                && plane_ch <= crate::resample_engine::MAX_CH
                && let Some((filter, options)) = self.radial_filter()
            {
                let full = kind.max_code().map(|m| m as f32).unwrap_or(1.0);
                let mut samples = unpack(plane, src_g, kind);
                if linear {
                    transfer(&mut samples, alpha_index, full, to_linear_light);
                }
                let mut out = resample_cylindrical(
                    &samples,
                    dw,
                    dh,
                    filter,
                    &options,
                    alpha_index.filter(|_| samples.ch > 1),
                    full,
                );
                if linear {
                    transfer(&mut out, alpha_index, full, from_linear_light);
                }
                new_planes.push(pack(&out, kind));
                continue;
            }
            // Everything else is a row pipeline from the plane's storage
            // to the output's.
            let src_extent = (src_g.width as usize, src_g.height as usize);
            if self.is_point_sampling() {
                new_planes.push(nearest_plane(plane, src_g, (dw, dh)));
                continue;
            }
            let job = PlaneJob::new(plane, src_g, kind, alpha_index, linear);
            // The extents of the stages ahead of the kernel, on this
            // plane's own grid: the point-sampled view (if any) and the
            // box average.
            let mut stages: Option<Stages> = None;
            if self.staged {
                let at_least = |k: u64| {
                    params.width as u64 >= k * new_w as u64
                        && params.height as u64 >= k * new_h as u64
                };
                let plane_extent = |k: u32| {
                    layout::plane_geometry(fmt, idx, new_w * k, new_h * k)
                        .map(|g| (g.width as usize, g.height as usize))
                };
                if at_least(3)
                    && let Some(boxed) = plane_extent(2)
                {
                    let picked = if at_least(5) { plane_extent(4) } else { None };
                    stages = Some(Stages { picked, boxed });
                }
            }
            let tables =
                |from: (usize, usize)| AxisTables::new(self.interp, &self.options, from, (dw, dh));
            let out = match (stages, tables(src_extent)) {
                (
                    Some(Stages {
                        picked,
                        boxed: (bw, bh),
                    }),
                    Some(_),
                ) => {
                    // The box stage, from the plane or from its
                    // point-sampled view, into a small float picture of
                    // prepared samples; the kernel runs from that.
                    let from = picked.unwrap_or(src_extent);
                    let boxing = AxisTables::new(
                        Interpolation::Filter(ResampleFilter::Box),
                        &FilterOptions::new(),
                        from,
                        (bw, bh),
                    )
                    .expect("the box filter is a tabulated kernel");
                    let source = || match picked {
                        Some((pw, ph)) => RowSource::Picked {
                            plane,
                            kind,
                            position_bytes: src_g.position_bytes,
                            cols: (0..pw)
                                .map(|x| {
                                    crate::Sample::source_index(x as u32, pw as u32, src_g.width)
                                        as usize
                                        * src_g.position_bytes
                                })
                                .collect(),
                            rows: (0..ph)
                                .map(|y| {
                                    crate::Sample::source_index(y as u32, ph as u32, src_g.height)
                                        as usize
                                })
                                .collect(),
                        },
                        None => job.source(),
                    };
                    let boxed = |premultiply: bool| {
                        boxing
                            .separable(source(), job.prep(premultiply), from, bw, plane_ch)
                            .collect()
                    };
                    let main = boxed(job.covered.is_some());
                    let plain = job.needs_plain().then(|| boxed(false));
                    let last = tables((bw, bh)).expect("tabulated for every extent");
                    let kernel = |mid| {
                        last.separable(
                            RowSource::Floats(mid),
                            Prep::none(plane_ch),
                            (bw, bh),
                            dw,
                            plane_ch,
                        )
                    };
                    let plain = plain.as_ref().map(kernel);
                    job.finish(&kernel(&main), plain.as_ref(), (dw, dh))
                }
                (_, Some(tables)) => job.stream((dw, dh), |source, prep| {
                    tables.separable(source, prep, src_extent, dw, plane_ch)
                }),
                (_, None) => job.stream((dw, dh), |source, prep| {
                    Bilinear::new(source, prep, src_extent, (dw, dh), plane_ch)
                }),
            };
            new_planes.push(out);
        }

        Ok(VideoFrame {
            pts: input.pts,
            planes: new_planes,
        })
    }
}

/// The sRGB decoding curve (IEC 61966-2-1) of a normalised code,
/// continued past 1 by its power segment and odd about zero, so
/// scene-referred float samples keep their range and sign.
fn to_linear_light(v: f32) -> f32 {
    let a = v.abs();
    let l = if a <= 0.04045 {
        a / 12.92
    } else {
        ((a + 0.055) / 1.055).powf(2.4)
    };
    l.copysign(v)
}

/// Inverse of [`to_linear_light`].
fn from_linear_light(l: f32) -> f32 {
    let a = l.abs();
    let v = if a <= 0.003_130_8 {
        a * 12.92
    } else {
        1.055 * a.powf(1.0 / 2.4) - 0.055
    };
    v.copysign(l)
}

/// Take every intensity sample of a plane through `curve` on the
/// normalised scale (`full` is the storage's full-scale code); the
/// sample at `alpha` is left alone.
fn transfer(s: &mut Samples, alpha: Option<usize>, full: f32, curve: fn(f32) -> f32) {
    let ch = s.ch;
    let alpha = alpha.filter(|_| ch > 1);
    let inv = 1.0 / full;
    crate::exec::par_rows(&mut s.data, (s.w * ch).max(1), |_, line| {
        for px in line.chunks_exact_mut(ch) {
            for (c, v) in px.iter_mut().enumerate() {
                if Some(c) != alpha {
                    *v = curve(*v * inv) * full;
                }
            }
        }
    });
}

/// Cylindrical resampling of one plane to `dw × dh`: an elliptical
/// weighted average under the resize's own Jacobian `diag(sw/dw,
/// sh/dh)`, edge samples replicated, colour weighted by coverage when
/// the plane carries alpha at `alpha`.
fn resample_cylindrical(
    src: &Samples,
    dw: usize,
    dh: usize,
    filter: ResampleFilter,
    opts: &FilterOptions,
    alpha: Option<usize>,
    full: f32,
) -> Samples {
    use crate::resample_engine::{AxisScale, EdgeColours, EwaKernel, Gather, Source, View, render};
    let (sw, sh, ch) = (src.w, src.h, src.ch);
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return Samples {
            w: dw,
            h: dh,
            ch,
            data: vec![0.0; dw * dh * ch],
        };
    }
    if (sw, sh) == (dw, dh) {
        // Nothing to resample: the samples are the output's.
        return Samples {
            w: dw,
            h: dh,
            ch,
            data: src.data.clone(),
        };
    }
    let kernel = EwaKernel::new(&RadialKernel::cylindrical(filter, opts));
    let source = Source::new(
        &src.data,
        sw,
        sh,
        ch,
        alpha,
        full,
        crate::VirtualPixel::Edge,
        EdgeColours::default(),
    );
    let map = AxisScale(sw as f64 / dw as f64, sh as f64 / dh as f64);
    let view = View {
        width: dw,
        height: dh,
        x: 0.0,
        y: 0.0,
        scale: 1.0,
    };
    Samples {
        w: dw,
        h: dh,
        ch,
        data: render(&source, &map, view, &Gather::Ewa(kernel), [0.0; 4]),
    }
}

/// The position of alpha among a packed pixel's samples, for the packed
/// layouts that carry one (`None` otherwise — planar alpha is its own
/// plane and is resampled as one).
fn packed_alpha_index(fmt: PixelFormat) -> Option<usize> {
    match fmt {
        PixelFormat::Rgba | PixelFormat::Bgra | PixelFormat::Rgba64Le | PixelFormat::RgbaF32Le => {
            Some(3)
        }
        PixelFormat::Argb | PixelFormat::Abgr => Some(0),
        PixelFormat::Ya8 | PixelFormat::Ya16Le => Some(1),
        _ => None,
    }
}

/// Unpack a plane's visible samples to `f32` by its storage kind.
fn unpack(plane: &VideoPlane, g: PlaneGeometry, kind: SampleKind) -> Samples {
    let w = g.width as usize;
    let h = g.height as usize;
    let ch = (g.position_bytes / kind.bytes()).max(1);
    let mut data = vec![0.0f32; w * h * ch];
    crate::exec::par_rows(&mut data, w * ch, |y, out| {
        let row = &plane.data[y * plane.stride..y * plane.stride + g.row_bytes];
        match kind {
            SampleKind::U8 => {
                for (d, &b) in out.iter_mut().zip(row) {
                    *d = b as f32;
                }
            }
            SampleKind::U16 { .. } => {
                for (d, c) in out.iter_mut().zip(row.as_chunks::<2>().0) {
                    *d = u16::from_le_bytes(*c) as f32;
                }
            }
            SampleKind::F32 => {
                for (d, c) in out.iter_mut().zip(row.as_chunks::<4>().0) {
                    *d = f32::from_le_bytes(*c);
                }
            }
        }
    });
    Samples { w, h, ch, data }
}

/// Quantise resampled `f32` samples back to the plane's storage: round
/// to nearest and clamp to the depth's full scale for integer words,
/// write binary32 as-is (no clamp — scene-referred values keep their
/// range).
fn pack(s: &Samples, kind: SampleKind) -> VideoPlane {
    let positions = s.w * s.ch;
    let stride = positions * kind.bytes();
    let mut out = vec![0u8; stride * s.h];
    if stride == 0 {
        return VideoPlane { stride, data: out };
    }
    crate::exec::par_rows(&mut out, stride, |y, row| {
        pack_row(&s.data[y * positions..(y + 1) * positions], kind, row);
    });
    VideoPlane { stride, data: out }
}

/// The tabulated taps of both axes of a separable selector, with the
/// per-output divisors of the area average.
struct AxisTables {
    cx: Contribs,
    cy: Contribs,
    div_x: Option<Vec<f32>>,
    div_y: Option<Vec<f32>>,
}

impl AxisTables {
    /// The tables of `interp` for a `sw × sh → dw × dh` resize (`None`
    /// for the point read and the bilinear blend, which are not
    /// tabulated passes).
    fn new(
        interp: Interpolation,
        opts: &FilterOptions,
        (sw, sh): (usize, usize),
        (dw, dh): (usize, usize),
    ) -> Option<Self> {
        let scale_x = sw as f32 / dw as f32;
        let scale_y = sh as f32 / dh as f32;
        match interp {
            Interpolation::Nearest
            | Interpolation::Bilinear
            | Interpolation::Filter(ResampleFilter::Point) => None,
            // The area average integrates the whole source footprint
            // of each output pixel: overlaps as weights, the
            // footprint's length as divisor.
            Interpolation::Area => {
                let (cx, len_x) = area_table(dw, sw, scale_x);
                let (cy, len_y) = area_table(dh, sh, scale_y);
                Some(Self {
                    cx,
                    cy,
                    div_x: Some(len_x),
                    div_y: Some(len_y),
                })
            }
            // Separable 4-tap cubic convolution with the uniform
            // Catmull-Rom weights of curve-interpolation.md §3.1 at the
            // fractional source position, border taps replicated.
            Interpolation::Bicubic => Some(Self {
                cx: catmull_rom_table(dw, sw, scale_x),
                cy: catmull_rom_table(dh, sh, scale_y),
                div_x: None,
                div_y: None,
            }),
            // The windowed-sinc / parametric-cubic family and the named
            // filters: the kernel widened by the reduction factor.
            _ => {
                let kernel = Kernel::from_interpolation(interp, opts)?;
                Some(Self {
                    cx: axis_contributions(dw, sw, &kernel),
                    cy: axis_contributions(dh, sh, &kernel),
                    div_x: None,
                    div_y: None,
                })
            }
        }
    }

    /// The row pipeline over these tables.
    fn separable<'a>(
        &'a self,
        source: RowSource<'a>,
        prep: Prep,
        src: (usize, usize),
        dw: usize,
        ch: usize,
    ) -> Separable<'a> {
        Separable::new(
            source,
            prep,
            src,
            dw,
            ch,
            &self.cx,
            &self.cy,
            self.div_x.as_deref(),
            self.div_y.as_deref(),
        )
    }
}

/// Whether a packed plane has any pixel that is not fully opaque, and
/// any with no coverage at all (alpha at `ai` of `ch` samples).
fn alpha_scan(
    plane: &VideoPlane,
    g: PlaneGeometry,
    kind: SampleKind,
    ai: usize,
    ch: usize,
) -> (bool, bool) {
    let (mut translucent, mut vacant) = (false, false);
    for y in 0..g.height as usize {
        let row = &plane.data[y * plane.stride..y * plane.stride + g.row_bytes];
        match kind {
            SampleKind::U8 => {
                for px in row.chunks_exact(ch) {
                    translucent |= px[ai] != 255;
                    vacant |= px[ai] == 0;
                }
            }
            SampleKind::U16 { bits } => {
                let full = ((1u32 << bits) - 1) as u16;
                for px in row.chunks_exact(ch * 2) {
                    let a = u16::from_le_bytes([px[ai * 2], px[ai * 2 + 1]]);
                    translucent |= a != full;
                    vacant |= a == 0;
                }
            }
            SampleKind::F32 => {
                for px in row.chunks_exact(ch * 4) {
                    let a = f32::from_le_bytes([
                        px[ai * 4],
                        px[ai * 4 + 1],
                        px[ai * 4 + 2],
                        px[ai * 4 + 3],
                    ]);
                    translucent |= a != 1.0;
                    vacant |= a <= 0.0;
                }
            }
        }
        if translucent && vacant {
            break;
        }
    }
    (translucent, vacant)
}

/// Undo the coverage weighting of one output row: colour divided by
/// coverage; where no coverage reaches a pixel its colour is the plain
/// average (`plain`, when the picture has vacant pixels at all).
fn unweight_row(line: &mut [f32], plain: Option<&[f32]>, ch: usize, ai: usize, inv_full: f32) {
    for (x, px) in line.chunks_exact_mut(ch).enumerate() {
        let alpha = px[ai];
        let cover = alpha * inv_full;
        if cover > 1e-6 {
            let inv = 1.0 / cover;
            for v in px.iter_mut() {
                *v *= inv;
            }
        } else {
            match plain {
                Some(p) => px.copy_from_slice(&p[x * ch..x * ch + ch]),
                None => px.fill(0.0),
            }
        }
        px[ai] = alpha;
    }
}

/// The extents of the stages ahead of the kernel in a staged reduction.
struct Stages {
    /// The point-sampled view the box stage reads (`None`: the plane
    /// itself).
    picked: Option<(usize, usize)>,
    /// The extent the box stage averages to.
    boxed: (usize, usize),
}

/// One plane on its way through a row pipeline, from its storage to
/// the output's storage with no picture-sized intermediate:
/// linear-light decoding and coverage weighting on the way in, their
/// inverses and the rounding on the way out.
struct PlaneJob<'a> {
    plane: &'a VideoPlane,
    src_g: PlaneGeometry,
    kind: SampleKind,
    ch: usize,
    /// Full-scale code (1 for float).
    full: f32,
    /// Alpha among a packed pixel's samples.
    alpha_index: Option<usize>,
    /// Alpha's position when the plane has any pixel that is not
    /// opaque: the colour is then weighted by coverage. An opaque
    /// picture is left on the plain path, bit for bit.
    covered: Option<usize>,
    /// Some pixel has no coverage at all: only then can an output pixel
    /// be reached by none, and need the plain average for its colour.
    vacant: bool,
    linear: bool,
    to_linear: Option<Transfer>,
}

impl<'a> PlaneJob<'a> {
    fn new(
        plane: &'a VideoPlane,
        src_g: PlaneGeometry,
        kind: SampleKind,
        alpha_index: Option<usize>,
        linear: bool,
    ) -> Self {
        let ch = (src_g.position_bytes / kind.bytes()).max(1);
        let full = kind.max_code().map(|m| m as f32).unwrap_or(1.0);
        let alpha_index = alpha_index.filter(|_| ch > 1);
        let (translucent, vacant) = match alpha_index {
            Some(ai) => alpha_scan(plane, src_g, kind, ai, ch),
            None => (false, false),
        };
        Self {
            plane,
            src_g,
            kind,
            ch,
            full,
            alpha_index,
            covered: alpha_index.filter(|_| translucent),
            vacant,
            linear,
            to_linear: linear.then(|| Transfer::new(to_linear_light, kind.max_code(), full)),
        }
    }

    /// The plane's rows in its storage.
    fn source(&self) -> RowSource<'a> {
        RowSource::Plane {
            plane: self.plane,
            row_bytes: self.src_g.row_bytes,
            kind: self.kind,
        }
    }

    /// What is done to a source row before the filter.
    fn prep(&self, premultiply: bool) -> Prep {
        Prep {
            ch: self.ch,
            alpha: self.alpha_index,
            full: self.full,
            linear: self.to_linear.clone(),
            premultiply,
        }
    }

    /// `true` when the unweighted result is needed beside the weighted
    /// one.
    fn needs_plain(&self) -> bool {
        self.covered.is_some() && self.vacant
    }

    /// Run `pipeline(source, prep)` over the plane's own rows.
    fn stream<R: Rows>(
        &self,
        extent: (usize, usize),
        pipeline: impl Fn(RowSource<'a>, Prep) -> R,
    ) -> VideoPlane {
        let main = pipeline(self.source(), self.prep(self.covered.is_some()));
        let plain = self
            .needs_plain()
            .then(|| pipeline(self.source(), self.prep(false)));
        self.finish(&main, plain.as_ref(), extent)
    }

    /// Take the rows of `main` (coverage-weighted when the plane is
    /// translucent; `plain` then supplies the colour of pixels no
    /// coverage reaches) back to the plane's storage.
    fn finish<R: Rows>(&self, main: &R, plain: Option<&R>, (dw, dh): (usize, usize)) -> VideoPlane {
        let (ch, kind, full) = (self.ch, self.kind, self.full);
        let stride = dw * ch * kind.bytes();
        let mut out = vec![0u8; stride * dh];
        if stride == 0 {
            return VideoPlane { stride, data: out };
        }
        let inv_full = 1.0 / full;
        crate::exec::par_bands(&mut out, stride, |y0, rows| {
            let mut band = main.band();
            let mut plain_band = plain.map(|p| p.band());
            for (i, bytes) in rows.chunks_exact_mut(stride).enumerate() {
                let y = y0 + i;
                let line = main.row(&mut band, y);
                if let Some(ai) = self.covered {
                    let plain_row = match (plain, &mut plain_band) {
                        (Some(p), Some(b)) => Some(&*p.row(b, y)),
                        _ => None,
                    };
                    unweight_row(line, plain_row, ch, ai, inv_full);
                }
                if self.linear {
                    for px in line.chunks_exact_mut(ch) {
                        for (c, v) in px.iter_mut().enumerate() {
                            if Some(c) != self.alpha_index {
                                *v = from_linear_light(*v * inv_full) * full;
                            }
                        }
                    }
                }
                pack_row(line, kind, bytes);
            }
        });
        VideoPlane { stride, data: out }
    }
}

/// The exact box-average taps of one axis: output index `k` covers the
/// source interval `[k·S/D, (k + 1)·S/D)` and weights every pixel by
/// the share of the interval it fills, in both directions of scale (an
/// enlargement repeats pixels and blends only across their boundaries).
fn exact_box_table(dst_len: usize, src_len: usize) -> Contribs {
    let scale = src_len as f64 / dst_len as f64;
    let mut table = Contribs {
        taps: Vec::with_capacity(dst_len * (scale.ceil() as usize + 1).min(src_len.max(1))),
        ends: Vec::with_capacity(dst_len),
    };
    for k in 0..dst_len {
        let (a, b) = (k as f64 * scale, (k + 1) as f64 * scale);
        let first = (a.floor() as usize).min(src_len - 1);
        let end = (b.ceil() as usize).max(first + 1).min(src_len);
        let start = table.taps.len();
        let mut sum = 0.0f64;
        for i in first..end {
            let share = (b.min(i as f64 + 1.0) - a.max(i as f64)).max(0.0);
            if share > 0.0 {
                table.taps.push((i as u32, share as f32));
                sum += share;
            }
        }
        if table.taps.len() == start {
            table.taps.push((first as u32, 1.0));
        } else {
            for t in &mut table.taps[start..] {
                t.1 = (t.1 as f64 / sum) as f32;
            }
        }
        table.ends.push(table.taps.len());
    }
    table
}

/// Mesh interpolation of a packed grey / grey + alpha / RGB / RGBA
/// plane to `new_w × new_h`, in the plane's own storage.
pub(crate) fn mesh_interpolate(
    input: &VideoFrame,
    params: VideoStreamParams,
    new_w: u32,
    new_h: u32,
) -> Result<VideoFrame, Error> {
    let fmt = params.format;
    let (Some(kind), Some(src_g)) = (
        layout::sample_kind(fmt),
        layout::plane_geometry(fmt, 0, params.width, params.height),
    ) else {
        return Err(Error::unsupported(format!(
            "oxideav-image-filter: AdaptiveResize does not take {fmt:?}"
        )));
    };
    let plane = &input.planes[0];
    let (dw, dh) = (new_w as usize, new_h as usize);
    // The mesh weights colour by coverage itself (the diagonal is
    // chosen on the unweighted colour), so the job carries no alpha.
    let job = PlaneJob::new(plane, src_g, kind, None, false);
    let mesh = Mesh::new(
        job.source(),
        (src_g.width as usize, src_g.height as usize),
        (dw, dh),
        job.ch,
        job.full,
    );
    Ok(VideoFrame {
        pts: input.pts,
        planes: vec![job.finish(&mesh, None, (dw, dh))],
    })
}

/// The exact box average of every plane to `new_w × new_h` (planes of a
/// subsampled layout on their own grids), colour weighted by coverage
/// on the packed layouts with alpha.
pub(crate) fn box_average(
    input: &VideoFrame,
    params: VideoStreamParams,
    new_w: u32,
    new_h: u32,
) -> Result<VideoFrame, Error> {
    let fmt = params.format;
    let kind = layout::sample_kind(fmt).ok_or_else(|| {
        Error::unsupported(format!("oxideav-image-filter: Scale does not take {fmt:?}"))
    })?;
    let mut planes = Vec::with_capacity(input.planes.len());
    for (idx, plane) in input.planes.iter().enumerate() {
        let (Some(src_g), Some(dst_g)) = (
            layout::plane_geometry(fmt, idx, params.width, params.height),
            layout::plane_geometry(fmt, idx, new_w, new_h),
        ) else {
            return Err(Error::invalid(format!(
                "oxideav-image-filter: Scale: {fmt:?} has no plane {idx}"
            )));
        };
        let (sw, sh) = (src_g.width as usize, src_g.height as usize);
        let (dw, dh) = (dst_g.width as usize, dst_g.height as usize);
        let tables = AxisTables {
            cx: exact_box_table(dw, sw),
            cy: exact_box_table(dh, sh),
            div_x: None,
            div_y: None,
        };
        let job = PlaneJob::new(plane, src_g, kind, packed_alpha_index(fmt), false);
        let ch = job.ch;
        planes.push(job.stream((dw, dh), |source, prep| {
            tables.separable(source, prep, (sw, sh), dw, ch)
        }));
    }
    Ok(VideoFrame {
        pts: input.pts,
        planes,
    })
}

/// Copy the nearest source position of every output position: the
/// position under the output centre, `round((k + ½)·S/D − ½)`. Whole
/// positions are copied in their storage.
fn nearest_plane(plane: &VideoPlane, src_g: PlaneGeometry, (dw, dh): (usize, usize)) -> VideoPlane {
    let (sw, sh, bpp) = (
        src_g.width as usize,
        src_g.height as usize,
        src_g.position_bytes,
    );
    let scale_x = sw as f32 / dw as f32;
    let scale_y = sh as f32 / dh as f32;
    let cols: Vec<usize> = (0..dw)
        .map(|x| {
            let sx = (x as f32 + 0.5) * scale_x - 0.5;
            sx.round().clamp(0.0, (sw - 1) as f32) as usize * bpp
        })
        .collect();
    let stride = dw * bpp;
    let mut out = vec![0u8; stride * dh];
    if stride == 0 {
        return VideoPlane { stride, data: out };
    }
    crate::exec::par_rows(&mut out, stride, |y, line| {
        let sy = (y as f32 + 0.5) * scale_y - 0.5;
        let ny = sy.round().clamp(0.0, (sh - 1) as f32) as usize;
        let row = &plane.data[ny * plane.stride..ny * plane.stride + src_g.row_bytes];
        for (px, &c) in line.chunks_exact_mut(bpp).zip(&cols) {
            px.copy_from_slice(&row[c..c + bpp]);
        }
    });
    VideoPlane { stride, data: out }
}

/// The four Catmull-Rom taps of every output index of one axis: source
/// indices `floor(c) − 1 … floor(c) + 2` around the continuous position
/// `c = (k + ½)·scale − ½`, clamped into the picture.
fn catmull_rom_table(dst_len: usize, src_len: usize, scale: f32) -> Contribs {
    let mut table = Contribs {
        taps: Vec::with_capacity(dst_len * 4),
        ends: Vec::with_capacity(dst_len),
    };
    for k in 0..dst_len {
        let c = (k as f32 + 0.5) * scale - 0.5;
        let base = c.floor();
        let weights = catmull_rom_weights(c - base);
        for (i, &w) in weights.iter().enumerate() {
            let index = clamp_coord(base as isize - 1 + i as isize, src_len);
            table.taps.push((index as u32, w));
        }
        table.ends.push(table.taps.len());
    }
    table
}

/// Clamp an integer source coordinate into `[0, extent − 1]` (replicate
/// the border sample for out-of-bounds taps).
#[inline]
fn clamp_coord(c: isize, extent: usize) -> usize {
    c.clamp(0, extent as isize - 1) as usize
}
/// The four uniform Catmull-Rom cubic weights for a fractional offset
/// `t ∈ [0, 1)` between the second and third of four equally-spaced
/// taps `p_{-1}, p_0, p_1, p_2`.
///
/// Derived directly from the §3.1 segment matrix of
/// `docs/image/filter/curve-interpolation.md`: `P(t) = 0.5 · [1 t t² t³] ·
/// M · [p_{-1} p_0 p_1 p_2]ᵀ` with
///
/// ```text
///       |  0   2   0   0 |
///   M = | -1   0   1   0 |
///       |  2  -5   4  -1 |
///       | -1   3  -3   1 |
/// ```
///
/// Collapsing the row vector against each column gives the per-tap
/// weights below; they sum to 1 for every `t` (partition of unity), so a
/// flat input reproduces exactly.
#[inline]
fn catmull_rom_weights(t: f32) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        0.5 * (-t3 + 2.0 * t2 - t),
        0.5 * (3.0 * t3 - 5.0 * t2 + 2.0),
        0.5 * (-3.0 * t3 + 4.0 * t2 + t),
        0.5 * (t3 - t2),
    ]
}

/// The area-average taps of one axis: for every output index the source
/// pixels its footprint overlaps, each weighted by the length of the
/// overlap, and the footprint's length (the divisor).
fn area_table(dst_len: usize, src_len: usize, scale: f32) -> (Contribs, Vec<f32>) {
    let mut table = Contribs {
        taps: Vec::with_capacity(dst_len * (scale.ceil() as usize + 2).min(src_len.max(1))),
        ends: Vec::with_capacity(dst_len),
    };
    let mut lengths = Vec::with_capacity(dst_len);
    for k in 0..dst_len {
        let (lo, hi) = footprint(k, scale, src_len);
        let total = hi - lo;
        if total <= 0.0 {
            table.taps.push((lo.floor() as u32, 1.0));
            lengths.push(1.0);
        } else {
            let first = lo.floor() as usize;
            // The last source pixel with non-zero overlap is the one
            // whose left edge is strictly below `hi`: pixel `i` covers
            // `[i, i + 1)`, so it overlaps `[lo, hi)` iff `i < hi`.
            // `ceil(hi) − 1` is that index for both integer and
            // fractional `hi`, and it stays in bounds because
            // `footprint` clamps `hi ≤ extent`.
            let last = (hi.ceil() as usize).saturating_sub(1).max(first);
            for i in first..=last {
                let pl = (i as f32).max(lo);
                let pr = ((i + 1) as f32).min(hi);
                table.taps.push((i as u32, (pr - pl).max(0.0)));
            }
            lengths.push(total);
        }
        table.ends.push(table.taps.len());
    }
    (table, lengths)
}

/// The named resize filter set. Each
/// one is a weighting function (a box, a cubic, a Gaussian, a sinc, a
/// jinc) with a support radius, optionally multiplied by a window
/// function over that support. The shapes below were fixed against a
/// black-box resizer: a one-pixel impulse enlarged eight times gives
/// the kernel sampled every eighth of a pixel, and every filter here
/// matches that sample set to within `2e-5` (see
/// `tests/magick_resize.rs`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResampleFilter {
    /// Nearest source pixel to the output centre — point sampling, no
    /// widening on shrink (`-sample` semantics).
    Point,
    /// Box, support `0.5`: on shrink the taps inside the widened box
    /// are averaged with equal weight.
    Box,
    /// Tent `1 − |x|`, support 1.
    Triangle,
    /// Cubic Hermite `BC(0, 0)`, support 1.
    Hermite,
    /// Quadratic B-spline, support 1.5.
    Quadratic,
    /// Cubic B-spline `BC(1, 0)`, support 2.
    Cubic,
    /// Catmull–Rom `BC(0, 1/2)`, support 2.
    Catrom,
    /// Mitchell–Netravali `BC(1/3, 1/3)`, support 2.
    Mitchell,
    /// Alias of [`Self::Cubic`] (the cubic B-spline).
    Spline,
    /// The interpolating piecewise cubic `1 − x/5 − 9x²/5 + x³` on
    /// `[0, 1)` and `(−5x³ + 27x² − 46x + 24) / 15` on `[1, 2)`,
    /// support 2 (fixed from the measured impulse response).
    CubicSpline,
    /// Four-point Lagrange interpolation, support 2.
    Lagrange,
    /// Sinc windowed by `0.5 + 0.5 cos(πt)`, support 4.
    Hann,
    /// Sinc windowed by `0.54 + 0.46 cos(πt)`, support 4.
    Hamming,
    /// Sinc windowed by `0.42 + 0.5 cos(πt) + 0.08 cos(2πt)`, support 4.
    Blackman,
    /// `exp(−x² / 2σ²)` with `σ = 0.5`, support `4σ`.
    Gaussian,
    /// Sinc windowed by `1 − t²`, support 3.
    Welch,
    /// Sinc windowed by the Parzen (de la Vallée Poussin) window, support 4.
    Parzen,
    /// Sinc windowed by `(1 − t) cos(πt) + sin(πt) / π`, support 4.
    Bohman,
    /// Sinc windowed by the triangle `1 − |t|`, support 4.
    Bartlett,
    /// Sinc windowed by `I₀(β √(1 − t²)) / I₀(β)`, `β = 6.5`, support 4.
    Kaiser,
    /// Sinc windowed by `cos(πt / 2)`, support 3.
    Cosine,
    /// Plain sinc truncated at support 4.
    Sinc,
    /// Alias of [`Self::Sinc`].
    SincFast,
    /// Sinc windowed by `sinc(x / 3)`, support 3.
    Lanczos,
    /// [`Self::Lanczos`] with blur `0.9812505644269356`.
    LanczosSharp,
    /// Sinc windowed by `sinc(x / 2)`, support 2.
    Lanczos2,
    /// [`Self::Lanczos2`] with blur `0.9549963639785485`.
    Lanczos2Sharp,
    /// [`Self::Lanczos`] on the orthogonal (separable) resampler.
    LanczosRadius,
    /// `BC(12 / (19 + 9√2), 113 / (58 + 216√2))`, support 2.
    Robidoux,
    /// `BC(6 / (13 + 7√2), 7 / (2 + 12√2))`, support 2.
    RobidouxSharp,
    /// Plain jinc `2 J₁(πx) / (πx)` truncated at its third zero
    /// (support `3.2383154841662362`).
    Jinc,
}

impl ResampleFilter {
    /// Every filter, in the customary listing order.
    pub const ALL: &'static [ResampleFilter] = &[
        Self::Point,
        Self::Box,
        Self::Triangle,
        Self::Hermite,
        Self::Quadratic,
        Self::Cubic,
        Self::Catrom,
        Self::Mitchell,
        Self::Spline,
        Self::CubicSpline,
        Self::Lagrange,
        Self::Hann,
        Self::Hamming,
        Self::Blackman,
        Self::Gaussian,
        Self::Welch,
        Self::Parzen,
        Self::Bohman,
        Self::Bartlett,
        Self::Kaiser,
        Self::Cosine,
        Self::Sinc,
        Self::SincFast,
        Self::Lanczos,
        Self::LanczosSharp,
        Self::Lanczos2,
        Self::Lanczos2Sharp,
        Self::LanczosRadius,
        Self::Robidoux,
        Self::RobidouxSharp,
        Self::Jinc,
    ];

    /// The filter's name as `-filter` spells it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Point => "Point",
            Self::Box => "Box",
            Self::Triangle => "Triangle",
            Self::Hermite => "Hermite",
            Self::Quadratic => "Quadratic",
            Self::Cubic => "Cubic",
            Self::Catrom => "Catrom",
            Self::Mitchell => "Mitchell",
            Self::Spline => "Spline",
            Self::CubicSpline => "CubicSpline",
            Self::Lagrange => "Lagrange",
            Self::Hann => "Hann",
            Self::Hamming => "Hamming",
            Self::Blackman => "Blackman",
            Self::Gaussian => "Gaussian",
            Self::Welch => "Welch",
            Self::Parzen => "Parzen",
            Self::Bohman => "Bohman",
            Self::Bartlett => "Bartlett",
            Self::Kaiser => "Kaiser",
            Self::Cosine => "Cosine",
            Self::Sinc => "Sinc",
            Self::SincFast => "SincFast",
            Self::Lanczos => "Lanczos",
            Self::LanczosSharp => "LanczosSharp",
            Self::Lanczos2 => "Lanczos2",
            Self::Lanczos2Sharp => "Lanczos2Sharp",
            Self::LanczosRadius => "LanczosRadius",
            Self::Robidoux => "Robidoux",
            Self::RobidouxSharp => "RobidouxSharp",
            Self::Jinc => "Jinc",
        }
    }

    /// Parse a filter name (case-insensitive; `-`, `_` and spaces are
    /// ignored, so `lanczos-sharp` and `LanczosSharp` both parse).
    pub fn from_name(name: &str) -> Option<Self> {
        let key: String = name
            .chars()
            .filter(|c| !matches!(c, '-' | '_' | ' '))
            .map(|c| c.to_ascii_lowercase())
            .collect();
        Self::ALL
            .iter()
            .copied()
            .find(|f| f.name().eq_ignore_ascii_case(&key))
            .or(match key.as_str() {
                "hanning" => Some(Self::Hann),
                "bspline" | "cubicbspline" => Some(Self::Cubic),
                "catmullrom" => Some(Self::Catrom),
                "lanczos3" => Some(Self::Lanczos),
                "lanczos3sharp" => Some(Self::LanczosSharp),
                "nearest" => Some(Self::Point),
                _ => None,
            })
    }

    /// The support radius the filter uses when nothing overrides it, in
    /// source pixels at unit scale.
    pub fn default_support(self) -> f32 {
        match self {
            Self::Point | Self::Box => 0.5,
            Self::Triangle | Self::Hermite => 1.0,
            Self::Quadratic => 1.5,
            Self::Cubic
            | Self::Catrom
            | Self::Mitchell
            | Self::Spline
            | Self::CubicSpline
            | Self::Lagrange
            | Self::Robidoux
            | Self::RobidouxSharp
            | Self::Lanczos2
            | Self::Lanczos2Sharp
            | Self::Gaussian => 2.0,
            Self::Welch
            | Self::Cosine
            | Self::Lanczos
            | Self::LanczosSharp
            | Self::LanczosRadius => 3.0,
            Self::Hann
            | Self::Hamming
            | Self::Blackman
            | Self::Parzen
            | Self::Bohman
            | Self::Bartlett
            | Self::Kaiser
            | Self::Sinc
            | Self::SincFast => 4.0,
            Self::Jinc => JINC_THIRD_ZERO,
        }
    }

    /// `true` for the windowed-sinc family (support and window can be
    /// overridden as lobes).
    pub fn is_windowed_sinc(self) -> bool {
        matches!(
            self,
            Self::Hann
                | Self::Hamming
                | Self::Blackman
                | Self::Welch
                | Self::Parzen
                | Self::Bohman
                | Self::Bartlett
                | Self::Kaiser
                | Self::Cosine
                | Self::Sinc
                | Self::SincFast
                | Self::Lanczos
                | Self::LanczosSharp
                | Self::Lanczos2
                | Self::Lanczos2Sharp
                | Self::LanczosRadius
        )
    }

    /// The window a windowed-sinc preset applies (`None`: plain sinc, or
    /// not a windowed sinc).
    fn window(self) -> Option<Window> {
        Some(match self {
            Self::Hann => Window::Hann,
            Self::Hamming => Window::Hamming,
            Self::Blackman => Window::Blackman,
            Self::Welch => Window::Welch,
            Self::Parzen => Window::Parzen,
            Self::Bohman => Window::Bohman,
            Self::Bartlett => Window::Bartlett,
            Self::Kaiser => Window::Kaiser { beta: 6.5 },
            Self::Cosine => Window::Cosine,
            Self::Lanczos
            | Self::LanczosSharp
            | Self::Lanczos2
            | Self::Lanczos2Sharp
            | Self::LanczosRadius => Window::Sinc,
            _ => return None,
        })
    }

    /// The preset's blur (the `*Sharp` variants narrow their kernel).
    fn default_blur(self) -> f32 {
        match self {
            Self::LanczosSharp => 0.981_250_6,
            Self::Lanczos2Sharp => 0.954_996_4,
            _ => 1.0,
        }
    }
}

/// Third zero of the jinc function, the support of [`ResampleFilter::Jinc`].
const JINC_THIRD_ZERO: f32 = 3.238_315_5;

/// Expert overrides of a [`ResampleFilter`]. Every field is optional; the defaults
/// reproduce the named filter exactly.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FilterOptions {
    /// Kernel width multiplier (`filter:blur`): the weighting function
    /// is evaluated at `x / blur` and the support grows by `blur`.
    /// `> 1` blurs, `< 1` sharpens (and aliases).
    pub blur: f32,
    /// Support radius override (`filter:support`), in source pixels at
    /// unit scale. A windowed sinc stretches its window to the new
    /// support; a polynomial kernel keeps its shape (its zeros stay).
    pub support: Option<f32>,
    /// Lobe count for the windowed-sinc family (`filter:lobes`) — the
    /// same as `support`.
    pub lobes: Option<u32>,
    /// Window override for the windowed-sinc family (`filter:window`):
    /// the window of this preset replaces the filter's own, over the
    /// generic windowed-sinc support of 4 unless `support` / `lobes`
    /// is set.
    pub window: Option<ResampleFilter>,
    /// Gaussian sigma (`filter:sigma`); the support follows as `4σ`.
    pub sigma: Option<f32>,
    /// `B` of the cubic `BC` family (`filter:b`); when `c` is not given,
    /// `C = (1 − B) / 2` (the Keys line).
    pub b: Option<f32>,
    /// `C` of the cubic `BC` family (`filter:c`); when `b` is not given,
    /// `B = 1 − 2C`.
    pub c: Option<f32>,
    /// Kaiser window `β` (default `6.5`).
    pub kaiser_beta: Option<f32>,
}

impl Default for FilterOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl FilterOptions {
    /// No overrides.
    pub fn new() -> Self {
        Self {
            blur: 1.0,
            support: None,
            lobes: None,
            window: None,
            sigma: None,
            b: None,
            c: None,
            kaiser_beta: None,
        }
    }

    /// Set the blur multiplier (non-positive or non-finite → `1.0`).
    pub fn with_blur(mut self, blur: f32) -> Self {
        self.blur = if blur.is_finite() && blur > 0.0 {
            blur
        } else {
            1.0
        };
        self
    }

    /// Override the support radius.
    pub fn with_support(mut self, support: f32) -> Self {
        self.support = (support.is_finite() && support > 0.0).then_some(support);
        self
    }

    /// Override the lobe count of a windowed sinc.
    pub fn with_lobes(mut self, lobes: u32) -> Self {
        self.lobes = (lobes > 0).then_some(lobes);
        self
    }

    /// Replace the window of a windowed sinc.
    pub fn with_window(mut self, window: ResampleFilter) -> Self {
        self.window = Some(window);
        self
    }

    /// Set the Gaussian sigma.
    pub fn with_sigma(mut self, sigma: f32) -> Self {
        self.sigma = (sigma.is_finite() && sigma > 0.0).then_some(sigma);
        self
    }

    /// Set `B` of the cubic `BC` family.
    pub fn with_b(mut self, b: f32) -> Self {
        self.b = b.is_finite().then_some(b);
        self
    }

    /// Set `C` of the cubic `BC` family.
    pub fn with_c(mut self, c: f32) -> Self {
        self.c = c.is_finite().then_some(c);
        self
    }

    /// Set the Kaiser window `β`.
    pub fn with_kaiser_beta(mut self, beta: f32) -> Self {
        self.kaiser_beta = (beta.is_finite() && beta > 0.0).then_some(beta);
        self
    }
}

/// A window function `w(t)` on `t ∈ [−1, 1]` (zero outside).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Window {
    Hann,
    Hamming,
    Blackman,
    Welch,
    Parzen,
    Bohman,
    Bartlett,
    Kaiser {
        beta: f32,
    },
    Cosine,
    /// The Lanczos window `sinc(t)`.
    Sinc,
    /// The jinc window `jinc(t)`.
    Jinc,
    /// The main lobe of the jinc, `jinc(t · z₁)` with `z₁` its first
    /// zero: the radial counterpart of the Lanczos window (it reaches
    /// zero exactly at the support).
    JincLobe,
}

impl Window {
    fn eval(self, t: f32) -> f32 {
        let a = t.abs();
        if a >= 1.0 {
            return 0.0;
        }
        let pi = std::f32::consts::PI;
        match self {
            Window::Hann => 0.5 + 0.5 * (pi * a).cos(),
            Window::Hamming => 0.54 + 0.46 * (pi * a).cos(),
            Window::Blackman => 0.42 + 0.5 * (pi * a).cos() + 0.08 * (2.0 * pi * a).cos(),
            Window::Welch => 1.0 - a * a,
            Window::Parzen => {
                if a <= 0.5 {
                    1.0 - 6.0 * a * a + 6.0 * a * a * a
                } else {
                    2.0 * (1.0 - a).powi(3)
                }
            }
            Window::Bohman => (1.0 - a) * (pi * a).cos() + (pi * a).sin() / pi,
            Window::Bartlett => 1.0 - a,
            Window::Kaiser { beta } => bessel_i0(beta * (1.0 - a * a).sqrt()) / bessel_i0(beta),
            Window::Cosine => (pi * a / 2.0).cos(),
            Window::Sinc => sinc(a),
            Window::Jinc => jinc(a),
            Window::JincLobe => jinc(a * jinc_zero(1) as f32),
        }
    }
}

/// The weighting function `φ(x)` of a kernel (before the window).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Shape {
    Box,
    Triangle,
    Bc { b: f32, c: f32 },
    Quadratic,
    CubicSpline,
    Lagrange,
    Gaussian { sigma: f32 },
    Sinc,
    Jinc,
}

impl Shape {
    fn eval(self, x: f32) -> f32 {
        let a = x.abs();
        match self {
            // Inclusive at the half-pixel edge: a 65 → 24 reduction puts
            // a source centre exactly on the widened box's upper edge,
            // where it counts (measured 1/3 weight over three taps).
            Shape::Box => {
                if a <= 0.5 + 1e-5 {
                    1.0
                } else {
                    0.0
                }
            }
            Shape::Triangle => (1.0 - a).max(0.0),
            Shape::Bc { b, c } => mitchell_netravali(x, b, c),
            Shape::Quadratic => {
                if a < 0.5 {
                    0.75 - a * a
                } else if a < 1.5 {
                    0.5 * (a - 1.5) * (a - 1.5)
                } else {
                    0.0
                }
            }
            Shape::CubicSpline => {
                if a < 1.0 {
                    1.0 - 0.2 * a - 1.8 * a * a + a * a * a
                } else if a < 2.0 {
                    (-5.0 * a * a * a + 27.0 * a * a - 46.0 * a + 24.0) / 15.0
                } else {
                    0.0
                }
            }
            Shape::Lagrange => {
                if a < 1.0 {
                    (1.0 - a) * (1.0 + a) * (2.0 - a) / 2.0
                } else if a < 2.0 {
                    -(a - 1.0) * (2.0 - a) * (3.0 - a) / 6.0
                } else {
                    0.0
                }
            }
            Shape::Gaussian { sigma } => (-a * a / (2.0 * sigma * sigma)).exp(),
            Shape::Sinc => sinc(a),
            Shape::Jinc => jinc(a),
        }
    }
}

/// A resolved separable kernel: `weight(x) = φ(x / blur) · w(x / (blur ·
/// support))` on `|x| < blur · support`, zero outside. `point_sample`
/// marks the Point filter, which never widens on shrink.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Kernel {
    shape: Shape,
    window: Option<Window>,
    /// Support radius in unit-scale source pixels (before blur).
    support: f32,
    blur: f32,
}

impl Kernel {
    /// The kernel for a public selector (`None` for the point-sampling
    /// and area paths, which have their own drivers).
    fn from_interpolation(interp: Interpolation, opts: &FilterOptions) -> Option<Self> {
        match interp {
            Interpolation::Lanczos { a } => {
                let a = a.clamp(1, 8) as f32;
                Some(Self {
                    shape: Shape::Sinc,
                    window: Some(Window::Sinc),
                    support: a,
                    blur: 1.0,
                })
            }
            Interpolation::Mitchell => Some(Self {
                shape: Shape::Bc {
                    b: 1.0 / 3.0,
                    c: 1.0 / 3.0,
                },
                window: None,
                support: 2.0,
                blur: 1.0,
            }),
            Interpolation::BSpline => Some(Self {
                shape: Shape::Bc { b: 1.0, c: 0.0 },
                window: None,
                support: 2.0,
                blur: 1.0,
            }),
            Interpolation::Filter(ResampleFilter::Point) => None,
            Interpolation::Filter(f) => Some(Self::build(f, opts)),
            _ => None,
        }
    }

    /// Resolve `filter` with `opts` applied.
    fn build(filter: ResampleFilter, opts: &FilterOptions) -> Self {
        use ResampleFilter as F;
        let bc = |b: f32, c: f32| match (opts.b, opts.c) {
            (Some(b), Some(c)) => Shape::Bc { b, c },
            (Some(b), None) => Shape::Bc {
                b,
                c: (1.0 - b) / 2.0,
            },
            (None, Some(c)) => Shape::Bc {
                b: 1.0 - 2.0 * c,
                c,
            },
            (None, None) => Shape::Bc { b, c },
        };
        let shape = match filter {
            F::Point | F::Box => Shape::Box,
            F::Triangle => Shape::Triangle,
            F::Hermite => bc(0.0, 0.0),
            F::Quadratic => Shape::Quadratic,
            F::Cubic | F::Spline => bc(1.0, 0.0),
            F::Catrom => bc(0.0, 0.5),
            F::Mitchell => bc(1.0 / 3.0, 1.0 / 3.0),
            F::CubicSpline => Shape::CubicSpline,
            F::Lagrange => Shape::Lagrange,
            F::Gaussian => Shape::Gaussian {
                sigma: opts.sigma.unwrap_or(0.5),
            },
            F::Robidoux => bc(
                12.0 / (19.0 + 9.0 * std::f32::consts::SQRT_2),
                113.0 / (58.0 + 216.0 * std::f32::consts::SQRT_2),
            ),
            F::RobidouxSharp => bc(
                6.0 / (13.0 + 7.0 * std::f32::consts::SQRT_2),
                7.0 / (2.0 + 12.0 * std::f32::consts::SQRT_2),
            ),
            F::Jinc => Shape::Jinc,
            _ => Shape::Sinc,
        };
        let mut window = filter.window();
        let mut support = match filter {
            F::Gaussian => 4.0 * opts.sigma.unwrap_or(0.5),
            _ => filter.default_support(),
        };
        if filter.is_windowed_sinc()
            && let Some(w) = opts.window
        {
            window = match w {
                F::Jinc => Some(Window::Jinc),
                F::Box | F::Point | F::Sinc | F::SincFast => None,
                other => other.window(),
            };
            support = 4.0;
        }
        if let Some(w) = window
            && let Window::Kaiser { .. } = w
            && let Some(beta) = opts.kaiser_beta
        {
            window = Some(Window::Kaiser { beta });
        }
        if let Some(l) = opts.lobes
            && filter.is_windowed_sinc()
        {
            support = l as f32;
        }
        if let Some(s) = opts.support {
            support = s;
        }
        Self {
            shape,
            window,
            support,
            blur: filter.default_blur() * opts.blur,
        }
    }

    /// The support radius in source pixels at unit scale, blur applied.
    fn radius(&self) -> f32 {
        self.support * self.blur
    }

    /// The weight at signed distance `x` (unit-scale source pixels).
    fn weight(&self, x: f32) -> f32 {
        let xs = x / self.blur;
        // A tap the range rule put exactly on the support edge must not
        // fall off it by a binary32 rounding of its distance.
        if xs.abs() > self.support * 1.000_01 {
            return 0.0;
        }
        let w = match self.window {
            Some(win) => win.eval(xs / self.support),
            None => 1.0,
        };
        self.shape.eval(xs) * w
    }
}

/// A resolved [`ResampleFilter`] as a radial weighting function, for the
/// cylindrical (EWA) resampler of [`crate::distort`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct RadialKernel(Kernel);

impl RadialKernel {
    /// The filter's radial (cylindrical) form. A polynomial, Gaussian or
    /// jinc kernel is used as a function of the radius as it stands. A
    /// windowed sinc becomes its two-dimensional counterpart: the
    /// band-limiting kernel of a disc-shaped pass band is the jinc, so
    /// the sinc is replaced by `jinc(r)`, the support of `n` lobes by the
    /// jinc's `n`-th zero, and the Lanczos window by the jinc's main lobe
    /// stretched over that support. [`ResampleFilter::LanczosRadius`]
    /// instead keeps the whole-pixel radius `n` and compresses the
    /// kernel so its `n`-th zero lands there. An explicit
    /// [`FilterOptions::support`] is kept as given.
    pub(crate) fn cylindrical(filter: ResampleFilter, opts: &FilterOptions) -> Self {
        let mut k = Kernel::build(filter, opts);
        if k.shape == Shape::Sinc {
            k.shape = Shape::Jinc;
            if k.window == Some(Window::Sinc) {
                k.window = Some(Window::JincLobe);
            }
            if opts.support.is_none() {
                let lobes = (k.support.round() as u32).clamp(1, 16);
                let zero = jinc_zero(lobes) as f32;
                if filter == ResampleFilter::LanczosRadius {
                    k.blur *= lobes as f32 / zero;
                }
                k.support = zero;
            }
        }
        Self(k)
    }

    /// Support radius in source pixels (blur applied).
    pub(crate) fn radius(&self) -> f32 {
        self.0.radius()
    }

    /// Weight at distance `r`.
    pub(crate) fn weight(&self, r: f32) -> f32 {
        self.0.weight(r)
    }
}

/// Normalised cardinal sine `sinc(x) = sin(πx)/(πx)`, with the removable
/// singularity `sinc(0) = 1` filled analytically.
#[inline]
fn sinc(x: f32) -> f32 {
    if x.abs() < 1e-8 {
        1.0
    } else {
        let px = std::f32::consts::PI * x;
        px.sin() / px
    }
}

/// `jinc(x) = 2 J₁(πx) / (πx)` (`jinc(0) = 1`), the cylindrical
/// counterpart of the sinc.
#[inline]
fn jinc(x: f32) -> f32 {
    if x.abs() < 1e-8 {
        1.0
    } else {
        let px = std::f32::consts::PI * x;
        2.0 * bessel_j1(px) / px
    }
}

/// The `n`-th positive zero of `jinc(x) = 2 J₁(πx) / (πx)` (`n ≥ 1`),
/// by bisection: the zeros interlace as `n + ¼ − ε`, one in each
/// `[n, n + ½]`.
fn jinc_zero(n: u32) -> f64 {
    let f = |x: f64| bessel_j1_f64(std::f64::consts::PI * x);
    let (mut lo, mut hi) = (n as f64, n as f64 + 0.5);
    let sign_lo = f(lo) > 0.0;
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if (f(mid) > 0.0) == sign_lo {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Bessel `J₁(x)` by its power series (converges for every finite `x`;
/// the kernel only asks for `|x| ≤ π · support`).
fn bessel_j1(x: f32) -> f32 {
    bessel_j1_f64(x as f64) as f32
}

fn bessel_j1_f64(x: f64) -> f64 {
    let mut sum = 0.0f64;
    let mut term = x / 2.0;
    let mut k = 0u32;
    while k < 200 {
        sum += term;
        k += 1;
        term *= -(x * x / 4.0) / (k as f64 * (k + 1) as f64);
        if term.abs() < 1e-18 {
            break;
        }
    }
    sum
}

/// Modified Bessel `I₀(x)` by its power series.
fn bessel_i0(x: f32) -> f32 {
    let x = x as f64;
    let mut sum = 1.0f64;
    let mut term = 1.0f64;
    let mut k = 0u32;
    while k < 200 {
        k += 1;
        term *= (x / (2.0 * k as f64)).powi(2);
        sum += term;
        if term < 1e-18 * sum {
            break;
        }
    }
    sum as f32
}

/// Lanczos windowed sinc with `a` lobes: `L(x) = sinc(x)·sinc(x/a)` on
/// `|x| < a`, zero outside. `L(0) = 1`, `L(k) = 0` at non-zero integers.
#[cfg(test)]
#[inline]
fn lanczos(x: f32, a: f32) -> f32 {
    if x.abs() >= a {
        0.0
    } else {
        sinc(x) * sinc(x / a)
    }
}

/// The two-parameter Mitchell–Netravali cubic `BC(B, C)` (support `[−2, 2]`).
///
/// Derived from the piecewise cubic that is `C¹` at `|x| = 1` and `|x| = 2`
/// and reproduces constants (partition of unity):
///
/// ```text
///   6·k(x) = (12−9B−6C)|x|³ + (−18+12B+6C)|x|²          + (6−2B)      , |x|<1
///          = (−B−6C)|x|³    + (6B+30C)|x|²  + (−12B−48C)|x| + (8B+24C) , 1≤|x|<2
///          = 0                                                        , |x|≥2
/// ```
///
/// `BC(0, 1/2)` is uniform Catmull–Rom, `BC(1/3, 1/3)` the balanced
/// Mitchell kernel, `BC(1, 0)` the everywhere-non-negative cubic B-spline.
#[inline]
fn mitchell_netravali(x: f32, b: f32, c: f32) -> f32 {
    let ax = x.abs();
    let ax2 = ax * ax;
    let ax3 = ax2 * ax;
    let v = if ax < 1.0 {
        (12.0 - 9.0 * b - 6.0 * c) * ax3 + (-18.0 + 12.0 * b + 6.0 * c) * ax2 + (6.0 - 2.0 * b)
    } else if ax < 2.0 {
        (-b - 6.0 * c) * ax3
            + (6.0 * b + 30.0 * c) * ax2
            + (-12.0 * b - 48.0 * c) * ax
            + (8.0 * b + 24.0 * c)
    } else {
        0.0
    };
    v / 6.0
}

/// The taps of one axis for a separable kernel.
///
/// In continuous source coordinates (pixel `i` covers `[i, i + 1)`, its
/// centre at `i + ½`) output index `k` is centred on `b = (k + ½) ·
/// S / D`. On reduction the kernel is stretched by the reduction
/// factor `f = max(S / D, 1)` — `weight ∝ φ((i + ½ − b) / f)` over a
/// radius of `r·f` source pixels — so the reconstruction filter's
/// cutoff drops to the output Nyquist and the pass low-passes the input
/// before decimating; on enlargement it keeps its native width.
///
/// The taps are the pixels `⌊b − r·f + ½⌋ ≤ i < ⌊b + r·f + ½⌋` inside
/// the picture: a pixel centre exactly on the kernel's upper edge is
/// in, one exactly on its lower edge is out, so a box of an exact
/// `n + ½` pixels (a 3 : 2 reduction) splits the source into disjoint
/// runs instead of counting the shared pixel twice. Taps outside the
/// picture are dropped and the rest renormalised to sum to 1, so a
/// flat field always reproduces. Positions are computed in binary64
/// (`b` as `(k + ½) / (D / S)`), the weights in binary32. The range
/// and edge rules reproduce a black-box resizer tap for tap (28 extent
/// pairs with centres on kernel edges, and impulse responses at the
/// picture edge).
fn axis_contributions(dst_len: usize, src_len: usize, k: &Kernel) -> Contribs {
    let factor = dst_len as f64 / src_len as f64;
    // Filter scale: widen on shrink, native on enlarge.
    let filt = (src_len as f64 / dst_len as f64).max(1.0);
    let radius = k.radius() as f64 * filt;
    let mut table = Contribs {
        taps: Vec::with_capacity(dst_len * ((2.0 * radius).ceil() as usize + 1).min(src_len)),
        ends: Vec::with_capacity(dst_len),
    };
    for out in 0..dst_len {
        let bisect = (out as f64 + 0.5) / factor;
        let lo = (bisect - radius + 0.5).max(0.0).floor() as usize;
        let hi = ((bisect + radius + 0.5).floor().max(0.0) as usize).min(src_len);
        let first = table.taps.len();
        let mut wsum = 0.0f32;
        for i in lo..hi {
            let w = k.weight(((i as f64 + 0.5 - bisect) / filt) as f32);
            if w != 0.0 {
                table.taps.push((i as u32, w));
                wsum += w;
            }
        }
        if table.taps.len() == first || wsum.abs() < 1e-12 {
            // Degenerate (no tap inside the support, or the weights cancel):
            // sample the nearest source pixel with unit weight.
            let si = (bisect.floor().max(0.0) as usize).min(src_len - 1) as u32;
            table.taps.truncate(first);
            table.taps.push((si, 1.0));
        } else {
            let inv = 1.0 / wsum;
            for t in &mut table.taps[first..] {
                t.1 *= inv;
            }
        }
        table.ends.push(table.taps.len());
    }
    table
}

/// The continuous source footprint `[lo, hi)` of output index `k` at the
/// given scale, clamped into `[0, extent]`. On upscale the footprint can
/// be narrower than one pixel; we widen it to a minimum of one source
/// pixel so the integral always has support (nearest-neighbour limit).
#[inline]
fn footprint(k: usize, scale: f32, extent: usize) -> (f32, f32) {
    let mut lo = k as f32 * scale;
    let mut hi = (k as f32 + 1.0) * scale;
    if hi - lo < 1.0 {
        // Upscale: centre a unit-wide window on the footprint midpoint.
        let centre = 0.5 * (lo + hi);
        lo = centre - 0.5;
        hi = centre + 0.5;
    }
    let ext = extent as f32;
    (lo.clamp(0.0, ext), hi.clamp(0.0, ext))
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::ImageFilter;
    use oxideav_core::PixelFormat;

    fn gray(w: u32, h: u32, pattern: impl Fn(u32, u32) -> u8) -> VideoFrame {
        let mut data = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                data.push(pattern(x, y));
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

    #[test]
    fn upscale_nearest_duplicates() {
        let input = gray(2, 2, |x, y| (y * 2 + x + 1) as u8 * 50); // 50, 100, 150, 200
        let out = Resize::new(4, 4)
            .with_interpolation(Interpolation::Nearest)
            .apply(
                &input,
                VideoStreamParams {
                    format: PixelFormat::Gray8,
                    width: 2,
                    height: 2,
                },
            )
            .unwrap();
        // Every 2×2 block should carry one source value.
        let v_tl = out.planes[0].data[0];
        let v_tr = out.planes[0].data[3];
        let v_bl = out.planes[0].data[4 * 3];
        let v_br = out.planes[0].data[4 * 3 + 3];
        assert!([50u8, 100, 150, 200].contains(&v_tl));
        assert!([50u8, 100, 150, 200].contains(&v_tr));
        assert!([50u8, 100, 150, 200].contains(&v_bl));
        assert!([50u8, 100, 150, 200].contains(&v_br));
    }

    #[test]
    fn downscale_bilinear_averages() {
        // 4×4 flat at 100 → 2×2 must also be flat at 100.
        let input = gray(4, 4, |_, _| 100);
        let out = Resize::new(2, 2)
            .apply(
                &input,
                VideoStreamParams {
                    format: PixelFormat::Gray8,
                    width: 4,
                    height: 4,
                },
            )
            .unwrap();
        for b in &out.planes[0].data {
            assert_eq!(*b, 100);
        }
    }

    #[test]
    fn yuv420_resize_preserves_plane_layout() {
        let _w = 16u32;
        let _h = 16u32;
        let y: Vec<u8> = (0..16 * 16).map(|i| (i % 256) as u8).collect();
        let u = vec![77u8; 8 * 8];
        let v = vec![128u8; 8 * 8];
        let input = VideoFrame {
            pts: None,
            planes: vec![
                VideoPlane {
                    stride: 16,
                    data: y,
                },
                VideoPlane { stride: 8, data: u },
                VideoPlane { stride: 8, data: v },
            ],
        };
        let out = Resize::new(8, 8)
            .apply(
                &input,
                VideoStreamParams {
                    format: PixelFormat::Yuv420P,
                    width: 16,
                    height: 16,
                },
            )
            .unwrap();
        assert_eq!(out.planes.len(), 3);
        // Y plane is 8×8 after resize, stride tight at 8.
        assert_eq!(out.planes[0].stride, 8);
        assert_eq!(out.planes[0].data.len(), 8 * 8);
        // Chroma planes are 4×4 after 4:2:0 subsampling of 8×8.
        assert_eq!(out.planes[1].stride, 4);
        assert_eq!(out.planes[1].data.len(), 4 * 4);
        assert_eq!(out.planes[2].data.len(), 4 * 4);
        // Flat chroma stays flat.
        for b in &out.planes[1].data {
            assert_eq!(*b, 77);
        }
        for b in &out.planes[2].data {
            assert_eq!(*b, 128);
        }
    }

    #[test]
    fn catmull_rom_weights_partition_of_unity() {
        // The four Catmull-Rom taps must sum to 1 for every fraction, and
        // at t = 0 the centre tap (p_0) must carry the whole weight (the
        // interpolating-spline property: it passes exactly through knots).
        for n in 0..=10 {
            let t = n as f32 / 10.0;
            let w = catmull_rom_weights(t);
            let sum: f32 = w.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "sum {sum} at t={t}");
        }
        let w0 = catmull_rom_weights(0.0);
        assert!((w0[0]).abs() < 1e-6);
        assert!((w0[1] - 1.0).abs() < 1e-6);
        assert!((w0[2]).abs() < 1e-6);
        assert!((w0[3]).abs() < 1e-6);
    }

    #[test]
    fn bicubic_flat_input_is_flat() {
        // A constant field must reproduce exactly under bicubic (partition
        // of unity + border clamp guarantee no overshoot on flat data).
        let input = gray(8, 8, |_, _| 137);
        let out = Resize::new(13, 5)
            .with_interpolation(Interpolation::Bicubic)
            .apply(
                &input,
                VideoStreamParams {
                    format: PixelFormat::Gray8,
                    width: 8,
                    height: 8,
                },
            )
            .unwrap();
        for b in &out.planes[0].data {
            assert_eq!(*b, 137);
        }
    }

    #[test]
    fn bicubic_linear_ramp_stays_monotone() {
        // A horizontal ramp upscaled 2× must remain monotone non-decreasing
        // along each row — the cubic reconstructs the underlying line
        // without inverting it.
        let input = gray(4, 1, |x, _| (x * 60) as u8); // 0,60,120,180
        let out = Resize::new(8, 1)
            .with_interpolation(Interpolation::Bicubic)
            .apply(
                &input,
                VideoStreamParams {
                    format: PixelFormat::Gray8,
                    width: 4,
                    height: 1,
                },
            )
            .unwrap();
        let row = &out.planes[0].data;
        for w in row.windows(2) {
            assert!(w[1] >= w[0], "non-monotone bicubic ramp: {row:?}");
        }
    }

    #[test]
    fn area_downscale_2x_is_block_mean() {
        // 4×4 with a known 2×2-block pattern → 2×2 area downscale must be
        // the exact mean of each 2×2 source block.
        // Blocks: TL=10, TR=20, BL=30, BR=40 (each filling a 2×2 quadrant).
        let input = gray(4, 4, |x, y| {
            let q = (y / 2) * 2 + (x / 2);
            ((q + 1) * 10) as u8
        });
        let out = Resize::new(2, 2)
            .with_interpolation(Interpolation::Area)
            .apply(
                &input,
                VideoStreamParams {
                    format: PixelFormat::Gray8,
                    width: 4,
                    height: 4,
                },
            )
            .unwrap();
        assert_eq!(out.planes[0].data, vec![10, 20, 30, 40]);
    }

    #[test]
    fn area_non_integer_ratio_weights_fractional_coverage() {
        // 3 → 2 downscale: each output pixel spans 1.5 source pixels.
        // Output[0] footprint = [0, 1.5): pixel0 weight 1.0, pixel1 weight
        // 0.5 → (1.0·0 + 0.5·100)/1.5 = 33.33 → 33.
        // Output[1] footprint = [1.5, 3): pixel1 weight 0.5, pixel2 weight
        // 1.0 → (0.5·100 + 1.0·200)/1.5 = 166.67 → 167.
        let input = gray(3, 1, |x, _| (x * 100) as u8); // 0, 100, 200
        let out = Resize::new(2, 1)
            .with_interpolation(Interpolation::Area)
            .apply(
                &input,
                VideoStreamParams {
                    format: PixelFormat::Gray8,
                    width: 3,
                    height: 1,
                },
            )
            .unwrap();
        assert_eq!(out.planes[0].data, vec![33, 167]);
    }

    #[test]
    fn area_flat_input_is_flat() {
        let input = gray(7, 9, |_, _| 88);
        let out = Resize::new(3, 4)
            .with_interpolation(Interpolation::Area)
            .apply(
                &input,
                VideoStreamParams {
                    format: PixelFormat::Gray8,
                    width: 7,
                    height: 9,
                },
            )
            .unwrap();
        for b in &out.planes[0].data {
            assert_eq!(*b, 88);
        }
    }

    #[test]
    fn area_rgb_channels_independent() {
        // Each channel must be averaged independently — no bleed.
        let mut data = Vec::new();
        for _ in 0..(4 * 4) {
            data.extend_from_slice(&[10, 20, 30]);
        }
        let input = VideoFrame {
            pts: None,
            planes: vec![VideoPlane {
                stride: 4 * 3,
                data,
            }],
        };
        let out = Resize::new(2, 2)
            .with_interpolation(Interpolation::Area)
            .apply(
                &input,
                VideoStreamParams {
                    format: PixelFormat::Rgb24,
                    width: 4,
                    height: 4,
                },
            )
            .unwrap();
        for px in out.planes[0].data.as_chunks::<3>().0 {
            assert_eq!(*px, [10, 20, 30]);
        }
    }

    #[test]
    fn area_yuv420_subsamples_each_plane() {
        // Area resize must drive every plane through the same subsampled
        // dst dimensions as the other kernels. A flat 16×16 4:2:0 frame
        // (Y=200, U=77, V=128) → 8×8 must stay flat with 4×4 chroma.
        let y = vec![200u8; 16 * 16];
        let u = vec![77u8; 8 * 8];
        let v = vec![128u8; 8 * 8];
        let input = VideoFrame {
            pts: None,
            planes: vec![
                VideoPlane {
                    stride: 16,
                    data: y,
                },
                VideoPlane { stride: 8, data: u },
                VideoPlane { stride: 8, data: v },
            ],
        };
        let out = Resize::new(8, 8)
            .with_interpolation(Interpolation::Area)
            .apply(
                &input,
                VideoStreamParams {
                    format: PixelFormat::Yuv420P,
                    width: 16,
                    height: 16,
                },
            )
            .unwrap();
        assert_eq!(out.planes[0].data.len(), 8 * 8);
        assert_eq!(out.planes[1].data.len(), 4 * 4);
        assert_eq!(out.planes[2].data.len(), 4 * 4);
        assert!(out.planes[0].data.iter().all(|&b| b == 200));
        assert!(out.planes[1].data.iter().all(|&b| b == 77));
        assert!(out.planes[2].data.iter().all(|&b| b == 128));
    }

    /// Sum-of-absolute-differences of a plane against its own mean — a
    /// cheap proxy for residual high-frequency energy / aliasing.
    fn dispersion(data: &[u8]) -> u32 {
        let mean = (data.iter().map(|&b| b as u32).sum::<u32>() / data.len() as u32) as i32;
        data.iter().map(|&b| (b as i32 - mean).unsigned_abs()).sum()
    }

    #[test]
    fn area_downscale_is_less_aliased_than_nearest() {
        // 1-px vertical stripes are pure Nyquist-rate horizontal detail.
        // Downscaling 8→3 with nearest point-samples individual stripes, so
        // the output keeps full 0/255 contrast (aliasing — the stripe phase
        // shows through). The area average integrates each ~2.67-px-wide
        // footprint, which always spans both a black and a white stripe, so
        // it collapses to near-uniform mid-grey. Area's residual dispersion
        // must therefore be strictly lower.
        let stripes = gray(8, 1, |x, _| if x % 2 == 0 { 0 } else { 255 });
        let params = VideoStreamParams {
            format: PixelFormat::Gray8,
            width: 8,
            height: 1,
        };
        let near = Resize::new(3, 1)
            .with_interpolation(Interpolation::Nearest)
            .apply(&stripes, params)
            .unwrap();
        let area = Resize::new(3, 1)
            .with_interpolation(Interpolation::Area)
            .apply(&stripes, params)
            .unwrap();
        assert!(
            dispersion(&near.planes[0].data) > dispersion(&area.planes[0].data),
            "nearest ({}) should alias more than area ({})",
            dispersion(&near.planes[0].data),
            dispersion(&area.planes[0].data)
        );
    }

    // ---- Windowed-sinc (Lanczos) + parametric-cubic (Mitchell / B-spline)

    #[test]
    fn sinc_and_lanczos_analytic_properties() {
        // sinc(0) = 1, sinc(non-zero integer) = 0 — the interpolation
        // (cardinal) property the whole reconstruction rests on.
        assert!((sinc(0.0) - 1.0).abs() < 1e-6);
        for k in 1..=5 {
            assert!(sinc(k as f32).abs() < 1e-5, "sinc({k}) != 0");
            assert!(sinc(-(k as f32)).abs() < 1e-5);
        }
        // Lanczos inherits it and is exactly zero at/after the last lobe.
        for a in [1.0f32, 2.0, 3.0] {
            assert!((lanczos(0.0, a) - 1.0).abs() < 1e-6);
            assert_eq!(lanczos(a, a), 0.0);
            assert_eq!(lanczos(a + 0.5, a), 0.0);
            // Even symmetry.
            assert!((lanczos(0.37, a) - lanczos(-0.37, a)).abs() < 1e-6);
        }
    }

    #[test]
    fn mitchell_family_values_and_partition_of_unity() {
        // Cubic B-spline BC(1,0): k(0)=2/3, k(±1)=1/6, everywhere ≥ 0.
        assert!((mitchell_netravali(0.0, 1.0, 0.0) - 2.0 / 3.0).abs() < 1e-6);
        assert!((mitchell_netravali(1.0, 1.0, 0.0) - 1.0 / 6.0).abs() < 1e-6);
        for n in -40..=40 {
            let x = n as f32 / 10.0;
            assert!(
                mitchell_netravali(x, 1.0, 0.0) >= -1e-6,
                "B-spline negative at {x}"
            );
        }
        // Mitchell BC(1/3,1/3): k(0) = (6-2B)/6 = 8/9.
        let b = 1.0 / 3.0;
        assert!((mitchell_netravali(0.0, b, b) - 8.0 / 9.0).abs() < 1e-6);
        // Any interpolating/approximating kernel with support 2 reproduces a
        // constant only if its integer samples partition unity: for the
        // continuous kernel the three integer taps k(f-1)+k(f)+k(f+1)+k(f+2)
        // (over a unit cell) sum to 1 for every fractional offset f.
        for (bb, cc) in [(0.0, 0.5), (1.0 / 3.0, 1.0 / 3.0), (1.0, 0.0)] {
            for n in 0..=10 {
                let f = n as f32 / 10.0;
                let sum = mitchell_netravali(f + 1.0, bb, cc)
                    + mitchell_netravali(f, bb, cc)
                    + mitchell_netravali(f - 1.0, bb, cc)
                    + mitchell_netravali(f - 2.0, bb, cc);
                assert!((sum - 1.0).abs() < 1e-5, "BC({bb},{cc}) sum {sum} at f={f}");
            }
        }
    }

    #[test]
    fn lanczos_interpolates_at_integer_upscale() {
        // At an exact 1:1 "resize" Lanczos must reproduce the input (the
        // kernel is zero at every non-zero integer offset, unit at zero).
        let input = gray(6, 1, |x, _| (x * 40) as u8);
        let out = Resize::new(6, 1)
            .with_interpolation(Interpolation::Lanczos { a: 3 })
            .apply(
                &input,
                VideoStreamParams {
                    format: PixelFormat::Gray8,
                    width: 6,
                    height: 1,
                },
            )
            .unwrap();
        assert_eq!(out.planes[0].data, input.planes[0].data);
    }

    #[test]
    fn kernel_variants_flat_input_is_flat() {
        for interp in [
            Interpolation::Lanczos { a: 2 },
            Interpolation::Lanczos { a: 3 },
            Interpolation::Mitchell,
            Interpolation::BSpline,
        ] {
            let input = gray(9, 7, |_, _| 173);
            let out = Resize::new(4, 12)
                .with_interpolation(interp)
                .apply(
                    &input,
                    VideoStreamParams {
                        format: PixelFormat::Gray8,
                        width: 9,
                        height: 7,
                    },
                )
                .unwrap();
            for b in &out.planes[0].data {
                assert_eq!(*b, 173, "{interp:?} not flat");
            }
        }
    }

    #[test]
    fn lanczos_downscale_is_less_aliased_than_nearest() {
        // Same Nyquist-stripe aliasing probe as the Area test: the scaled
        // (widened) sinc integrates several stripes on downscale, so its
        // residual dispersion must be strictly below nearest's.
        let stripes = gray(8, 1, |x, _| if x % 2 == 0 { 0 } else { 255 });
        let params = VideoStreamParams {
            format: PixelFormat::Gray8,
            width: 8,
            height: 1,
        };
        let near = Resize::new(3, 1)
            .with_interpolation(Interpolation::Nearest)
            .apply(&stripes, params)
            .unwrap();
        let lanc = Resize::new(3, 1)
            .with_interpolation(Interpolation::Lanczos { a: 3 })
            .apply(&stripes, params)
            .unwrap();
        assert!(
            dispersion(&near.planes[0].data) > dispersion(&lanc.planes[0].data),
            "nearest ({}) should alias more than lanczos ({})",
            dispersion(&near.planes[0].data),
            dispersion(&lanc.planes[0].data)
        );
    }

    #[test]
    fn lanczos_upscale_sharper_than_bspline() {
        // On a centre spike, the windowed-sinc keeps a higher peak than the
        // everywhere-positive B-spline (which is the softest cubic).
        let mut data = vec![0u8; 5 * 5];
        data[2 * 5 + 2] = 255;
        let input = VideoFrame {
            pts: None,
            planes: vec![VideoPlane { stride: 5, data }],
        };
        let params = VideoStreamParams {
            format: PixelFormat::Gray8,
            width: 5,
            height: 5,
        };
        let peak = |interp| {
            let o = Resize::new(15, 15)
                .with_interpolation(interp)
                .apply(&input, params)
                .unwrap();
            *o.planes[0].data.iter().max().unwrap()
        };
        assert!(
            peak(Interpolation::Lanczos { a: 3 }) > peak(Interpolation::BSpline),
            "lanczos should out-peak the softer b-spline"
        );
    }

    #[test]
    fn bspline_step_stays_monotone_no_ringing() {
        // Because the B-spline kernel is everywhere non-negative, every
        // output sample is a *convex combination* of source samples — so a
        // monotone (step) input upscales to a monotone-non-decreasing output
        // with no ringing dips/overshoots. The interpolating Lanczos, by
        // contrast, has negative side-lobes and *does* ring at a hard step.
        let input = gray(6, 1, |x, _| if x < 3 { 40 } else { 200 });
        let params = VideoStreamParams {
            format: PixelFormat::Gray8,
            width: 6,
            height: 1,
        };
        let bs = Resize::new(24, 1)
            .with_interpolation(Interpolation::BSpline)
            .apply(&input, params)
            .unwrap();
        let row = &bs.planes[0].data;
        for w in row.windows(2) {
            assert!(w[1] >= w[0], "b-spline step not monotone: {row:?}");
        }
        // Every B-spline sample stays inside the [40, 200] source envelope.
        assert!(row.iter().all(|&b| (40..=200).contains(&b)));
        // Lanczos should ring: at least one sample escapes the envelope.
        let lz = Resize::new(24, 1)
            .with_interpolation(Interpolation::Lanczos { a: 3 })
            .apply(&input, params)
            .unwrap();
        assert!(
            lz.planes[0].data.iter().any(|&b| !(40..=200).contains(&b)),
            "lanczos should overshoot the step envelope"
        );
    }

    #[test]
    fn kernel_variants_yuv420_subsample_each_plane() {
        for interp in [Interpolation::Lanczos { a: 3 }, Interpolation::Mitchell] {
            let y = vec![200u8; 16 * 16];
            let u = vec![77u8; 8 * 8];
            let v = vec![128u8; 8 * 8];
            let input = VideoFrame {
                pts: None,
                planes: vec![
                    VideoPlane {
                        stride: 16,
                        data: y,
                    },
                    VideoPlane { stride: 8, data: u },
                    VideoPlane { stride: 8, data: v },
                ],
            };
            let out = Resize::new(8, 8)
                .with_interpolation(interp)
                .apply(
                    &input,
                    VideoStreamParams {
                        format: PixelFormat::Yuv420P,
                        width: 16,
                        height: 16,
                    },
                )
                .unwrap();
            assert_eq!(out.planes[0].data.len(), 8 * 8, "{interp:?}");
            assert_eq!(out.planes[1].data.len(), 4 * 4);
            assert_eq!(out.planes[2].data.len(), 4 * 4);
            assert!(out.planes[0].data.iter().all(|&b| b == 200));
            assert!(out.planes[1].data.iter().all(|&b| b == 77));
            assert!(out.planes[2].data.iter().all(|&b| b == 128));
        }
    }

    #[test]
    fn kernel_variants_rgb_channels_independent() {
        for interp in [Interpolation::Lanczos { a: 2 }, Interpolation::BSpline] {
            let mut data = Vec::new();
            for _ in 0..(4 * 4) {
                data.extend_from_slice(&[10, 20, 30]);
            }
            let input = VideoFrame {
                pts: None,
                planes: vec![VideoPlane {
                    stride: 4 * 3,
                    data,
                }],
            };
            let out = Resize::new(7, 3)
                .with_interpolation(interp)
                .apply(
                    &input,
                    VideoStreamParams {
                        format: PixelFormat::Rgb24,
                        width: 4,
                        height: 4,
                    },
                )
                .unwrap();
            for px in out.planes[0].data.as_chunks::<3>().0 {
                assert_eq!(*px, [10, 20, 30], "{interp:?} channel bleed");
            }
        }
    }

    #[test]
    fn lanczos_a_is_clamped_not_panicking() {
        // a = 0 folds to 1; absurd a folds to 8. Neither panics.
        let input = gray(4, 4, |x, y| (x + y) as u8 * 20);
        let params = VideoStreamParams {
            format: PixelFormat::Gray8,
            width: 4,
            height: 4,
        };
        for a in [0u8, 1, 8, 200] {
            let out = Resize::new(6, 6)
                .with_interpolation(Interpolation::Lanczos { a })
                .apply(&input, params)
                .unwrap();
            assert_eq!(out.planes[0].data.len(), 36);
        }
    }

    // ---- Kernel-correctness contracts (separability + symmetry)

    #[test]
    fn separable_driver_does_not_cross_axes() {
        // A source that varies only along x (constant down every column)
        // must, after a separable resample, still be constant down every
        // column — the vertical pass may not smear horizontal structure and
        // vice-versa. Proves the two 1-D passes are truly axis-independent.
        for interp in [
            Interpolation::Lanczos { a: 3 },
            Interpolation::Mitchell,
            Interpolation::BSpline,
        ] {
            // varies only in x
            let vx = gray(8, 6, |x, _| (x * 30) as u8);
            let ox = Resize::new(5, 9)
                .with_interpolation(interp)
                .apply(&vx, gray_params(8, 6))
                .unwrap();
            let (ow, oh) = (5usize, 9usize);
            for x in 0..ow {
                let col0 = ox.planes[0].data[x];
                for y in 1..oh {
                    assert_eq!(
                        ox.planes[0].data[y * ow + x],
                        col0,
                        "{interp:?} leaked x-structure into y at col {x}"
                    );
                }
            }
            // varies only in y
            let vy = gray(6, 8, |_, y| (y * 30) as u8);
            let oy = Resize::new(9, 5)
                .with_interpolation(interp)
                .apply(&vy, gray_params(6, 8))
                .unwrap();
            let (ow, oh) = (9usize, 5usize);
            for y in 0..oh {
                let row0 = oy.planes[0].data[y * ow];
                for x in 1..ow {
                    assert_eq!(
                        oy.planes[0].data[y * ow + x],
                        row0,
                        "{interp:?} leaked y-structure into x at row {y}"
                    );
                }
            }
        }
    }

    #[test]
    fn resample_preserves_mirror_symmetry() {
        // A horizontally-symmetric input resized to a different width must
        // stay horizontally symmetric — the half-pixel-centred sampling has
        // no left/right phase bias. (Tested for every kernel, up and down.)
        let sym = gray(9, 1, |x, _| {
            let d = (x as i32 - 4).unsigned_abs();
            (d * 40) as u8
        });
        for interp in ALL_INTERP {
            for tw in [5u32, 15, 21] {
                let o = Resize::new(tw, 1)
                    .with_interpolation(interp)
                    .apply(&sym, gray_params(9, 1))
                    .unwrap();
                let row = &o.planes[0].data;
                let n = row.len();
                for i in 0..n / 2 {
                    assert_eq!(
                        row[i],
                        row[n - 1 - i],
                        "{interp:?} broke mirror symmetry at width {tw}: {row:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn downscale_preserves_mean_within_tolerance() {
        // The anti-aliasing kernels (Area + the scaled-kernel family) are
        // low-pass, so downscaling a gradient must preserve its DC (mean)
        // component closely — a point-sampling kernel that dropped taps
        // would drift. 32→7 on a linear ramp.
        let ramp = gray(32, 1, |x, _| (x * 8) as u8); // mean ≈ 124
        let params = gray_params(32, 1);
        let src_mean = ramp.planes[0].data.iter().map(|&b| b as u32).sum::<u32>() / 32;
        for interp in [
            Interpolation::Area,
            Interpolation::Lanczos { a: 3 },
            Interpolation::Mitchell,
            Interpolation::BSpline,
        ] {
            let o = Resize::new(7, 1)
                .with_interpolation(interp)
                .apply(&ramp, params)
                .unwrap();
            let out_mean = o.planes[0].data.iter().map(|&b| b as u32).sum::<u32>() / 7;
            let drift = (out_mean as i32 - src_mean as i32).abs();
            assert!(
                drift <= 6,
                "{interp:?} mean drift {drift} (src {src_mean}, out {out_mean})"
            );
        }
    }

    // ---- Geometry-edge + hostile-dimension hardening (whole kernel matrix)

    /// Every reconstruction kernel the crate ships, for matrix sweeps.
    const ALL_INTERP: [Interpolation; 7] = [
        Interpolation::Nearest,
        Interpolation::Bilinear,
        Interpolation::Bicubic,
        Interpolation::Area,
        Interpolation::Lanczos { a: 3 },
        Interpolation::Mitchell,
        Interpolation::BSpline,
    ];

    fn gray_params(w: u32, h: u32) -> VideoStreamParams {
        VideoStreamParams {
            format: PixelFormat::Gray8,
            width: w,
            height: h,
        }
    }

    #[test]
    fn one_by_one_source_upscales_to_flat_for_every_kernel() {
        // A 1×1 source has no neighbours — every kernel must fall back to the
        // single sample and paint a flat output (no panic, no OOB).
        let input = gray(1, 1, |_, _| 137);
        for interp in ALL_INTERP {
            let out = Resize::new(9, 7)
                .with_interpolation(interp)
                .apply(&input, gray_params(1, 1))
                .unwrap();
            assert_eq!(out.planes[0].data.len(), 63, "{interp:?}");
            assert!(
                out.planes[0].data.iter().all(|&b| b == 137),
                "{interp:?} 1×1 upscale not flat"
            );
        }
    }

    #[test]
    fn single_row_and_column_geometry_for_every_kernel() {
        for interp in ALL_INTERP {
            // 1×N (single row) upscaled horizontally.
            let row = gray(4, 1, |x, _| (x * 50) as u8);
            let o = Resize::new(11, 1)
                .with_interpolation(interp)
                .apply(&row, gray_params(4, 1))
                .unwrap();
            assert_eq!(o.planes[0].data.len(), 11, "{interp:?} row len");
            assert_eq!(o.planes[0].stride, 11);
            // N×1 (single column).
            let col = gray(1, 4, |_, y| (y * 50) as u8);
            let o2 = Resize::new(1, 11)
                .with_interpolation(interp)
                .apply(&col, gray_params(1, 4))
                .unwrap();
            assert_eq!(o2.planes[0].data.len(), 11, "{interp:?} col len");
            assert_eq!(o2.planes[0].stride, 1);
        }
    }

    #[test]
    fn extreme_downscale_to_one_pixel_for_every_kernel() {
        // 64→1: the single output pixel must be a valid sample (no panic,
        // no divide-by-zero in the footprint / weight normalisation), and a
        // flat field must survive.
        let flat = gray(64, 64, |_, _| 91);
        for interp in ALL_INTERP {
            let o = Resize::new(1, 1)
                .with_interpolation(interp)
                .apply(&flat, gray_params(64, 64))
                .unwrap();
            assert_eq!(o.planes[0].data.len(), 1, "{interp:?}");
            assert_eq!(o.planes[0].data[0], 91, "{interp:?} 64→1 not flat");
        }
    }

    #[test]
    fn extreme_upscale_flat_preserved_for_every_kernel() {
        let flat = gray(3, 2, |_, _| 200);
        for interp in ALL_INTERP {
            let o = Resize::new(97, 61)
                .with_interpolation(interp)
                .apply(&flat, gray_params(3, 2))
                .unwrap();
            assert_eq!(o.planes[0].data.len(), 97 * 61, "{interp:?}");
            assert!(
                o.planes[0].data.iter().all(|&b| b == 200),
                "{interp:?} extreme upscale not flat"
            );
        }
    }

    #[test]
    fn odd_prime_dimensions_no_panic_and_bounded() {
        // Odd/prime source and target dims exercise the fractional-footprint
        // and ceil/floor tap-range math off any power-of-two happy path.
        let input = gray(7, 13, |x, y| ((x * 17 + y * 31) % 256) as u8);
        for interp in ALL_INTERP {
            for (tw, th) in [(5u32, 11u32), (23, 3), (13, 7), (1, 29)] {
                let o = Resize::new(tw, th)
                    .with_interpolation(interp)
                    .apply(&input, gray_params(7, 13))
                    .unwrap();
                assert_eq!(
                    o.planes[0].data.len(),
                    (tw * th) as usize,
                    "{interp:?} {tw}×{th}"
                );
                assert_eq!(o.planes[0].stride, tw as usize, "{interp:?} stride");
            }
        }
    }

    // ---- Randomised no-panic stress sweep (fuzz-lite, deterministic)

    /// Build a valid multi-plane frame for `fmt` at `w × h`, filled from a
    /// per-sample pattern, using the crate's own plane-layout helpers so the
    /// plane count / strides / chroma subsampling always match what
    /// `Resize::apply` expects.
    fn build_frame(fmt: PixelFormat, w: u32, h: u32, mut next: impl FnMut() -> u8) -> VideoFrame {
        let (cx, cy) = crate::blur::chroma_subsampling(fmt);
        let n_planes = match fmt {
            PixelFormat::Yuv420P | PixelFormat::Yuv422P | PixelFormat::Yuv444P => 3,
            _ => 1,
        };
        let mut planes = Vec::with_capacity(n_planes);
        for idx in 0..n_planes {
            let (pw, ph) = crate::blur::plane_dims(w, h, fmt, idx, cx, cy);
            let bpp = crate::blur::bytes_per_plane_pixel(fmt, idx);
            let stride = pw as usize * bpp;
            let mut data = vec![0u8; stride * ph as usize];
            for b in &mut data {
                *b = next();
            }
            planes.push(VideoPlane { stride, data });
        }
        VideoFrame { pts: None, planes }
    }

    #[test]
    fn random_dims_formats_kernels_never_panic() {
        // A small deterministic LCG drives thousands of resamples over every
        // supported pixel format, every kernel, and a wide spread of
        // source/target dimensions (including 1-px axes and up/down flips).
        // Purely a robustness guard: no panic, no OOB, output-shape-correct.
        let mut state: u32 = 0x1234_5678;
        let mut rng = || {
            // Numerical Recipes LCG constants (public-domain integer facts).
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        };
        let formats = [
            PixelFormat::Gray8,
            PixelFormat::Rgb24,
            PixelFormat::Rgba,
            PixelFormat::Yuv420P,
            PixelFormat::Yuv422P,
            PixelFormat::Yuv444P,
        ];
        for _ in 0..600 {
            let fmt = formats[(rng() as usize) % formats.len()];
            let sw = 1 + (rng() % 17);
            let sh = 1 + (rng() % 17);
            let tw = 1 + (rng() % 23);
            let th = 1 + (rng() % 23);
            let interp = ALL_INTERP[(rng() as usize) % ALL_INTERP.len()];
            let frame = build_frame(fmt, sw, sh, || (rng() & 0xff) as u8);
            let out = Resize::new(tw, th)
                .with_interpolation(interp)
                .apply(
                    &frame,
                    VideoStreamParams {
                        format: fmt,
                        width: sw,
                        height: sh,
                    },
                )
                .unwrap_or_else(|e| panic!("resize {fmt:?} {sw}x{sh}->{tw}x{th} {interp:?}: {e}"));
            // Output luma/first plane must be exactly tw×th×bpp.
            let bpp0 = crate::blur::bytes_per_plane_pixel(fmt, 0);
            assert_eq!(
                out.planes[0].data.len(),
                tw as usize * th as usize * bpp0,
                "{fmt:?} {sw}x{sh}->{tw}x{th} {interp:?} plane0 size"
            );
            assert_eq!(out.planes.len(), frame.planes.len());
        }
    }

    #[test]
    fn bicubic_upscale_is_sharper_than_bilinear() {
        // On a single bright pixel surrounded by black, an upscaled
        // bicubic reconstruction keeps a higher peak than bilinear because
        // the cubic has a narrower main lobe (it concentrates more energy
        // at the centre). Compare the brightest output sample.
        let mut data = vec![0u8; 5 * 5];
        data[2 * 5 + 2] = 255; // centre spike
        let input = VideoFrame {
            pts: None,
            planes: vec![VideoPlane { stride: 5, data }],
        };
        let params = VideoStreamParams {
            format: PixelFormat::Gray8,
            width: 5,
            height: 5,
        };
        let bil = Resize::new(15, 15)
            .with_interpolation(Interpolation::Bilinear)
            .apply(&input, params)
            .unwrap();
        let bic = Resize::new(15, 15)
            .with_interpolation(Interpolation::Bicubic)
            .apply(&input, params)
            .unwrap();
        let peak = |d: &[u8]| *d.iter().max().unwrap();
        assert!(
            peak(&bic.planes[0].data) >= peak(&bil.planes[0].data),
            "bicubic peak {} should be >= bilinear peak {}",
            peak(&bic.planes[0].data),
            peak(&bil.planes[0].data)
        );
    }
}
