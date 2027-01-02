# oxideav-image-filter

[![CI](https://github.com/OxideAV/oxideav-image-filter/actions/workflows/ci.yml/badge.svg)](https://github.com/OxideAV/oxideav-image-filter/actions/workflows/ci.yml) [![crates.io](https://img.shields.io/crates/v/oxideav-image-filter.svg)](https://crates.io/crates/oxideav-image-filter) [![docs.rs](https://docs.rs/oxideav-image-filter/badge.svg)](https://docs.rs/oxideav-image-filter) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Pure-Rust single-frame image filters for the [oxideav](https://github.com/OxideAV/oxideav-workspace) framework — codec, container, and filter crates are implemented from the spec (no C codec libraries linked or wrapped, no `*-sys` crates).

This crate specialises in **stateless per-frame effects** — there is no
frame-to-frame context. That's what separates it from sibling crates:

- `oxideav-audio-filter` carries streaming state (echo, resample).
- `oxideav-pixfmt` does colour-space conversion / palette / dither.
- `oxideav-image-filter` (this crate) takes a `VideoFrame` and returns a
  new `VideoFrame` — same filter, same input → same output.

[Engineering notes](ENGINEERING.md) cover filter parameters, distortion, measurement, performance and pixel conversion routes.

## Installation

```toml
[dependencies]
oxideav-core = "0.3"
oxideav-image-filter = "0.1.5"
```

## Filters

### Blur

Separable Gaussian blur with configurable radius + sigma and an optional
plane selector. The two passes keep their intermediate in binary32 (the
result is the 2-D Gaussian rounded once), a picture with alpha blurs its
colour premultiplied (a transparent pixel's colour has no weight), and
the kernel is cut at `8σ`:

```rust
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use oxideav_core::{PixelFormat, VideoFrame, VideoPlane};
    let input_frame = VideoFrame { pts: Some(0), planes: vec![VideoPlane { stride: 64 * 3, data: vec![0; 64 * 64 * 3] }] };
    use oxideav_image_filter::{Blur, ImageFilter, Planes, VideoStreamParams};

    // Stream shape (format / width / height) comes from the stream's
    // CodecParameters, not from the frame.
    let params = VideoStreamParams { format: PixelFormat::Rgb24, width: 64, height: 64 };

    // Blur all planes with radius 3, sigma 1.5 (default).
    let f = Blur::new(3).with_sigma(1.5);
    let out = f.apply(&input_frame, params)?;

    // Blur only the luma plane — leave chroma untouched.
    let f = Blur::new(5).with_sigma(2.0).with_planes(Planes::Luma);
    Ok(())
}
```

### Compositing, distortion, content-aware resizing

A few of the operations beyond the pointwise and window filters; the
[engineering notes](ENGINEERING.md) list every one with its parameters
and how it was verified.

```rust
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use oxideav_image_filter::deep::FloatImage;
    use oxideav_image_filter::{
        Blur, Composite, CompositeOp, DistortImage, DistortMethod, Fx, Gravity, KernelMorphMethod,
        KernelMorphology, LiquidRescale, VirtualPixel, WithVirtualPixel,
    };

    let picture = FloatImage::new(64, 48, 4);
    let overlay = FloatImage::new(16, 16, 4);

    // 70 compose operators with offset, gravity, tiling and a channel mask.
    let composed = Composite::new(CompositeOp::Overlay)
        .with_gravity(Gravity::SouthEast)
        .with_offset(-4, -4)
        .compose_float(&picture, &overlay);

    // One distortion engine: 17 methods, 15 edge rules, area resampling.
    let fitted = DistortImage::new(DistortMethod::ScaleRotateTranslate, vec![1.2, 25.0])
        .with_bestfit(true)
        .with_virtual_pixel(VirtualPixel::Transparent)
        .distort(&composed)?;

    // Any extent-keeping filter under an edge rule: a blur that wraps.
    let seamless = WithVirtualPixel::new(Blur::new(4), VirtualPixel::Tile, 4).apply_float(&picture)?;

    // Seam carving: narrower without squeezing the detail.
    let narrow = LiquidRescale::new(48, 48).apply_float(&seamless);

    // Named morphology kernels and per-pixel expressions.
    let pruned = KernelMorphology::with_named(KernelMorphMethod::Thinning, "lineends")?
        .apply_float(&narrow);
    let tinted = Fx::new("(u - u.mean) * 1.5 + orange / 2")?.apply_float(&pruned);
    assert_eq!((tinted.width(), tinted.height()), (48, 48));
    assert!(fitted.image.width() > 64);
    Ok(())
}
```

## Depth support

Every filter runs at the precision of the picture it is given. An 8-bit
picture takes the filter's 8-bit path; a 16-bit picture (`Gray16Le`,
`Rgb48Le`, `Rgba64Le`, `Ya16Le`, the 10/12/14/16-bit planar YUV(A) and
GBR(A) families) and a float picture run the filter's binary32 kernel —
16-bit words are normalised (`code / 65535`), filtered with no
intermediate quantisation and rounded back once, so nothing passes
through 8 bits. The output layout is the input layout (a filter that
changes layout — an edge detector, a channel extractor — emits its grey
counterpart at the same precision). Alpha is carried at depth and, where
a kernel averages colour across pixels of different coverage (`Blur`,
`Sharpen`, `Unsharp`, `Resize` on the packed layouts, the distortions'
EWA), the colour is weighted by it.

190 of 192 catalogued filters take 16-bit and float pictures; the rest refuse a deep picture with a typed
`Unsupported` (never a silent narrowing). `tests/depth_support_table.rs`
regenerates this table from the filters' own declarations and fails
when a row here is out of date; `tests/depth_analytic.rs` and
`tests/depth_two_input.rs` hold the 8-bit, 16-bit and float results of
blur, statistic, despeckle, morphology, paint, both dither families and
the two-input filters to their closed-form definitions, with and
without alpha; `tests/deep_parity.rs` holds every other float path to
its 8-bit result on widened pictures.

The mask operators (the distance transforms, `SignedDistanceField`,
`VoronoiTransform`, `ProximityFill`, `DistanceMorphology`,
`DistanceOutline`) read a picture only through an integer threshold on
the 8-bit scale and write a result that is 8-bit codes by definition (a
distance in pixels, a label, a binary mask). A deep picture is
thresholded at its own precision — code 32 768 of 65 535 is 127.5 on the
8-bit scale and stays below a threshold of 128 — and the result codes
come back as `code / 255` in the picture's layout.
`WeightedDistanceTransform` seeds its continuous cost from the deep
sample directly.

| filter | 8-bit | 16-bit | float | why not |
|---|---|---|---|---|
| `AdaptiveBlur` | yes | yes | yes |  |
| `AdaptiveResize` | yes | yes | yes |  |
| `AdaptiveSharpen` | yes | yes | yes |  |
| `AdaptiveThreshold` | yes | yes | yes |  |
| `Affine` | yes | yes | yes |  |
| `AnisotropicBlur` | yes | yes | yes |  |
| `AutoGamma` | yes | yes | yes |  |
| `AutoThreshold` | yes | yes | yes |  |
| `Clahe` | yes | yes | yes |  |
| `Enhance` | yes | yes | yes |  |
| `KernelMorphology` | yes | yes | yes |  |
| `KernelMorphology(skeleton)` | yes | yes | yes |  |
| `LiquidRescale` | yes | yes | yes |  |
| `LocalContrast` | yes | yes | yes |  |
| `MeanShift` | yes | yes | yes |  |
| `Polaroid` | yes | yes | yes |  |
| `Segment` | yes | yes | yes |  |
| `SelectiveBlur` | yes | yes | yes |  |
| `WaveletDenoise` | yes | yes | yes |  |
| `VirtualExtent` | yes | yes | yes |  |
| `WhiteBalance` | yes | yes | yes |  |
| `WithVirtualPixel` | yes | yes | yes |  |
| `AutoLevel` | yes | yes | yes |  |
| `AutoTrim` | yes | yes | yes |  |
| `BarrelInverse` | yes | yes | yes |  |
| `BilateralBlur` | yes | yes | yes |  |
| `BlackThreshold` | yes | yes | yes |  |
| `Bloom` | yes | yes | yes |  |
| `BlueShift` | yes | yes | yes |  |
| `Blur` | yes | yes | yes |  |
| `BorderedFrame` | yes | yes | yes |  |
| `BrightnessContrast` | yes | yes | yes |  |
| `BwMix` | yes | yes | yes |  |
| `Canny` | yes | yes | yes |  |
| `Canvas` | yes | yes | yes |  |
| `ColorThreshold` | yes | yes | yes |  |
| `ChannelDither` | yes | yes | yes |  |
| `ChannelExtract` | yes | yes | yes |  |
| `ChannelExtract(U)` | yes | no | no | n/a: reads a chroma plane of 8-bit planar YUV; the deep layouts reach filters as packed RGB / grey |
| `ChannelMixer` | yes | yes | yes |  |
| `Charcoal` | yes | yes | yes |  |
| `ChromaticAberration` | yes | yes | yes |  |
| `Clamp` | yes | yes | yes |  |
| `Cdl` | yes | yes | yes |  |
| `Chop` | yes | yes | yes |  |
| `Clarity` | yes | yes | yes |  |
| `ColorBalance` | yes | yes | yes |  |
| `ColorMatrix` | yes | yes | yes |  |
| `Colorize` | yes | yes | yes |  |
| `Comic` | yes | yes | yes |  |
| `Composite(self)` | yes | yes | yes |  |
| `ConnectedComponents` | yes | yes | yes |  |
| `ContrastStretch` | yes | yes | yes |  |
| `Convolve` | yes | yes | yes |  |
| `Crop` | yes | yes | yes |  |
| `CrossProcess` | yes | yes | yes |  |
| `Crystallize` | yes | yes | yes |  |
| `Curves` | yes | yes | yes |  |
| `Cyanotype` | yes | yes | yes |  |
| `Cycle` | yes | yes | yes |  |
| `Deskew` | yes | yes | yes |  |
| `Despeckle` | yes | yes | yes |  |
| `DistanceMorphology` | yes | yes | yes |  |
| `DistanceOutline` | yes | yes | yes |  |
| `DistanceTransform` | yes | yes | yes |  |
| `Distort` | yes | yes | yes |  |
| `DistortImage` | yes | yes | yes |  |
| `Dither` | yes | yes | yes |  |
| `Drago` | yes | yes | yes |  |
| `DropShadow` | yes | yes | yes |  |
| `Edge` | yes | yes | yes |  |
| `EdgeDetect` | yes | yes | yes |  |
| `Emboss` | yes | yes | yes |  |
| `EmbossDirectional` | yes | yes | yes |  |
| `Equalize` | yes | yes | yes |  |
| `EuclideanDistanceTransform` | yes | yes | yes |  |
| `Evaluate` | yes | yes | yes |  |
| `Exposure` | yes | yes | yes |  |
| `Extent` | yes | yes | yes |  |
| `Feather` | yes | yes | yes |  |
| `VoronoiTransform` | yes | yes | yes |  |
| `ProximityFill` | yes | yes | yes |  |
| `Flip` | yes | yes | yes |  |
| `FloodFill` | yes | yes | yes |  |
| `Flop` | yes | yes | yes |  |
| `Frame` | yes | yes | yes |  |
| `FreiChen` | yes | yes | yes |  |
| `Function` | yes | yes | yes |  |
| `Fx` | yes | yes | yes |  |
| `Gabor` | yes | yes | yes |  |
| `Gamma` | yes | yes | yes |  |
| `GradientConic` | yes | yes | yes |  |
| `GradientMap` | yes | yes | yes |  |
| `GradientRadial` | yes | yes | yes |  |
| `GravityTranslate` | yes | yes | yes |  |
| `Grayscale` | yes | yes | yes |  |
| `Grayscale(gray8)` | yes | yes | yes |  |
| `Hable` | yes | yes | yes |  |
| `Halftone` | yes | yes | yes |  |
| `Heatmap` | yes | yes | yes |  |
| `HoughCircles` | yes | yes | yes |  |
| `HoughLines` | yes | yes | yes |  |
| `HslRotate` | yes | yes | yes |  |
| `HslShift` | yes | yes | yes |  |
| `Implode` | yes | yes | yes |  |
| `InnerShadow` | yes | yes | yes |  |
| `Kmeans` | yes | yes | yes |  |
| `PaletteQuantize` | yes | yes | yes |  |
| `Kuwahara` | yes | yes | yes |  |
| `Laplacian` | yes | yes | yes |  |
| `LaplacianOfGaussian` | yes | yes | yes |  |
| `Level` | yes | yes | yes |  |
| `LinearStretch` | yes | yes | yes |  |
| `MaxRgb` | yes | yes | yes |  |
| `Modulate` | yes | yes | yes |  |
| `Morphology` | yes | yes | yes |  |
| `MorphologyChain` | yes | yes | yes |  |
| `MorphologyEdge` | yes | yes | yes |  |
| `MotionBlur` | yes | yes | yes |  |
| `Negate` | yes | yes | yes |  |
| `Niblack` | yes | yes | yes |  |
| `AddNoise` | yes | yes | yes |  |
| `Normalize` | yes | yes | yes |  |
| `OrderedDither` | yes | yes | yes |  |
| `OtsuThreshold` | yes | yes | yes |  |
| `Paint` | yes | yes | yes |  |
| `Perspective` | yes | yes | yes |  |
| `Pixelate` | yes | yes | yes |  |
| `Polar` | yes | yes | yes |  |
| `Posterize` | yes | yes | yes |  |
| `PosterizeChannels` | yes | yes | yes |  |
| `Prewitt` | yes | yes | yes |  |
| `Quantize` | yes | yes | yes |  |
| `RadialBlur` | yes | yes | yes |  |
| `Reinhard` | yes | yes | yes |  |
| `ReinhardExtended` | yes | yes | yes |  |
| `ReinhardLocal` | yes | yes | yes |  |
| `Resize` | yes | yes | yes |  |
| `Roberts` | yes | yes | yes |  |
| `Roll` | yes | yes | yes |  |
| `Rotate` | yes | yes | yes |  |
| `Scharr` | yes | yes | yes |  |
| `SelectiveColor` | yes | yes | yes |  |
| `Sample` | yes | yes | yes |  |
| `Sauvola` | yes | yes | yes |  |
| `Scale` | yes | yes | yes |  |
| `Sepia` | yes | yes | yes |  |
| `Thumbnail` | yes | yes | yes |  |
| `Shade` | yes | yes | yes |  |
| `Shade(color)` | yes | yes | yes |  |
| `ShadowHighlight` | yes | yes | yes |  |
| `Sharpen` | yes | yes | yes |  |
| `Shave` | yes | yes | yes |  |
| `Shear` | yes | yes | yes |  |
| `SigmoidalContrast` | yes | yes | yes |  |
| `SignedDistanceField` | yes | yes | yes |  |
| `Sketch` | yes | yes | yes |  |
| `Solarize` | yes | yes | yes |  |
| `SplitTone` | yes | yes | yes |  |
| `SparseColor` | yes | yes | yes |  |
| `Splice` | yes | yes | yes |  |
| `Spread` | yes | yes | yes |  |
| `SrgbTransform` | yes | yes | yes |  |
| `Srt` | yes | yes | yes |  |
| `Statistic` | yes | yes | yes |  |
| `Swirl` | yes | yes | yes |  |
| `Temperature` | yes | yes | yes |  |
| `Threshold` | yes | yes | yes |  |
| `RandomThreshold` | yes | yes | yes |  |
| `RangeThreshold` | yes | yes | yes |  |
| `TiltShift` | yes | yes | yes |  |
| `Tint` | yes | yes | yes |  |
| `Toon` | yes | yes | yes |  |
| `Transpose` | yes | yes | yes |  |
| `Transverse` | yes | yes | yes |  |
| `Trim` | yes | yes | yes |  |
| `Unsharp` | yes | yes | yes |  |
| `Vibrance` | yes | yes | yes |  |
| `Vignette` | yes | yes | yes |  |
| `VignetteSoft` | yes | yes | yes |  |
| `Wave` | yes | yes | yes |  |
| `WhiteThreshold` | yes | yes | yes |  |
| `WeightedDistanceTransform` | yes | yes | yes |  |
| `ZoomBlur` | yes | yes | yes |  |
| `Clut (two-input)` | yes | yes | yes |  |
| `Composite (two-input)` | yes | yes | yes |  |
| `Difference (two-input)` | yes | yes | yes |  |
| `DisplacementMap (two-input)` | yes | yes | yes |  |
| `HaldClut (two-input)` | yes | yes | yes |  |
| `Stegano (two-input)` | yes | no | no | n/a: hides a picture in the low bits of 8-bit codes; defined on that storage |
| `Stereo (two-input)` | yes | yes | yes |  |
| `Watermark (two-input)` | yes | yes | yes |  |

## Hald colour tables

Use `HaldTable::new(8)?` to grade a picture with a 512 × 512 Hald table.
The source can have any dimensions. Both frames share a pixel format,
and the output keeps the source alpha and timestamp. Level L stores
L² samples per channel in an L³ × L³ square, red varying fastest.

The `hald-clut` filter infers the level from its second input. It
accepts `interpolation` values `trilinear` (default), `nearest` and
`tetrahedral`. With `repeat: true`, send the table once before the
first picture. The filter keeps it until replacement or reset.

For the older L² × L² strip layout, use `layout: "legacy"` or the
same-size `HaldClut` API. The registry prefers standard Hald when a
side like 64 fits both layouts. The original `HaldClut` API keeps
the strip interpretation in this case.

## Thread budget

Filters are serial unless the caller grants a budget:

```rust
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use oxideav_core::{ExecutionContext, PixelFormat, VideoFrame, VideoPlane};
    let frame = VideoFrame { pts: None, planes: vec![VideoPlane { stride: 64, data: vec![9; 64 * 16] }] };
    use oxideav_image_filter::{Blur, ImageFilter, VideoStreamParams, with_execution_context};

    let params = VideoStreamParams { format: PixelFormat::Rgba, width: 16, height: 16 };
    let ctx = ExecutionContext::with_threads(8);
    let out = with_execution_context(&ctx, || Blur::new(3).apply(&frame, params))?;
    Ok(())
}
```

Inside the closure every filter call on this thread may fan out over at
most `ctx.threads` scoped threads. The split is by whole output rows,
each computed exactly as the serial loop computes it, so the output is
identical at every budget (held by `tests/depth_analytic.rs`). Kernels
that split: the separable convolution (`Blur`, `Sharpen`, `Unsharp`,
`TiltShift`, `Charcoal`, `Canny`), the window filters (`Statistic`,
`Despeckle`, `Morphology`, `Paint`, `Bloom`), `Resize` (every kernel,
separable or cylindrical), `DistortImage`, `Rotate`,
`Composite`, `ColorMatrix`, `AnisotropicBlur`, the ordered mode of
`Dither`, the float path of the pointwise tonal filters, and the 16-bit
/ float packing every deep path goes through. Error diffusion is serial
by definition (each pixel depends on the ones before it).

## Mid-stream shape changes

Every filter built through the registry answers core's in-band
`Frame::StreamParams` event (oxideav-core 0.1.43) on any input port.
One wrapper serves all of them: since each factory derives its whole
plan from its input port specs, the wrapper re-runs the filter's own
factory with the same parameters and the updated input port, so the
re-planned filter is exactly the one a pipeline built for the new shape
from the start would get.

- **Re-plan.** `input_ports()` / `output_ports()` move to the new
  shape. On every output port whose shape (width, height, layout)
  changes — or whose shape follows its input's, the pass-through case —
  the filter emits its own `Frame::StreamParams` (the upstream event's
  parameters with the port's picture shape) before the first frame of
  the new shape. A fixed-target scale whose output does not move
  announces nothing.
- **Refuse.** When the factory cannot plan for the new input — a crop
  window that no longer fits, a layout the filter does not take, a
  two-input filter whose inputs must agree on `(format, width, height)`
  and now would not — the event fails with `Error::Unsupported` naming
  the filter and both shapes; nothing is emitted and the previous plan
  stands.
- **State.** Two-input filters hold the frame waiting on each port. A
  re-plan hands the frames held on the unchanged ports to the new plan
  (`watermark`'s overlay survives a base-size change) and drops the
  changed port's old-shape frame; `reset()` drops them all.

`tests/stream_params.rs` covers scale, crop, colour collapse, a
convolution, transpose, compose and the overlay buffer (frames after
the event equal those of a filter planned for the new shape);
`tests/registry_truth.rs` drives every registered name through a size
change and a layout change (517 re-planned cells, 77 typed refusals —
the composite family and the shape-matched two-input filters — and
every announced shape equals the re-declared port and the next frame's
geometry).

## License

MIT. See [LICENSE](LICENSE).
