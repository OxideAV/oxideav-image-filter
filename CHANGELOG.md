# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.10](https://github.com/OxideAV/oxideav-image-filter/compare/v0.1.9...v0.1.10) - 2027-01-02

### Added

- add Sauvola document binarization for byte and deep layouts

### Fixed

- replicate both edges in local thresholds and stream window sums by row

### Other

- keep converted pixel buffers when stripping frame metadata

## [0.1.9](https://github.com/OxideAV/oxideav-image-filter/compare/v0.1.8...v0.1.9) - 2027-01-01

### Added

- grade arbitrary image sizes with standard Hald tables and three interpolation modes

## [0.1.8](https://github.com/OxideAV/oxideav-image-filter/compare/v0.1.7...v0.1.8) - 2026-12-27

### Other

- Require oxideav-core 0.3

## [0.1.7](https://github.com/OxideAV/oxideav-image-filter/compare/v0.1.6...v0.1.7) - 2026-12-27

### Other

- README, CHANGELOG: this round's operations; Composite Over without the operator dispatch
- several result pictures and further source pictures
- named kernel sets and shapes, virtual-pixel rule per pass
- colour constants, picture statistics, page symbols
- Blend pixel interpolation
- Virtual-pixel rules for every extent-keeping filter
- horizon blending, per-method best-fit windows, resize edge rule
- content-aware rescaling by seam carving
- partial-alpha rules of the quotient, modulus, reflect, hard-mix, blend and hue / chroma / luma operators; map operators by their arguments

### Added

- `LiquidRescale` (`liquid-rescale`): content-aware rescaling by seam
  carving — forward-energy seams on coverage-weighted luma, narrowing
  and widening in both directions, `with_delta_x(0)` for straight
  seams, `with_rigidity`. 8-bit, 16-bit and float.
- `WithVirtualPixel` and `VirtualExtent` (`virtual-pixel`,
  `virtual-extent`): any filter that keeps the picture's extent runs
  under one of the 15 virtual-pixel rules (tile, mirror, a colour, …)
  instead of repeating the border pixel; `virtual_extent::extend` grows
  a float picture by a margin read under a rule.
- `KernelMorphology::with_virtual_pixel`: the picture continued past
  its border, re-read before each pass of each kernel.
- `MorphKernel::named` / `KernelMorphology::with_named`: the named
  kernels — `octagon`, `cross`, `ring`, `peaks` and the hit-and-miss
  families `edges`, `corners`, `diagonals`, `lineends`,
  `linejunctions`, `ridges`, `convexhull`, `thinse`,
  `skeleton[:1|2|3]`; also `MorphKernel::octagon`, `cross`, `ring`,
  `peaks`. The `morphology` pipeline filter reads the names and takes
  `virtual_pixel`.
- `Fx`: colour constants (CSS names, `grayN`, `#hex`, `rgb()`,
  `rgba()`, `gray()`, `hsl()`), picture statistics (`mean`,
  `standard_deviation`, `maxima`, `minima`, `median`, `kurtosis`,
  `skewness`, per picture and per channel: `u.mean.g`, `v.maxima`),
  `page.width` / `height` / `x` / `y`, `o`, `luma`.
- `channel_fx_list`: `;` for several result pictures, `|` to read the
  next picture of a list.
- `PixelInterpolate::Blend`.
- `ReverseMap::horizon`: a mapping states the line its defined region
  ends at, and the renderer blends the pixels on it.

### Changed

- `Composite`: `DivideDst` / `DivideSrc`, `ModulusAdd` /
  `ModulusSubtract`, `Reflect`, `HardMix`, `Blend` with arguments,
  `Bumpmap` and `CopyBlack` fold partial alpha by the rules measured on
  a grid of colour / coverage probes; `Hue`, `Saturate`, `Luminize`,
  `Colorize` and `Modulate` work in the hexagonal hue–chroma–luma model
  (chroma `max − min`, Rec. 601 luma) and no longer blend the colour by
  coverage. 65 of the 70 operators are now within 45 dB of the
  validator on partial-alpha pictures (48 before); the remaining five
  (`SoftLight`, `DarkenIntensity`, `LightenIntensity`, `Rmse`,
  `Threshold`) are defined here because the validator build's result
  is degenerate. `DarkenIntensity` / `LightenIntensity` now return the
  whole pixel of lower / higher intensity.
- `Composite` map operators: `Displace` and `Distort` take pixels of
  displacement at a full map value (default: half the map's extent,
  was 20) and read coverage-weighted bilinear with the map's alpha
  scaling the result's; `Distort` offsets from the map's centre; `Blur`
  is a Gaussian ellipse of the map's deviations (at least half a
  pixel), with an optional turn, and returns the destination when it
  has no arguments.
- `DistortImage`: the pixels a perspective horizon passes through are
  blended towards the matte colour (36.8 → 110.9 dB against the
  validator with point sampling; 35–37 → 41–93 dB with area
  resampling). The `+distort` windows of `Polar`, `DePolar`,
  `Cylinder2Plane` and `Plane2Cylinder` follow the measured rules and
  `BilinearForward` keeps the input window; a `Polar` / `DePolar`
  radius of `0` reaches the nearest edge and a negative one the
  farthest corner; `Resize` reads the picture's own edge under every
  virtual-pixel rule (38.4 → 108.5 dB on an enlargement).
- `Fx`: the spelled-out `red`, `green`, `blue`, `cyan`, `magenta` and
  `yellow` are colour constants, as the validator reads them; the
  channels are `r`, `g`, `b`, `a` (and `c`, `m`, `y`, `o`).
- `MorphKernel::parse("cross:r")` is the diagonal cross with radius 2
  by default (it was an alias of `plus`).

### Performance

- `Composite` with `Over` skips the dispatch over the seventy
  operators: 1 MP serial 7.4 → 5.4 ms at 8 bits, 8.4 → 6.6 ms at 16.
- No other hot path moved (`benches/throughput.rs`, 1 MP serial,
  before / after): blur r3 7.0 / 6.2 ms, resize ½ Lanczos 4.6 / 4.6,
  distort SRT area 84 / 80–87, distort perspective area 126 / 119–122,
  fx expression 157 / 150–154, kernel morphology 91 / 90. The horizon
  blend costs nothing for a mapping without one. `LiquidRescale`
  narrows 1 MP by 5 % in 174 ms.

## [0.1.6](https://github.com/OxideAV/oxideav-image-filter/compare/v0.1.5...v0.1.6) - 2026-12-13

### Other

- separate image-filter usage from engineering notes
- Repair rustdoc links and mark literal notation as code
- README, CHANGELOG: resize operations, extent rules, per-kernel validation and speed
- AdaptiveResize in the plane's own storage
- resize module comments describe the rules, not the tool
- thread-budget identity of every resize operation; Scale exactness
- Thumbnail and Scale through the row pipeline
- advance four output positions together in the tap gather
- Resize as a row pipeline: no picture-sized float buffers, cheaper pass first
- 16-bit and float paths for Sketch, Toon, Comic, HoughLines, HoughCircles
- thumbnail, sample, scale, adaptive-resize; geometry strings
- Resize geometry, Thumbnail, AdaptiveResize; box-edge tap rule
- sample position inside the output pixel, planar layouts
- wording of the coverage section
- measured blue-noise mask build times
- 16-bit and float paths for FreiChen and Gabor; live dither tests held to the reference build
- clahe, polaroid: bound working memory under hostile parameters
- 16-bit and float paths for Crystallize, FloodFill, Halftone, InnerShadow and Feather
- Affine, Srt, Perspective and Polar rendered by the distortion engine
- Hilbert dither, palette quantiser, selective blur, kernel morphology, Radon range; bench entries and README figures
- ten more operators fold partial alpha as the validator does; algebraic property tests
- issue #12 operators: auto-threshold, white balance, local contrast, CLAHE, adaptive / selective blur, enhance, wavelet denoise, mean shift, segment, kernel morphology, polaroid, poly, channel-fx; Fx statements, loops and a second picture
- one engine for threshold maps, stencil and Hilbert-curve diffusion; clustered-dot and blue-noise maps; palette quantisation; Radon skew estimate
- geometric-resampling throughput (megapixels per second, before / after / 8 threads); CHANGELOG figures
- tabulated taps for every separable kernel, bicubic and area through two passes; distort: monomorphic gather, cached footprints
- cylindrical and linear-light options held by tests; distort fuzz target; README for the engine
- one engine on a reverse map and its Jacobian; cylinder / resize methods, mesh, dither, pyramid-bounded area resampling
- clippy 1.100: iterate instead of indexing by a range (needless_range_loop)
- arbitrary angles turn clockwise like the quarter turns; deskew removes the tilt
- coverage passes under the thread budget; README operator names and resize figures
- colour weighted by alpha on packed alpha layouts; analytic BC and area tests
- mask and distance operators take 16-bit and float pictures
- deep paths for anisotropic blur, bloom, quantize, tilt-shift, stereo; README depth table and throughput table
- fixed-size pixel chunks in the row kernel (clippy)
- composite tile placement and 16-bit compose; row parallelism for resize, rotate, colour matrix, tone maps
- watermark, clut, hald clut, displacement map, channel extract: float paths
- element radius as a filter field, StructuringElement stays unit-only
- window filters: exact and bounded at any window size
- sliding-window oil paint at every depth
- parametrised square / diamond / disk elements on the shared kernels
- one binary32 kernel at every depth, 16-bit and float natively
- shared window kernels, thread budget, hop routes for two-input filters

### Fixed

- `Resize` with a named filter: a source pixel whose centre lies
  exactly on the kernel's lower edge was counted (and one on the upper
  edge could be lost to a binary32 rounding of its position). The taps
  of output centre `b` are now the pixels `⌊b − r + ½⌋ ≤ i < ⌊b + r +
  ½⌋`, positions in binary64 — measured tap for tap on 28 extent pairs.
  Visible on the `Box` filter at ratios such as 3 : 2, where every
  third pixel was averaged into two outputs (52 dB against the
  validator, now identical).
- `Composite` on partial alpha: `Difference`, `Exclusion`,
  `LinearDodge`, `LinearLight`, `PegtopLight`, `SoftBurn`, `SoftDodge`,
  `Stamp`, `Freeze`, `Negate` and `Intensity` now fold coverage the way
  the validator does (fitted black-box on a grid of colour / coverage
  probes; identical or ≥ 83 dB in the live test, from 6–28 dB), and
  `PegtopLight` uses the curve measured for it (the piecewise soft-light
  curve). `Rmse`, `DarkenIntensity`, `Bumpmap` and `Threshold` take
  their measured alpha rules (closer; not yet at the 45 dB bar).
- `Rotate` by an angle that is not a multiple of 90° turned the picture
  counter-clockwise, against its documentation and against its own
  exact quarter-turn path (89° and 90° went opposite ways). Positive
  angles now turn clockwise at every angle, on the 8-bit and the float
  path. `Deskew`, which applies `Rotate` by the negative of the tilt it
  measures, therefore doubled the tilt; it now removes it.

### Performance

- `Resize`, `Thumbnail`, `Scale`, `AdaptiveResize`: the resampler is a
  row pipeline from the plane's storage to the output's (no
  picture-sized float copies), runs the vectorised vertical pass first
  on reductions, and advances four output positions together in the tap
  gather. 12 MP → 1 MP serial, `Rgb24`: Lanczos 152 → 28 ms, Mitchell
  69 → 20, area 31 → 10, bicubic 15 → 8, nearest 4.7 → 1.8; `Scale` on
  `Rgb48Le` 107 → 8.5. Enlargements are bit-identical to before;
  reductions differ in the last place of a binary32 sum (under 0.1 % of
  8-bit codes, one code at most). `benches/resize.rs` and the README
  table cover every kernel class at 8 bits, 16 bits and float.
- Hilbert-curve dither: the fading error sum is a running value (about
  2× at 1 MP: 15.5 → 29 MP/s).
- `PaletteQuantize` / `Palette::adaptive`: colours binned in an
  open-addressing table that coarsens as it overflows, the
  nearest-colour search seeded with the previous pixel's entry, distinct
  colours matched once without dither (1.2–2.6× serial at 1 MP).
- `SelectiveBlur` 2.5×, `KernelMorphology` 1.5–1.8× serial; `Deskew`'s
  Radon search sums only the slopes inside the angle range (±10°: 5× the
  full range); `Fx` rows run under the thread budget (8.6× at 8
  threads). README table.

### Changed

- `Affine`, `Srt`, `Perspective` and `Polar` are rendered by the
  distortion engine (same definition: per-channel bilinear point
  sampling, background outside the source rectangle; within one 8-bit
  code of the previous output, `tests/legacy_warps.rs`). They now run
  their rows under the thread budget, and their 8-bit path is the float
  kernel rounded once.

### Added

- `ResizeGeometry`: output-extent rules — fit, fill, exact, one side,
  percentages, pixel count, shrink-only / enlarge-only, and the compact
  text form (`"800x600>"`, `"50%"`, `"256x256^"`, `"10000@"`) — with
  the measured rounding (halves up, at least 1). `Resize::for_geometry`,
  `Thumbnail::for_geometry`, `AdaptiveResize::for_geometry`; every
  resizing pipeline filter takes `"geometry"`.
- `Thumbnail` (`thumbnail`): staged reduction — point-sample to 4× the
  target from 5 : 1, box-filter to 2× from 3 : 1, then `LanczosSharp`.
- `AdaptiveResize` (`adaptive-resize`): mesh interpolation on the
  triangle split of each 2 × 2 cell along its flatter diagonal, colour
  weighted by coverage; 8-bit, 16-bit and float in their own storage.
- `Sample::with_offset`: where inside the output pixel the source is
  read (`"offset"` in the `sample` pipeline filter). `Sample` takes
  every byte-addressable layout, planar ones on their own grids.
- `Scale` takes every byte-addressable sampled layout natively (planar
  YUV, 10–16-bit words) and runs under the thread budget; `sample` and
  `scale` are pipeline filters.
- 16-bit and float paths for `Sketch`, `Toon`, `Comic`, `HoughLines`
  and `HoughCircles`: 186 of 188 catalogued filters take deep pictures
  (the two others are defined on 8-bit storage).
- `tests/magick_resize.rs`: all 31 named filters against the validator
  on integer and odd ratios in both directions at 8 and 16 bits (every
  case ≥ 73 dB at 8 bits, ≥ 94 dB at 16; README table), the thumbnail
  stages and the adaptive resize. `tests/resize_modes.rs`: 111 measured
  extent rows, the stage structure, the mesh, the sample offsets and
  thread-budget identity, without the tool.
- 16-bit and float paths for `Crystallize` (cell means at the
  picture's precision), `FloodFill` (one generic scan-line fill for
  bytes and floats; tolerance and fill colour on the 8-bit scale),
  `Halftone`, `InnerShadow`, `Feather` (unquantised coverage ramp),
  `FreiChen` (the projection cosine on the deep luma) and `Gabor` (the
  kernel on the deep luma; its convolution now runs under the thread
  budget). `tests/deep_parity.rs` holds each to its 8-bit result. 179 of
  186 catalogued filters now take deep pictures; `Sketch`, `Toon`,
  `Comic`, `HoughLines` and `HoughCircles` still refuse them.
- `tests/composite_properties.rs`: Porter–Duff coverage rules,
  role-exchange identities and disjoint decompositions, associativity of
  `over`, commutativity / duality / neutral colours of the blends, the
  channel mask, and 8-bit / 16-bit / float agreement at every thread
  budget for all 70 operators.
- `tone_auto`: `AutoThreshold` (Otsu / Kapur / Triangle — the level
  chosen on `rose:` is the validator's for all three), `WhiteBalance`
  (grey world in CIE L\*a\*b\*), `LocalContrast`, `Clahe`
  (contrast-limited adaptive equalisation with bilinear tile blending).
- `adaptive`: `AdaptiveBlur`, `AdaptiveSharpen`, `SelectiveBlur`,
  `Enhance`, `WaveletDenoise` (à-trous layers thresholded by their
  kernel norms) and `MeanShift`, row bands under the thread budget.
- `segment`: `Segment` (histogram-valley segmentation with a minimum
  class share).
- `morph_kernel`: `KernelMorphology` over `MorphKernel`s (user-supplied
  with don't-care cells, or generated) — erode, dilate, open, close,
  smooth, the three edges, top hat, bottom hat, hit-and-miss, thinning,
  thicken, `skeleton()`; several kernels; iterate until stable.
- `Polaroid` (card, turn, soft shadow; RGBA out).
- `sequence::poly` (`-poly`) and `sequence::channel_fx` (`-channel-fx`:
  exchange, copy, constant, bare channel lists), both exact against the
  validator.
- `Fx`: `v` and `u[k]` (`Fx::apply_images`), `;` statements with user
  variables and compound assignment, `while` / `for` / `do` / `if`,
  `hue` / `saturation`, `t` / `n`, and the functions `clamp`, `gauss`,
  `sinc`, `isnan`, `not`, `alt`, `drc`, `rand`, `channel`; rows are
  evaluated under the thread budget.
- Factories `auto-threshold`, `white-balance`, `local-contrast`,
  `clahe`, `adaptive-blur`, `adaptive-sharpen`, `selective-blur`,
  `enhance`, `wavelet-denoise`, `mean-shift`, `segment`, `polaroid`,
  `morphology`, `skeleton`, `fx`, `rotational-blur`.
- README: an operation-coverage table for the requested operations.
- Dither engine (`diffusion`): `DitherMethod` — threshold maps, error
  diffusion through any `DiffusionStencil` (the tabulated kernels, taps,
  or rows) in raster or serpentine order, and error diffusion along a
  Hilbert curve with a fading error memory. `ChannelDither` quantises
  each channel (alpha on request) to its own level count with any
  method. 8-bit, 16-bit and float; ordered methods run under the thread
  budget.
- Generated threshold maps (`screens`): `ThresholdMap::clustered_dot(
  period, angle, SpotShape)` (exactly tiling halftone screens at any
  period and angle; round / diamond / line / square spots) and
  `ThresholdMap::blue_noise(size)` (void-and-cluster on a torus,
  deterministic, cached). `ThresholdMap::named` takes `blue-noise`,
  `blue<size>`, `dot<period>[@<angle>]`, `diamond…`, `line…`, `square…`.
- Colour quantisation (`palette`): `Palette` (given, read from a
  picture, or `Palette::adaptive` — variance splitting refined by
  Lloyd's iteration, alpha-aware) and `PaletteQuantize` (remap to a
  palette or to `n` chosen colours with any `DitherMethod`, full colour
  error; `indexed()` for palette writers).
- `Deskew`: discrete Radon (projection-profile) skew estimate
  (`SkewEstimator::Radon`, module `radon`), now the default; ±45° range;
  16-bit and float pictures. `SkewEstimator::SteppedVariance` is the
  previous estimator.
- Factories `channel-dither`, `dither-hilbert` / `dither-riemersma`,
  `dither-blue-noise`, `dither-clustered-dot` / `dither-halftone`,
  `palette-quantize` / `quantize-colors` / `colors` / `remap`; `deskew`
  takes `"estimator"`.
- `Resize::with_cylindrical(true)`: the kernel applied as a function of
  the radial distance in one elliptical gather per output pixel (same
  response in every direction), on every layout and depth; a windowed
  sinc takes its radial jinc form. `Resize::with_linear_light(true)`:
  colour samples resampled in linear light (sRGB curve, alpha left as
  coverage, float range kept; YUV / CMYK converted to RGB and back).
  JSON `"cylindrical"` / `"linear_light"`. `tests/resize_options.rs`.
- Distortion engine (`DistortImage`): one renderer driven by a reverse
  mapping and its Jacobian (`ReverseMap`, public — a closure
  `Fn(x, y) -> Option<(u, v)>` is one; `DistortImage::engine()` +
  `distort_with` run a caller's mapping with the same sampling).
  New methods `Cylinder2Plane`, `Plane2Cylinder` and `Resize`;
  `Polynomial` up to order 16 (coordinates normalised before the
  least-squares fit); `with_shepards_power`; `with_scale` (output
  scaling); `with_filter_options` (blur, support, lobes, window, `B` /
  `C`, sigma for the area filter); `output_extent`; best fit for
  `BilinearForward` and the cylinder methods. `PixelInterpolate::Mesh`
  and `VirtualPixel::Dither`. The `distort-image` factory takes
  `bestfit`, `viewport`, `scale`, `power`, `background`, `matte` and the
  filter overrides, and declares the resulting extent on its port.
- Area resampling under distortion: every built-in mapping gives its
  closed-form Jacobian (central differences remain the default for a
  caller's mapping); the footprint ellipse is the image of the unit
  circle, clamped to at least one source pixel; a windowed-sinc filter
  is used in its radial form (jinc, support at the jinc's zeros, Lanczos
  window = the jinc's main lobe; `LanczosRadius` keeps a whole-pixel
  radius); footprints wider than four source pixels are gathered from a
  box-prefiltered pyramid, so the cost per output pixel is bounded at
  any minification (a perspective horizon no longer integrates the
  whole picture per pixel).
- `tests/distort_properties.rs`: identity maps exact, map ∘ inverse ≈
  identity, constant pictures constant for every method × resampling,
  agreement with `Resize` and `Rotate`, no aliasing under minification,
  coverage-weighted colour, every depth / layout, identical output at
  every thread budget. `fuzz/fuzz_targets/distort.rs` drives every
  method with arbitrary arguments and options.
- `with_execution_context(&ExecutionContext, || …)`: a scoped thread
  budget for every filter call made inside the closure. Kernels that
  split by rows (the separable convolution behind `Blur` / `Sharpen` /
  `Unsharp`, the window filters behind `Statistic` / `Despeckle`, the
  16-bit word hop) fan out over scoped threads under it; serial by
  default, output identical at every budget.
- Two-input filters take the routes single-input filters take: any
  8-bit layout through the packed-RGB hop and any 16-bit / float layout
  through the float hop (`Composite`, `Clut`, `Watermark`, … on
  `Rgba64Le`, `Bgra`, planar YUV, …), both pictures converted, the
  result converted back. A 16-bit composite was a typed refusal before.
- `Difference` on the float layouts (and through them every 16-bit
  layout), exact at depth.
- `Dither` at every depth: 16-bit and float pictures are dithered at
  their own precision (a 16-bit flat tone between two 8-bit codes keeps
  its mean; output levels are 16-bit codes), alpha untouched. It was an
  8-bit-only filter.
- `StructuringElement::Square`, `Diamond` and `Disk`, sized by the new
  `radius` of `Morphology` / `MorphologyEdge` (`with_radius`, also on
  `MorphologyChain`), with `StructuringElement::runs(radius)`,
  `footprint(radius)` and `reach(radius)`; the morphology factories take
  `{"element": "square" | "diamond" | "disk", "radius": r}`.
- `Paint` at every depth (it was 8-bit only): the oil-paint vote on
  16-bit and float pictures, the bucket mean kept at the picture's
  precision.
- `Watermark`, `Clut`, `HaldClut`, `DisplacementMap` and
  `ChannelExtract` at every depth (they were 8-bit only): the same rules
  in binary32, nothing rounded to 8 bits. `ChannelExtract` emits
  `GrayF32Le` for a float or 16-bit input (a deep channel is never
  narrowed) and `Gray8` for an 8-bit one, as before.
- `Composite::with_tile`: the overlay repeated across the destination
  from the placement point (gravity + offset); the `composite-*`
  factories take `offset_x` / `offset_y` / `tile`. `Composite::compose`
  returns `Gray16Le` / `Rgb48Le` / `Rgba64Le` destinations as 16-bit
  words (they came back as `RgbaF32Le`). The compositing rows run under
  the thread budget.
- `AnisotropicBlur`, `Bloom`, `Quantize`, `TiltShift` and `Stereo` at
  every depth (they were 8-bit only).
- The mask operators (`DistanceTransform`,
  `EuclideanDistanceTransform`, `SignedDistanceField`,
  `VoronoiTransform`, `ProximityFill`, `DistanceMorphology`,
  `DistanceOutline`, `WeightedDistanceTransform`) take float and 16-bit
  pictures: the threshold is applied at the picture's precision and the
  result codes come back in its layout.
- README: a filter × {8-bit, 16-bit, float} support table generated
  from the filters' declarations (`tests/depth_support_table.rs` fails
  when it is out of date) — 155 of 170 catalogued filters take 16-bit
  and float pictures — and a before → after throughput table.
- `benches/throughput.rs`: wall-clock throughput of the most used
  filters at 1 MP / 12 MP, 8- and 16-bit, any thread budget.

### Changed

- `Resize` throughput, output bit-identical: one tap table per axis for
  every separable kernel, a horizontal pass on fixed-size pixels,
  bicubic through two separable passes (1.5× enlargement of a 12 MP
  `Rgba` picture 1452 → 294 ms serial), the area average tabulated and
  under the thread budget (187 → 82 ms for ¼ of 12 MP), Lanczos ½
  221 → 136 ms. `DistortImage` area resampling 6193 → 2359 ms serial on
  12 MP (213 ms under 8 threads). Figures and method in the README.
- `DistortImage` renders rows under the thread budget
  (`with_execution_context`), allocates nothing per pixel, reads the
  area filter from a weight table, and keeps the input's channel count
  internally (no RGBA detour for grey / RGB pictures). A map that only
  shifts by whole pixels (the identity included) copies samples
  untouched whatever the resampling. Output values under area
  resampling changed slightly (closed-form Jacobians, tabulated
  weights); the black-box comparison in `tests/magick_distort.rs` holds
  at the same thresholds and now covers twelve area filters.
- `Blur` (and with it `Sharpen` / `Unsharp`) keeps the intermediate of
  its two passes in binary32 — the result is the 2-D Gaussian rounded
  once instead of twice — and on `Rgba` / `RgbaF32Le` (and the 16-bit
  layouts with alpha) blurs colour premultiplied by alpha, so the colour
  of a transparent pixel no longer bleeds into its neighbours.
- `Dither` runs one binary32 kernel for every depth. Error diffusion
  no longer truncates the diffused error to whole 8-bit codes (the
  integer division dropped up to a code per tap), and the ordered mode
  compares against the exact centred thresholds `(m + ½)/n² − ½` scaled
  to the level spacing. 8-bit outputs differ from 0.1.5 in individual
  dots, not in tone; the ordered mode's rows run under the thread budget.
- `Morphology` / `MorphologyChain` / `MorphologyEdge` run on the shared
  kernels at every depth: `k` passes of a square are one separable
  running extreme of radius `k` (cost independent of `k`), a diamond or
  disk is whole-row runs. Same results.
- `Paint` slides its window (cost per pixel `O(radius + levels)`, was
  `O(radius²)`) and runs under the thread budget. The intensity bucket
  is now `⌊Y · levels⌋` on the normalised luma at every depth, and the
  bucket mean is rounded to nearest (was truncated).
- Row parallelism under the thread budget also for `Resize` (both
  resampler passes, the bilinear / bicubic path, packing), `Rotate`,
  `ColorMatrix`, the pointwise tonal filters' float path and the float
  packing every deep path goes through. The separable resampler's
  vertical pass sums whole rows.
- `Bloom`'s glow is the exact box mean of the highlights (it was
  truncated to whole codes after each of its two passes), and
  `AnisotropicBlur` steps run under the thread budget.
- `Resize` with an averaging kernel weights colour by alpha on the
  packed layouts that carry one (`Rgba`, `Bgra`, `Argb`, `Abgr`, `Ya8`,
  `Ya16Le`, `Rgba64Le`, `RgbaF32Le`): a transparent pixel's colour no
  longer fringes its neighbours. Opaque pictures are bit-identical.
- `Statistic` and `Despeckle` cost no longer grows with the window
  area: sliding-histogram median (8- and 16-bit; a sorted sliding window
  for arbitrary floats), block-scan minimum / maximum, running-sum mean.
  Same results (the 8-bit mean is now rounded from the exact sum).
- The float hop of `Rgba64Le` / `Rgb48Le` / `Gray16Le` is done in-crate
  (`code / 65535` and back, row-parallel), equal to `oxideav-pixfmt` on
  every code.

## [0.1.5](https://github.com/OxideAV/oxideav-image-filter/compare/v0.1.4...v0.1.5) - 2026-11-07

### Other

- the r484 Imagick operations
- row and column passes with magick's extents, offsets and pivots ([#12](https://github.com/OxideAV/oxideav-image-filter/pull/12))
- ASC colour decision list with magick's clamp and luma rules, bit-exact ([#12](https://github.com/OxideAV/oxideav-image-filter/pull/12))
- live magick_ops comparisons pin the 7.1.2 reference build, skip the Windows runner's
- sample / scale, bit-exact against magick ([#10](https://github.com/OxideAV/oxideav-image-filter/pull/10))
- evaluate-sequence (15 operators), separate and combine, matched on magick ([#12](https://github.com/OxideAV/oxideav-image-filter/pull/12))
- ordered dither: every magick threshold map built in, recovered black-box, bit-exact at 2/3/6 levels ([#15](https://github.com/OxideAV/oxideav-image-filter/pull/15))
- raise / +raise bevel, matched on magick ([#12](https://github.com/OxideAV/oxideav-image-filter/pull/12))
- splice / chop with gravity, bit-exact against magick ([#12](https://github.com/OxideAV/oxideav-image-filter/pull/12))
- threshold family: white / black / range / color / random threshold, matched on magick ([#12](https://github.com/OxideAV/oxideav-image-filter/pull/12))
- API hygiene: non_exhaustive parameter records + enums, builders, hidden internals

### Added

- the threshold family of `-white-threshold`, `-black-threshold`,
  `-range-threshold`, `-color-threshold` and `-random-threshold` (#12):
  `WhiteThreshold` / `BlackThreshold` (intensity against per-channel
  thresholds by default, own values under a `ChannelMask`, alpha
  threshold `1.0` unless given), `RangeThreshold` (soft or hard
  band-pass), `ColorThreshold` (opaque white inside an RGBA box) and the
  seeded `RandomThreshold`; every rule measured on `magick`, and
  `tests/magick_ops.rs` matches it on an RGBA `rose:` within one 8-bit
  code (exact for all but the ramps)
- `Splice` / `Chop` (#12 `-splice` / `-chop`): insert background rows
  and columns or remove them, placed by offset and gravity with the
  positioning rules measured on `magick` (including its west-gravity
  row centring and the negative-offset fills); bit-exact against
  `magick` for every gravity on `rose:` with alpha
- ordered dither (#15): every map `magick -list threshold` names is
  built in — `o3x3`, `o8x8`, the halftones `h4x4a` / `h6x6a` / `h8x8a`
  / `h4x4o` / `h6x6o` / `h8x8o` / `h16x16o` and the circles `c5x5b` /
  `c5x5w` / `c6x6b` / `c6x6w` / `c7x7b` / `c7x7w`, with their aliases —
  their cells and divisors recovered black-box from `magick`'s output on
  flat 16-bit pictures; `ThresholdMap::names`; all 19 maps bit-exact
  against `magick` at 2, 3 and 6 levels on a ramp and on `rose:`
- image lists (#12): `evaluate_sequence` with `SequenceOp` Mean,
  Median (whole pixels ranked by sample sum), Min, Max, Add, Abs,
  Subtract, Multiply, Divide, RootMeanSquare, AddModulus, And, Or, Xor
  and Set — each rule measured on `magick`, all within one 8-bit code of
  `magick -evaluate-sequence` on three `rose:` variants (13 of 15
  exact); `separate` / `combine_channels` (`-separate` / `-combine`),
  exact
- `Sample` / `Scale` (#10 `-sample` / `-scale`): point sampling with
  `magick`'s boundary rule (a centre on a pixel boundary takes the lower
  pixel; whole pixels copied, every packed layout) and the exact box
  average in both directions (alpha-weighted); bit-exact against
  `magick` shrinking and enlarging, RGB and RGBA
- `Cdl` (#12 `-cdl` / `colorDecisionListImage`): slope / offset /
  power clamped after the power, then saturation about the input pixel's
  luma (`0.21267 / 0.71526 / 0.07217`), all measured on `magick`;
  `Cdl::from_xml` reads the colour-correction document; bit-exact
  against `magick` on an RGBA `rose:`
- `Shear` (#12 `-shear XxY` / `shearImage`): a row pass then a column
  pass onto the sheared parallelogram's bounding canvas, linear
  resampling, background fill; the extents, offsets and pivots measured
  on `magick` — bit-exact for single-axis shears (either sign) and for
  most angle pairs, ≥ 59 dB for the rest
- `Raise` (#12 `-raise` / `+raise`): the raised or sunk bevel, its
  diagonal corner split and its four shading factors measured on
  `magick`; within one 8-bit code of `magick` on an RGBA `rose:`

- `MorphologyChain::new(first, second)`, and a `with_<field>` builder
  setter for every public field of the filter parameter structs below
  that lacked one, so callers can build them without struct literals.

### Changed

- ordered dither quantises in binary64 and takes a sample that is a
  16-bit code as that exact code, so a sample on a level boundary falls
  on the same side as `magick`'s (one circle map at 3 levels differed)
- `#[non_exhaustive]` on the filter parameter structs
  `AdaptiveThreshold`, `Affine`, `AnisotropicBlur`, `AutoTrim`,
  `BarrelInverse`, `BilateralBlur`, `Bloom`, `BlueShift`,
  `BorderedFrame`, `BwMix`, `Canny`, `Canvas`, `ChannelExtract`,
  `ChannelMixer`, `Charcoal`, `ChromaticAberration`, `Clarity`,
  `ColorBalance`, `ColorMatrix`, `Colorize`, `Comic`, `Convolve`,
  `CrossProcess`, `Crystallize`, `Curves`, `Cyanotype`, `Cycle`,
  `Deskew`, `Despeckle`, `DisplacementMap`, `DistanceMorphology`,
  `DistanceOutline`, `DistanceTransform`, `Distort`, `Drago`,
  `DropShadow`, `EdgeDetect`, `Emboss`, `EmbossDirectional`,
  `EuclideanDistanceTransform`, `Evaluate`, `Exposure`, `Extent`,
  `Feather`, `VoronoiTransform`, `ProximityFill`, `FloodFill`, `Frame`,
  `FreiChen`, `Function`, `Gabor`, `GradientConic`, `GradientRadial`,
  `GravityTranslate`, `Grayscale`, `Hable`, `Halftone`, `HoughCircles`,
  `HoughLines`, `HslRotate`, `HslShift`, `Implode`, `InnerShadow`,
  `Kuwahara`, `Laplacian`, `LaplacianOfGaussian`, `MaxRgb`, `Modulate`,
  `Morphology`, `MorphologyChain`, `MorphologyEdge`, `MotionBlur`,
  `Niblack`, `OtsuThreshold`, `Paint`, `Perspective`, `Pixelate`,
  `Polar`, `PosterizeChannels`, `Prewitt`, `Quantize`, `RadialBlur`,
  `Reinhard`, `ReinhardExtended`, `ReinhardLocal`, `Roberts`, `Roll`,
  `Scharr`, `SelectiveColor`, `Sepia`, `Shade`, `ShadowHighlight`,
  `Sharpen`, `Shave`, `SigmoidalContrast`, `SignedDistanceField`,
  `Sketch`, `SplitTone`, `Spread`, `SrgbTransform`, `Srt`, `Statistic`,
  `Stegano`, `Swirl`, `Temperature`, `TiltShift`, `Tint`, `Toon`,
  `Trim`, `Unsharp`, `Vibrance`, `Vignette`, `VignetteSoft`,
  `Watermark`, `Wave`, `WeightedDistanceTransform`, `ZoomBlur`.
- `#[non_exhaustive]` on the enums `Channel`, `CurveInterpolation`,
  `MorphOp`, `ChamferKind`, `BayerMatrix`, `DiffusionKernel`,
  `ScanOrder`, `DitherMode`, `EdgeKernel`, `EvaluateOp`, `FreiChenMode`,
  `FunctionOp`, `GaborMode`, `HeatmapRamp`, `LogMode`, `Planes`,
  `MaxRgbMode`, `MorphologyOp`, `StructuringElement`, `EdgeOp`,
  `PrewittMagnitude`, `RobertsMagnitude`, `ScharrMagnitude`,
  `SrgbCurve`, `StatisticOp`. Left exhaustive: `Gravity`
  (the fixed 3×3 compass grid), `PolarDirection` and `SrgbDirection`
  (a transform and its inverse), `HueBand` (the six fixed hue bands).
- `#[doc(hidden)]` on the internal `side_channels` module and on the
  float-path helper functions / constants of `deep` (`FloatImage`
  stays documented).
- `VideoStreamParams` gains `new(format, width, height)` but stays
  exhaustive: sibling crates still build it with a struct literal.

## [0.1.4](https://github.com/OxideAV/oxideav-image-filter/compare/v0.1.3...v0.1.4) - 2026-11-06

### Other

- refuse a layout outside layout::ALL before describing its storage
- :StreamParams: every registered filter re-plans through its own factory or refuses
- distortion framework and the -fx family of operations
- DstIn / DstOut / Interpolate partial-alpha rules pinned on magick (37 of 70 matched)
- Lloyd's colour reduction from seed colours, checked against magick
- an -fx expression evaluator over the pinned subset, 46 expressions matching magick
- forward / inverse 2-D DFT as magnitude-phase or real-imaginary pairs, exact round trip
- the seven +noise types with attenuate and a seed, distributions matched to magick
- 4 / 8 connectivity labelling with magick's object list, exact; area-threshold merge to invariants
- clippy needless_range_loop
- barycentric / bilinear / shepards / inverse / voronoi / manhattan, bit-exact against magick
- the general -distort framework — 15 methods, bestfit / viewport, virtual pixels, pixel interpolation, EWA with the resize kernels, measured against magick
- skip the live composite comparison on Windows
- the live composite comparison pins magick 7.1.2 Q16-HDRI
- live magick comparisons only against the reference build (ImageMagick 7.1 Q16-HDRI)
- transpose / transverse, bit-exact against magick; README frame-contract numbers for the deep path (20 300 cells, 17 932 accepted)
- ordered dither: arbitrary threshold maps with per-channel levels, magick's multi-level boundary rule, bit-exact on the built-in maps
- ImageMagick's -compose operator set (70), placement by offset / gravity with channel mask and outside-overlay, checked live against magick
- statistics, compare metrics, moments, perceptual hash, histogram and bounds, fixed black-box against magick's identify / compare / moments output
- ImageMagick's full filter set (31 -filter names) with the expert defines, fixed black-box against magick's impulse response
- deep path: tone mappers in linear light (reinhard/extended/local, drago, hable), the canvas family (canvas/extent/frame/bordered-frame/trim/auto-trim), vignettes, charcoal, shade, canny, radial/zoom blur, directional emboss, prewitt/roberts/scharr, LoG, posterize-channels, chromatic aberration, cyanotype, gradients, drop shadow in binary32
- deep path: curves / selective-colour / split-tone / shadow-highlight / gradient-map / heatmap, the morphology and edge families, kuwahara, bilateral, and the geometry family (affine/srt/perspective/distort/barrel-inverse/polar/implode/swirl/wave/rotate/pixelate/spread) in binary32
- deep path: HSL / tone-curve family (vibrance/temperature/hsl-shift/hsl-rotate/color-balance/srgb-transform/blue-shift/cycle) and the mask makers (adaptive-threshold/niblack/bw-mix/max-rgb) in binary32
- deep path: spatial family (blur/sharpen/unsharp/convolve/motion-blur/statistic/emboss/despeckle/clarity), colour family (modulate/grayscale/sepia/tint/colorize/exposure/color-matrix/channel-mixer/evaluate) and the histogram-driven family (auto-level/auto-gamma/contrast-stretch/linear-stretch/equalize/otsu) in binary32
- deep path: FloatImage + float hop for every 16-bit and float layout; tonal family (level/gamma/negate/threshold/sigmoidal/brightness-contrast/solarize/posterize/clamp/function/cross-process/normalize) in binary32, Ya8 + CMYK native, Level::normalized
- edition 2024, MSRV 1.95

### Added

- `Frame::StreamParams` (oxideav-core 0.1.43) on every registered filter: one wrapper re-runs the filter's own factory for the new input shape, re-declares its ports and emits its own `Frame::StreamParams` on each output port whose shape changes (or follows its input) before the first frame of the new shape; a factory that cannot plan for it (crop window no longer fits, layout not taken, two-input filters whose inputs must agree) makes the event an `Error::Unsupported` that keeps the previous plan. Two-input filters carry the frames held on unchanged ports into the new plan. `tests/stream_params.rs` + a registry-wide sweep in `tests/registry_truth.rs` (447 re-planned cells, 77 typed refusals)
- resize (#10): ImageMagick's full `-filter` set as `Interpolation::Filter(ResampleFilter)` — Point, Box, Triangle, Hermite, Quadratic, Cubic/Spline, Catrom, Mitchell, CubicSpline, Lagrange, Hann, Hamming, Blackman, Welch, Parzen, Bohman, Bartlett, Kaiser, Cosine, Sinc/SincFast, Lanczos/LanczosSharp/Lanczos2/Lanczos2Sharp/LanczosRadius, Gaussian, Robidoux, RobidouxSharp, Jinc — with `FilterOptions` (`blur`, `support`, `lobes`, `window`, `sigma`, `b`/`c`, `kaiser_beta`) and the `magick` shrink/edge rule; every kernel fixed black-box against `magick` 7.1.2's impulse response (`tests/fixtures/magick_impulse.txt`, within 2e-5) and `rose:` at 8/16 bits ≥ 45 dB; the `resize` factory takes the ImageMagick names and defines
- distort framework (#11), `distort_image`: `DistortImage` with `DistortMethod` Affine (1 / 2 / n control points), AffineProjection, SRT (1–7 args), Perspective (least squares), PerspectiveProjection, BilinearForward (`Bilinear`), BilinearReverse, Polynomial (orders 1–5, 1.5), Arc, Polar, DePolar, Barrel, BarrelInverse, Shepards; `+distort` bestfit and viewports; 14 `VirtualPixel` methods; 9 `PixelInterpolate` methods; EWA resampling with any resize filter (Robidoux default); the beyond-horizon matte colour. Conventions measured on `magick` 7.1.2 (coordinate-encoding pictures recover its inverse maps); `tests/magick_distort.rs`: 24 method cases ≥ 45 dB with point sampling (most ≥ 100 dB), all interpolation and virtual-pixel methods ≥ 58 dB, EWA 55–73 dB (35 dB floor; a horizon-crossing perspective 36 dB); `distort-image` factory
- composite (#9): DstIn / DstOut store the straight destination colour (black where transparent) and Interpolate runs its curve on the premultiplied colours and on the alphas — pinned on `magick`, now bit-exact; 37 of 70 operators matched
- `Kmeans` (#12 `-kmeans`): Lloyd's colour reduction from `kmeans:seed-colors` (or a luma-quantile seeding of this crate's own), iteration limit and tolerance; exact against `magick` from three seeds on `rose:`, ≤ 1 % of pixels in another cluster from four
- `Fx` (#12 `-fx`): an expression evaluator — numbers and constants, `u` / `p` / channels / `i j w h` / `intensity`, `p[dx,dy]` and `p{x,y}` reads with channel suffixes, arithmetic with `%` and right-associative `^`, comparisons, `&& || !`, `?:`, 28 functions; 46 expressions agree with `magick -fx` to 1e-4 relative (most to float rounding)
- `fourier` (#12 `-fft` / `-ift`): magnitude / phase or real / imaginary pairs per channel with the zero frequency centred, exact inverse (radix-2 or direct DFT); conventions documented, not pinned (the validation host's `magick` lacks its FFT delegate)
- `AddNoise` (#12 `+noise`): Uniform, Gaussian, Multiplicative, Impulse, Laplacian, Poisson, Random with `-attenuate` and a seed (SplitMix64); distributions measured on `magick` and matched in mean and standard deviation (within 3 %) at three levels and three attenuations
- connected components (#12 `-connected-components`): `connected_components` (4 / 8 connectivity, labels + objects with id / bbox / centroid / area / mean colour) and the `ConnectedComponents` mean-colour filter; labels and object lists match `magick` exactly on a posterised `rose:` (108 / 59 objects); the area-threshold merge keeps magick's invariants but not always its choice of absorbing neighbour
- `SparseColor` (#12 `-sparse-color`): Barycentric, Bilinear, Shepards, Inverse, Voronoi, Manhattan with magick's measured conventions (index coordinates, squared distance floored at 1, powers 2 / 1); bit-exact against `magick` on 1-, 2- and 5-point sets
- `Transpose` / `Transverse` (#12 `-transpose` / `-transverse`), bit-exact against `magick` (`tests/magick_ops.rs`); `transpose` / `transverse` factories
- ordered dither (#15): `OrderedDither` against any `ThresholdMap` (cell indices + divisor) with per-channel level counts (`map,L` / `map,R,G,B[,A]`, `OrderedDither::parse`); built-in `threshold`, `checks`, `o2x2`, `o4x4` (Bayer recurrence of the staged dithering doc); the multi-level boundary rule measured on `magick` and bit-exact on a ramp and `rose:` at 2/3/6 levels (`tests/magick_ordered_dither.rs`); `ordered-dither` factory
- composite (#9): `CompositeOp` widened to ImageMagick's `-compose` set (70 operators incl. the Porter–Duff src/dst forms, Minus/Divide, the lighting blends, Mathematics/Blend/Dissolve with `compose:args`, channel copies, ChangeMask, Bumpmap, Threshold, Displace/Distort/Blur maps, Hue/Saturate/Luminize/Colorize) with `name` / `from_name` aliases; `Composite::compose` places an overlay of any size by offset (negative allowed) and gravity, with a `ChannelMask` and `compose:outside-overlay`; float path; every `composite-<op>` factory registered (takes `args`). `tests/magick_composite.rs` runs all operators live against `magick` on partial-alpha pictures and holds 45 dB on the 34 matched ones + 4 placements; the unmatched rest are listed in the module docs
- measurement API (#13), `measure`: `statistics` (per-channel + overall min / max / mean / median / sample std-dev / excess kurtosis / skewness / entropy, `identify -verbose` definitions), `total_ink_density`, `compare` with `CompareMetric` AE / MAE / MEPP / MSE / NCC / PAE / PSNR / RMSE / SSIM / DSSIM / Fuzz / PHASH (per-channel figures + peak), `difference_image`, `similarity_search`, `moments` (centroid, inertia ellipse, Hu I1–I8 per channel and pooled, `identify -moments` conventions), `perceptual_hash` (xyY + HSB recipe, approximate), `histogram` / `unique_colors`, `trim_bounds`; every layout through the float hop; `tests/magick_measure.rs` holds the live comparison against `magick` on `rose:` (statistics, nine metrics, moments, `%k`, `%@`)
- deep path (#8): `deep::FloatImage` and the float hop — a filter that takes the packed float layouts (`GrayF32Le` / `RgbF32Le` / `RgbaF32Le`) natively now takes every 16-bit and float layout (`Rgb48Le`, `Rgba64Le`, `Gray16Le`, `Ya16Le`, the 10/12/14/16-bit planar YUV(A) and GBR(A) families, planar float) through `oxideav-pixfmt`, filtered in binary32 with no intermediate quantisation; `layout::FLOAT` / `*_DEEP` / `TONAL` sets
- deep path on the tonal family: `Level`, `Gamma`, `Negate`, `Threshold`, `SigmoidalContrast`, `BrightnessContrast`, `Solarize`, `Posterize`, `Clamp`, `Function`, `CrossProcess`, `Normalize`; the same family takes `Ya8` and `Cmyk` / `CmykInverted` natively (every ink a tone channel)
- deep path on the spatial family: `Blur`, `Sharpen`, `Unsharp`, `Convolve`, `MotionBlur`, `Statistic`, `Emboss`, `Despeckle`, `Clarity`; the colour family: `Modulate`, `Grayscale` (float input → `GrayF32Le` output when collapsing), `Sepia`, `Tint`, `Colorize`, `Exposure`, `ColorMatrix`, `ChannelMixer`, `Evaluate`; the statistics-driven family on a 65 536-bin histogram of the float tone: `AutoLevel`, `AutoGamma`, `ContrastStretch`, `LinearStretch`, `Equalize`, `OtsuThreshold` (float input → `GrayF32Le`)
- deep path on the HSL / tone-curve family: `Vibrance`, `Temperature`, `HslShift`, `HslRotate`, `ColorBalance`, `SrgbTransform`, `BlueShift`, `Cycle`; the mask makers `AdaptiveThreshold`, `Niblack`, `BwMix`, `MaxRgb` (float input → `GrayF32Le`)
- deep path on the curve / selective family: `Curves` (4 096-sample tables, linearly interpolated), `SelectiveColor`, `SplitTone`, `ShadowHighlight`, `GradientMap`, `Heatmap` (float input → float RGB(A) output); the morphology family: `Morphology`, `MorphologyChain`, `MorphologyEdge`; the edge family: `Edge`, `EdgeDetect`, `Laplacian` (float input → `GrayF32Le`); `Kuwahara`, `BilateralBlur` (range sigma stays in 8-bit units); the geometry family: `Affine`, `Srt`, `Perspective`, `Distort`, `BarrelInverse`, `Polar`, `Implode`, `Swirl`, `Wave`, `Rotate` by any angle, `Pixelate`, `Spread`
- deep path on the tone mappers in linear light (`Reinhard`, `ReinhardExtended`, `ReinhardLocal`, `Drago`, `Hable`), the canvas family (`Canvas`, `Extent`, `Frame`, `BorderedFrame`, `Trim`, `AutoTrim`), `Vignette`, `VignetteSoft`, `Charcoal`, `Shade`, `Canny`, `RadialBlur`, `ZoomBlur`, `EmbossDirectional`, `Prewitt`, `Roberts`, `Scharr`, `LaplacianOfGaussian`, `PosterizeChannels`, `ChromaticAberration`, `Cyanotype`, `GradientConic`, `GradientRadial`, `DropShadow`
- `deep::srgb_decode` / `srgb_encode` / `linear_rgb` / `store_linear_rgb`
- `deep::FloatImage::bilinear_into` / `filled_like`, `deep::background`
- `deep::histogram` / `clip_range` / `channel_iter` / `convolve_separable` / `convolve_2d` / `neighbourhood` helpers for float kernels
- `Level::normalized(black, white, gamma)`: endpoints in normalised units, outside `[0, 1]` or reversed; a float picture keeps the out-of-range result
- `tests/deep_parity.rs`: every filter with a float path agrees on a widened 16-bit / float picture with its 8-bit result to within one 8-bit code; a 16-bit level → gamma chain does not band

### Changed

- a layout outside `layout::ALL` (the RGB565 / RGB555 / padded-RGB family) is refused before any storage lookup — building a filter on one used to trip a debug assertion in the released pixel-format crate
- `crop` factory refuses a window that does not fit a declared (non-zero) input extent, instead of failing on every frame
- the separable kernel driver (Lanczos / Mitchell / BSpline and the new filters) now drops taps outside the picture and renormalises instead of folding them onto the edge sample — `magick`'s edge rule, measured on an impulse at pixel 0
- `Interpolation` and `CompositeOp` are `#[non_exhaustive]`; `Composite` is a `#[non_exhaustive]` record with builders; In / Out / Atop / Xor now store magick's premultiplied colour

### Other

- the live `magick` comparisons run only against the reference build (ImageMagick 7.1 Q16-HDRI); other builds (the Windows runner's) clamp between steps and are skipped
- edition 2024, MSRV 1.95
- grey sources without alpha hop to the grey target first (a replicated grey through a colour filter would tint its channels)

## [0.1.3](https://github.com/OxideAV/oxideav-image-filter/compare/v0.1.2...v0.1.3) - 2026-10-21

### Added

- feature-transform r358: ProximityFill — exact nearest-seed value propagation (Voronoi region fill)
- feature-transform r358: VoronoiTransform — exact nearest-feature (argmin) transform
- add EDT-driven soft edge feathering filter (r303)

### Other

- pixel layouts and the frame contract — routes, side-channel ruling, who takes what, proof
- filters + registry targets with the fleet's daily Fuzz workflow; three findings fixed
- pointwise palette route for Pal8 and the packed-RGB hop through oxideav-pixfmt
- output ports labelled by the filter's own declaration; every factory name enumerable and proved against its port
- rustfmt reflow of the 10-bit ringing assertion
- depth-aware f32 pipeline on every byte-addressable layout; chroma on its own grid; Pal8 nearest-only
- flip / flop / crop / roll / quarter-turn rotate on every byte-addressable layout; YuvJ* on the classic per-plane filters
- frame contract: every filter runs behind a layout gate, frame validation and side-channel carriage (core 0.1.40)
- README examples use the current registry API
- doc(hidden) the internal test-support surface
- document Lanczos / Mitchell / B-spline resize kernels
- deterministic randomised stress sweep across formats/kernels/dims
- kernel-correctness contracts (separability, symmetry, DC)
- fix Area OOB at extreme downscale + harden geometry matrix
- wire Lanczos/Mitchell/B-spline into the pipeline JSON factory
- add Lanczos windowed-sinc + Mitchell-Netravali cubic family
- add CI / crates.io / docs.rs / MIT-license badges
- measured-behaviour + YUV coverage for Bicubic/Area resampling
- Resize gains Bicubic (Catmull-Rom) + Area resampling kernels
- README r369: document the exact-Euclidean morphology family
- distance-morphology r369: exact-Euclidean opening + closing
- distance-morphology r369: DistanceOutline — exact-Euclidean boundary band
- distance-morphology r369: exact-Euclidean dilate / erode
- factor exact squared-Euclidean transform into shared edt_squared_2d driver
- drago r352: full §4 fidelity — Ld_max (cd/m²) param + §4.1 exposure-independent log-average pre-scaling
- add Bayer 16×16 ordered-dither matrix (BayerMatrix::M16)
- list WeightedDistanceTransform in the lib.rs round-additions doc
- add WeightedDistanceTransform (generalised continuous-seed DT)
- add SrgbTransform — sRGB / power-law transfer-function transform
- add §1 step 3 saturation exponent s to tone-mapping re-colour
- refresh to current status, drop per-round changelog cruft
- add serpentine scan order to error-diffusion dither (§1.3)
- image-filter r288: SignedDistanceField (exact signed Euclidean DT)
- r277 — ClampedCubic + NotAKnotCubic (§4.2 alternative spline boundaries) for Curves
- r270 — MonotoneCubicBox (Fritsch-Carlson §2.2 box-region) for Curves
- add Cardinal tension-parameterised spline to CurveInterpolation
- drop release-plz.toml — use release-plz defaults across the workspace
- r248 — ReinhardLocal (Reinhard 2002 §3 / dodging-and-burning local TMO)
- r237 — ReinhardExtended (Reinhard 2002 §3.1 / unkeyed white-clamping)
- r231 — ChordalCatmullRom (Yuksel 2011 / Barry-Goldman, α = 1) for Curves
- r226 — CentripetalCatmullRom (Yuksel 2011 / Barry-Goldman) for Curves
- r220 — DistanceTransform gains ChamferKind kernel selector (5-7-11 / L1 / L∞)
- r215 — NaturalCubic interpolation (de Boor 1978 / Thomas 1949) for Curves
- r209 — EuclideanDistanceTransform (Felzenszwalb–Huttenlocher exact-Euclidean DT) + parameter-name hygiene scrub
- r205 — Niblack (1986) adaptive local-statistics threshold

### Added

- r478: **the core 0.1.40 frame contract.** Every filter now runs
  behind one wrapper (`PixelFilter` → blanket `ImageFilter`,
  `TwoInputPixelFilter` → blanket `TwoInputImageFilter`) that (1) gates
  the layout against the filter's declared `accepted_formats()` with a
  typed `Error::Unsupported` naming the layout, (2) validates the frame
  (plane count, stride ≥ row, `stride × rows` bytes, non-empty extent)
  with a typed `Error::InvalidData`, (3) strips every side-channel
  record (`side_channels::image_only`) so no filter body ever reads a
  metadata-blobs / palette-alpha / colour-signal / layer / significant-
  bits record as pixels — the `resize.rs:214` panic reported by the
  r477 `convert` seat is gone — and (4) re-attaches the records under a
  single ruling (`side_channels::carry`): blobs and layer identity
  always, palette records onto `Pal8` outputs only, colour signal within
  the same carriage, significant bits onto an unchanged layout.
  `ImageFilter::accepted_pixel_formats()` / `output_pixel_format()`
  expose the declarations (provided methods; additive).
- `PixelFilter::is_pointwise()` + the **palette route**: a pointwise
  filter that takes `Rgba` takes `Pal8` by recolouring the palette as a
  one-row `Rgba` picture (alpha from the palette-alpha record) and
  leaving the index plane untouched. 36 filters declare pointwise
  (negate, gamma, levels, curves, the colour grades, the tone curves,
  the global tone mappers without a log-average pre-pass, …); the
  matrix proves each one against its own 1×1 result pixel by pixel and
  palette entry by palette entry.
- **The packed-RGB hop** (`oxideav-pixfmt`, new dependency): a filter
  whose native paths are packed 8-bit takes every other 8-bit layout
  pixfmt converts — planar / semi-planar YUV(A) at either range (the
  frame's colour signal honoured), `Bgr24` / `Bgra` / `Argb` / `Abgr`,
  `Ya8`, `Yuyv422` / `Uyvy422`, `Cmyk`, bit-packed mono, `Pal8` for a
  non-pointwise filter — by converting to the first of `Rgba` / `Rgb24`
  / `Gray8` it takes, filtering, and converting back when it keeps that
  layout; a layout-changing filter or a `Pal8` source leaves the output
  in the hop layout and the registry label says so. Deep layouts
  (10/12/14/16-bit words, float) never take the hop: they are refused
  with a typed error rather than narrowed. Packed 4:2:2 / 4:1:1 need
  the widths pixfmt needs (even / ×4) on both legs; otherwise a typed
  `InvalidData`.
- `layout` module: named layout sets (`PACKED_8BIT`, `PACKED_RGB`,
  `LEGACY`, `CLASSIC`, `BYTE_ADDRESSABLE`, `ALL`), `SampleKind` /
  `sample_kind()`, core-derived `PlaneGeometry`, `validate_frame()`.
- **Geometry on every byte-addressable layout.** `Flip`, `Flop`, `Crop`
  (and `Shave`), `Roll` and quarter-turn `Rotate` take all 66
  byte-addressable layouts natively — 10/12/14/16-bit words move as
  words, `Pal8` indices move with their palette and palette-alpha
  records riding along, `Nv12` chroma pairs move as pairs, `Yuva*`
  alpha planes move at picture resolution, 4:4:0 / 4:1:1 / 4:2:2 chroma
  on their own grids. The shared plane helpers derive extent and
  bytes-per-position from `PixelFormat` itself. Arbitrary-angle
  `Rotate` keeps the classic 8-bit layouts (it fills corners with an
  8-bit colour).
- **`Resize` on every byte-addressable layout, depth-aware.** Each
  plane is unpacked to `f32` by its storage (`u8` / little-endian
  16-bit word / binary32), resampled on its own grid (a 4:2:0 chroma
  plane goes `ceil(W/2) × ceil(H/2)` → `ceil(W'/2) × ceil(H'/2)`; 4:2:2,
  4:4:0 and 4:1:1 likewise; `Nv12` pairs and packed deep pixels per
  component) and quantised back to the plane's own full scale — 255,
  `2^bits − 1` for 10/12/14/16-bit words, no clamp for float. The old
  `clamp(0.0, 255.0)` narrowing is gone from every kernel. `Pal8` keeps
  its indices (and table) under `Interpolation::Nearest`; the
  interpolating kernels declare `layout::BYTE_ADDRESSABLE_SAMPLED` and
  take `Pal8` through the packed-RGB hop, emitting `Rgba`.
- **`YuvJ420P` / `YuvJ422P` / `YuvJ444P`** are taken by every filter
  that takes the limited-range trio (identical storage; the range is
  the label's): 64 filters widened.
- **Registry truthfulness.** The one- and two-input adapters label
  their output port with the filter's own `output_pixel_format()`
  declaration, so a factory can no longer mirror the input port for a
  filter that collapses to `Gray8` or widens grey to RGB.
  `registry::registered_names()` (`#[doc(hidden)]`) enumerates every
  factory name; `tests/registry_truth.rs` builds all 242 names on
  seven probe layouts, pushes a record-carrying picture and checks the
  emitted planes against the declared port (format and extent; the
  content-dependent extents of `trim` / `auto-trim` / `deskew` are
  checked for plane consistency).
- **Fuzz sub-crate** (`fuzz/`, daily `Fuzz` workflow): `filters` drives
  every catalogued filter over an arbitrary layout, extent, plane shape
  (short / over-long / padded / thin / missing / extra) and side-channel
  run (blobs well-formed or raw, palette, alpha table, significant
  bits, colour signal, layer identity, zero-stride records), asserting
  the call returns and an `Ok` output carries the input's blobs with
  the declared plane count; `registry` builds every factory name with
  arbitrary JSON on an arbitrary port and pushes arbitrary frames on
  every port.
- Filter × layout matrix (`tests/layout_matrix.rs`): every filter type
  (139 single-input entries, 8 two-input) over all 70 `PixelFormat`
  layouts on a picture carrying all six side-channel records, at an
  even and an odd size — declared → `Ok` with the declared output
  geometry, undeclared → typed refusal, never a panic. A `catalog`
  module (`#[doc(hidden)]`) holds one instance of every filter for the
  matrix and the fuzz target.

### Fixed

- `Rotate` by 90° / 270° re-grids chroma for layouts whose subsampling
  is not symmetric (4:2:2, 4:4:0, 4:1:1): the turned chroma plane was
  emitted at the *source* grid's transposed size, not the rotated
  picture's `ceil(H/sx) × ceil(W/sy)`.
- `Crop` (and `Shave`) emit chroma planes exactly on the cropped
  picture's grid (`ceil(w/sx) × ceil(h/sy)` from `floor(x/sx)`,
  `floor(y/sy)`) instead of rounding the rectangle outward, which
  produced a chroma plane one sample wider / taller than the format's
  own geometry for odd origins.
- Edge / threshold / Hough / sketch / shade / `BwMix` / `MaxRgb` /
  `ChannelExtract` declare their `Gray8` output, `Heatmap` /
  `Cyanotype` / `GradientMap` their packed-RGB widening of grey input,
  `ChannelExtract` its per-channel layouts.
- `Clut` with a single-entry CLUT clamped its lookup index to `1` and
  read past the one-entry table (fuzz finding, first minute).
- `MorphologyEdge` (edge-in / edge-out / edge-magnitude) sized its
  subtraction from a clone of the input plane, so a padded stride or
  trailing bytes on the input read past the tight morph results (fuzz
  finding); the output planes are now built from the picture geometry.
- `ReinhardLocal` took an unbounded scale count (`levels` / `scales`),
  and each scale's Gaussian radius grew geometrically with no bound:
  a 3×12 picture with `levels = 60` asked for a kernel of ~10¹² taps
  (fuzz finding, out-of-memory). Scales are capped at 16 and a kernel
  radius never exceeds the picture extent (beyond it every tap is the
  edge sample).
- Ordered (Bayer) dither on a tightly-strided `Rgb24` / `Rgba` picture
  sliced one byte past the last row for every channel but the first —
  an index panic through the `dither-bayer` / `ordered-dither`
  factories. Found by the registry truthfulness test.
- `Grayscale` and `Shade` declare their mode-dependent output layout
  (`with_output_gray8` / `with_color`).
- A 0×0 picture, a missing plane or a short plane is a typed
  `Error::InvalidData` from every filter (several filters used to pass
  an empty picture through; a short plane could index out of bounds).

### Changed

- Marked internal test-support surface `#[doc(hidden)]`
  (`hald_clut::build_identity_hald` and the crate-root
  `__oxideav_entry` re-export) so semver tooling tracks only the
  stable filter API; no behavioural change.

### Added

- r403: `Resize` gains the standard windowed-sinc and parametric-cubic
  reconstruction kernels via a new general **separable weighted-tap
  driver** that scales its kernel by the shrink ratio on downscale (so
  the reconstruction filter doubles as the anti-alias low-pass —
  alias-free below 0.5× the way `Area` is) and renormalises the
  per-output weights so flat input reproduces exactly even against a
  clamped border. `Interpolation::Lanczos { a }` is the windowed sinc
  `L(x) = sinc(x)·sinc(x/a)` on `|x| < a` (`a` clamped `1..=8`; `a = 3`
  the sharper default) — `L(0) = 1`, `L(k) = 0` at non-zero integers, so
  it interpolates the samples and reproduces the input exactly at 1:1.
  `Interpolation::Mitchell` is the balanced Mitchell–Netravali cubic
  `BC(1/3, 1/3)` and `Interpolation::BSpline` the everywhere-non-negative
  cubic B-spline `BC(1, 0)` (never rings/overshoots; the softest cubic,
  `k(0) = 2/3`); both share the piecewise cubic derived from first
  principles (`C¹` at `|x| = 1, 2`, partition of unity). All three
  derived clean-room from textbook DSP (windowed-sinc + the two-parameter
  cubic-convolution family). Verified by analytic-property tests
  (sinc/Lanczos cardinal property + even symmetry, B-spline
  non-negativity, per-family partition-of-unity), 1:1 exact
  reproduction, flat-reproduction across all four new kernels,
  downscale-anti-alias vs nearest, upscale-sharper-than-B-spline,
  B-spline monotone-no-ringing vs Lanczos-rings-the-step, YUV 4:2:0
  per-plane subsampling, RGB channel independence, and `a`-clamp
  no-panic hardening. Pipeline JSON `"interpolation"` accepts `lanczos`
  (3-lobe default) / `lanczos2` / `lanczos3` (and `lanczos-2` /
  `lanczos-3`), `mitchell` (alias `mitchell-netravali`), and `b-spline`
  (aliases `bspline`, `cubic-b-spline`); factory-alias coverage extended
  to all of them.

### Fixed

- r403: `Interpolation::Area` read one source pixel past the end of a
  plane at extreme downscale (e.g. 64→1). The last-covered-pixel index
  was computed as `(hi − 1e-6).floor()`, but near a large integer `hi`
  the `1e-6` epsilon falls below the single-precision ulp so the
  subtraction is a no-op and the index landed on `extent` instead of
  `extent − 1`. Replaced with the exact `ceil(hi) − 1`
  (`footprint` already clamps `hi ≤ extent`, so this is always
  in-bounds). Caught by the new whole-kernel-matrix extreme-downscale
  geometry test.

### Changed

- r403: hardened `Resize` geometry across the full kernel matrix
  (Nearest / Bilinear / Bicubic / Area / Lanczos / Mitchell / BSpline)
  with 1×1-source, single-row / single-column, extreme downscale-to-1px,
  extreme upscale, and odd/prime-dimension tests — every kernel now has
  no-panic + flat-preservation + correct-output-shape coverage on the
  hostile-geometry edges.

- r403: added `Resize` kernel-correctness contract tests — separability
  (a source varying only along one axis stays constant along the other
  after the two-pass resample, proving the passes are axis-independent),
  mirror-symmetry preservation (a symmetric input stays symmetric under
  every kernel up and down, confirming the half-pixel-centred sampling
  has no left/right phase bias), and DC/mean preservation within
  tolerance for the low-pass (anti-aliasing) kernels on downscale.

- r403: added a deterministic randomised `Resize` stress sweep — a small
  in-crate LCG (no external dependency) drives 600 resamples over every
  supported pixel format (Gray8 / Rgb24 / Rgba / Yuv420P / Yuv422P /
  Yuv444P), every kernel, and a wide spread of source/target dimensions
  (including 1-px axes and up/down flips), asserting no panic / no OOB /
  correct output shape and plane count.

- r380: `Resize` gains two reconstruction kernels.
  `Interpolation::Bicubic` is a separable 4-tap cubic convolution using
  the uniform Catmull-Rom cubic of
  `docs/image/filter/curve-interpolation.md` §3.1
  (`m_i = (p_{i+1} − p_{i−1}) / 2`); the four tap weights are derived
  from the §3.1 segment matrix and form a partition of unity so flat
  input reproduces exactly. Border taps clamp to the nearest in-bounds
  sample. `Interpolation::Area` is coverage-weighted area-average ("box")
  resampling — each output pixel is the mean of the source pixels its
  footprint `[k·scale, (k+1)·scale)` spans, with fractional end weights
  so non-integer ratios are exact; separable two-pass, alias-free on
  downscale, degenerating to nearest on upscale. Pipeline JSON
  `"interpolation"` accepts `bicubic` (aliases `cubic`, `catmull-rom`)
  and `area` (aliases `box`, `average`). Verified by
  partition-of-unity, flat-reproduction, monotone-ramp,
  block-mean-downscale, fractional-coverage, and per-channel-independence
  tests, plus factory-alias coverage. Clean-room from §3.1.

- r369: `DistanceMorphology` gains exact-Euclidean **opening**
  (`MorphOp::Open` = `δ_r(ε_r(·))`, clears foreground specks) and
  **closing** (`MorphOp::Close` = `ε_r(δ_r(·))`, fills background holes),
  composed from the dilate/erode primitives on the intermediate binary
  mask. Verified by speck-removal, hole-fill, and opening-idempotence
  (`γ(γ(X)) = γ(X)`) tests. `open(r)` / `close(r)` constructors; factory
  aliases `distance-open`, `euclidean-open`, `distance-close`,
  `euclidean-close` (and `op: "open"` / `"close"` overrides). Clean-room
  from `docs/image/filter/distance-transform.md` §1 + §2.4.

- r369: `DistanceOutline` — exact-Euclidean boundary band (outline /
  stroke). Paints `{ p : −inner ≤ s(p) ≤ outer }` where `s` is the
  signed Euclidean distance to the shape contour (`+D_FG` outside,
  `−D_BG` inside): `inner = 0` a purely-outer stroke, `outer = 0` a
  purely-inner one, equal radii a centred stroke. Exactly the set
  difference `dilate(outer) − erode(inner)` (cross-checked in a test);
  two exact §2.4 transforms, `sqrt`-free. Knobs `inner`, `outer`,
  `threshold`, `invert`, `fg_value`; a `width` factory convenience for
  centred strokes. Gray8-only in/out. Factory aliases:
  `distance-outline`, `euclidean-outline`, `distance-stroke`. Clean-room
  from `docs/image/filter/distance-transform.md` §1 + §2.4.

- r369: `DistanceMorphology` — exact-Euclidean binary morphology
  (dilate / erode). A disc dilation of radius `r` grows the foreground
  by every pixel whose nearest-feature distance is `≤ r`
  (`D_FG(p) ≤ r²`); erosion is the dual `D_BG(p) > r²` (dilation of the
  complement). One exact §2.4 squared-Euclidean transform plus an `r²`
  threshold, so the structuring element is a true Euclidean circle —
  not the octagon a 3×3-iteration produces — and the test is `sqrt`-free
  and exact for integer `r`. Validated against a brute-force
  every-pixel oracle (single-seed disc + random masks). Knobs `radius`,
  `threshold`, `invert`, `fg_value`; Gray8-only in/out. Factory aliases:
  `distance-dilate`, `euclidean-dilate`, `distance-erode`,
  `euclidean-erode` (with an `op` JSON override). Clean-room from
  `docs/image/filter/distance-transform.md` §1 + §2.4.

- r369: shared `edt_squared_2d` driver — the exact 2-D squared-Euclidean
  distance transform of `docs/image/filter/distance-transform.md` §2.4
  factored into one `pub(crate)` helper. `EuclideanDistanceTransform`'s
  `apply` now calls it instead of re-inlining the two separable passes;
  output is bit-identical (the brute-force oracle tests are unchanged).
  Unblocks the exact-Euclidean morphology filters below sharing one
  transcribed driver.

- r358: `ProximityFill` — exact nearest-seed value propagation (Voronoi
  region fill). Paints every pixel with the source intensity of its
  nearest feature site, built on the same exact `feature_transform_2d`
  as `VoronoiTransform`. The standard nearest-neighbour region-grow /
  sparse-inpainting primitive: extend a handful of known samples to
  fill the whole frame, exact over an arbitrary seed set (not the
  local-window approximation of `Crystallize`). No seeds → verbatim
  input copy. Knobs `threshold` / `invert`; Gray8-only in/out. Factory
  aliases: `proximity-fill`, `voronoi-fill`, `nearest-fill`. Clean-room
  from `docs/image/filter/distance-transform.md` §1 + §2.

- r358: `VoronoiTransform` — exact nearest-feature (Voronoi) transform.
  Labels every pixel with the coordinate of its closest foreground site,
  the `argmin` counterpart to the distance the
  `EuclideanDistanceTransform` already computes. The §2.3
  lower-envelope march of `docs/image/filter/distance-transform.md`
  already tracks `v[k]` (the sample whose parabola is lowest), so a new
  `dt_1d_arg` argmin variant of the 1-D driver carries that index
  through both separable passes, yielding the exact nearest feature in
  `O(d · N)` total time. The output renders a deterministic per-cell
  hash of the nearest seed so adjacent Voronoi cells get distinct, flat
  grey levels (cracked-glass mosaic). Knobs `threshold` / `invert`;
  Gray8-only in/out. Factory aliases: `voronoi`, `voronoi-transform`,
  `nearest-feature`. Clean-room from
  `docs/image/filter/distance-transform.md` §1 (generalised DT) + §2
  (Felzenszwalb–Huttenlocher exact-Euclidean transform).

- r352: drive the `Drago` adaptive-logarithmic tone mapper to full
  `docs/image/filter/tone-mapping-operators.md` §4 fidelity.
  - **§4.2 `Ld_max` parameterisation** — new `Drago::ld_max` field +
    `with_ld_max` builder exposing the doc's target maximum display
    luminance in cd/m². The §4.2 leading factor becomes
    `Ld_max · 0.01 / log10(Lwmax + 1)`; the params-table default `100`
    keeps `Ld_max · 0.01 == 1.0`, so existing default output is
    byte-identical while a caller can now dim/brighten by the cd/m²
    target independently of the auxiliary `display_scale` multiplier.
  - **§4.1 exposure-independent pre-scaling** — new `Drago::key` field +
    `with_key` (explicit log-average key) and `with_auto_key` (use the
    image's own §1.1 log-average luminance) builders. Dividing scene
    luminance by the log-average key before the curve makes the mapping
    invariant to a global exposure change (verified by a two-exposure
    mean-absolute-difference test). Chroma re-modulation divides by the
    **original** (un-prescaled) luminance per §1 step 3, so the key only
    reshapes the tone curve.
  - Registry factory `drago` / `tonemap-drago` now accepts
    `{"ld_max": <cd/m²>}`, `{"key": <v>}`, `{"auto_key": true}`, and the
    string alias `{"key": "auto"}`.
  - Drago test coverage `6 → 12`; one new registry factory test.

- r333: add the Bayer `16×16` ordered-dither matrix (`BayerMatrix::M16`) —
  one more turn of the `M_2n = 4·M_n + M_2[hi, lo]` recurrence past the
  existing `8×8` map (`docs/image/filter/dithering-kernels.md` §2). Its
  256-entry threshold map (a full permutation of `0..=255`) is the finest
  dispersed-dot ordered dither, showing the least cross-hatch texture on
  smooth gradients. Wired into the `dither-bayer` / `ordered-dither`
  factory via `{"matrix": 16}` and the `kernel` string aliases
  `bayer16` / `bayer-16` / `ordered16`.

- r329: add `WeightedDistanceTransform` — the **continuous-seed** form of
  the generalised distance transform `D_f(p) = min_q(‖p − q‖² + f(q))`
  named in `docs/image/filter/distance-transform.md` §1 ("the generalized
  form (arbitrary `f`) is what makes the algorithm reusable beyond binary
  masks"). Unlike `EuclideanDistanceTransform`, which seeds the
  Felzenszwalb–Huttenlocher driver with a binary mask (`f(q) ∈ {0, +∞}`),
  this filter seeds every pixel with a finite cost
  `f(q) = (weight · c(q))²` derived from its own intensity, so the output
  field is a smooth blend of squared-Euclidean travel distance and per-
  pixel "faintness" cost (cost-weighted feature maps, intensity-aware
  feathering, grey-weighted morphology). Reuses the exact `dt_1d`
  lower-envelope driver of `EuclideanDistanceTransform` (§2) so the whole
  filter stays `O(d · N)` for an exact generalised result; `weight = 0`
  yields an all-black field (every pixel a free seed) and a large `weight`
  recovers the binary transform. Knobs `weight` / `invert` / `scale`;
  Gray8 input only, Gray8 output of the same dimensions. Factory aliases
  `weighted-distance-transform`, `weighted-distance`, `wdt`. Verified
  pixel-exact against a brute-force §1 minimisation oracle.

- r324: add `SrgbTransform` — the documented display transfer function
  (`docs/image/filter/tone-mapping-operators.md` §5.2) exposed as a
  standalone 256-entry LUT primitive that converts between display-encoded
  and linear-light pixel values (so a pipeline can wrap linear-light
  operations — additive light, blur, alpha compositing — in a correct
  round-trip). `SrgbCurve::Srgb` (default) is the IEC 61966-2-1 piecewise
  curve: encode `V = 12.92·Lin` (`Lin ≤ 0.0031308`) /
  `1.055·Lin^(1/2.4) − 0.055`, decode the analytic inverse
  (`Lin = V/12.92` for `V ≤ 0.04045`, else `((V+0.055)/1.055)^2.4`).
  `SrgbCurve::Gamma { .. }` (built via `SrgbCurve::gamma(γ)`) is the §5.2
  pure power-law approximation `V = Lin^(1/γ)` / `Lin = V^γ`.
  `SrgbDirection::Encode` runs the OETF (linear → display);
  `SrgbDirection::Decode` (default) runs the EOTF (display → linear);
  encode∘decode of the same curve is identity within 8-bit rounding (deep
  shadows excepted — the EOTF compresses the bottom of the encoded range
  onto a handful of linear codes, inherent 8-bit shadow precision).
  Endpoints `0`/`255` are fixed points. Gray8 / Rgb24 / Rgba (alpha is
  coverage, not light — passed through unchanged); YUV → `Unsupported`.
  Cost is one LUT build + `O(W·H)`. Registry factories: `srgb-decode` /
  `linearize` / `srgb-to-linear` (decode), `srgb-encode` / `delinearize`
  / `linear-to-srgb` (encode), and `srgb-transform` (decode default;
  `direction` + `curve` + `gamma` JSON keys override). Distinct from the
  existing `Gamma` filter, which applies a display-gamma power curve in
  encoded space rather than the colorimetric sRGB↔linear transfer pair.
- r316: add the §1 step 3 **saturation exponent** `s` to the `Reinhard`
  tone-mapping operator per `docs/image/filter/tone-mapping-operators.md`
  §1 (Conventions, step 3). The doc's general re-colouring form is
  `C_out = (C_in / L_w)^s · L_d`; the prior operator hard-coded the
  `s = 1` special case `C_out = C_in · (L_d / L_w)` (plain
  chroma-preserving re-modulation). The new `saturation: f32` field
  (default `1.0`) + `with_saturation(s)` builder exposes the exponent:
  `0 ≤ s < 1` pulls colours toward neutral grey (chroma compresses along
  with luminance — useful when the tone curve would otherwise leave
  highlights looking unnaturally vivid), `s > 1` boosts chroma. The
  `s = 1` fast path keeps byte-identical output to the previous default.
  Non-finite / negative inputs to `with_saturation` are ignored; `s = 0`
  is accepted (fully desaturated). Registry factory `reinhard` /
  `tonemap-reinhard` accept the JSON key `saturation` (alias `s`).
- r303: add `Feather` — soft edge feathering driven by the exact
  Euclidean distance transform per
  `docs/image/filter/distance-transform.md` §1 (the generalised DT
  `D_f(p) = min_q(‖p − q‖² + f(q))` whose intro names "feathering" as a
  backed use-case) and §2 (Felzenszwalb–Huttenlocher 2012). The inner
  distance `d_in(p)` is the EDT of the inverted mask, and the per-pixel
  coverage ramp is `cov(p) = clamp(d_in(p) / radius, 0, 1)` with
  background fixed at `0`: a boundary pixel maps to `0`, a full `radius`
  inside reaches `1`, and the interior beyond the band saturates at `1`.
  Reuses the same `dt_1d` lower-envelope-of-parabolas driver as
  `EuclideanDistanceTransform` and `SignedDistanceField`, so the whole
  filter is `O(d · N)` for an exact distance field. `Rgba` (alpha is the
  coverage mask, RGB passes through unchanged, output alpha becomes the
  feathered coverage) or `Gray8` (luma is the mask, output is the
  single-plane coverage ramp); other formats return `Unsupported`.
  Knobs: `radius` (feather width in pixels, `0` = hard binary mask),
  `threshold` (foreground cut on the mask channel), `invert` (flip the
  foreground test). Verified pixel-exact against a brute-force inner
  Euclidean distance oracle. Registry factory aliases: `feather`,
  `feather-edge`, `soft-edge`.

- r297: add serpentine (boustrophedon) scan order to `Dither`'s
  error-diffusion path via a new `ScanOrder` enum and `Dither::with_scan`
  builder, per `docs/image/filter/dithering-kernels.md` §1.3. On
  `ScanOrder::Serpentine` even scanlines run left→right and odd scanlines
  run right→left with the stencil mirrored horizontally (every `dx`
  negated), so error still flows into not-yet-quantised neighbours; this
  breaks up the directional "worm"/hysteresis artifacts a pure raster
  scan accumulates, the artifact-suppression order Ulichney recommends.
  The kernel coefficients and divisors are unchanged, the quantiser is
  unchanged (output is still bit-exact 1-bit at `levels = 2`), and the
  conserving kernels still conserve the mean. `ScanOrder::Raster` is the
  default, so pre-existing behaviour is preserved byte-for-byte. Scan
  order has no effect on the feedback-free Bayer ordered-dither mode.
  The registry error-diffusion factories accept `{"scan": "serpentine"}`
  (or the `{"serpentine": true}` boolean shorthand).

- r288: add `SignedDistanceField` — an exact signed distance field
  built as the difference of two exact-Euclidean distance transforms
  per `docs/image/filter/distance-transform.md` §1 (the generalised DT
  `D_f(p) = min_q(‖p − q‖² + f(q))` whose intro names "SDF generation"
  as a use-case) and §2 (Felzenszwalb–Huttenlocher 2012). The field is
  `sdf(p) = d_out(p) − d_in(p)`, where `d_out` is the EDT of the mask
  and `d_in` the EDT of the inverted mask, so foreground pixels carry
  negative distance, background pixels positive, and the zero level-set
  traces the shape boundary. Renders as
  `clamp(midpoint + scale · sdf, 0, 255)` so an on-boundary pixel lands
  at the neutral `midpoint` (default `128`). Reuses the `dt_1d`
  lower-envelope driver of `EuclideanDistanceTransform` (now
  `pub(crate)`), keeping the whole filter `O(d · N)` for an exact
  result. Knobs: `threshold` / `invert` / `scale` / `midpoint`.
  Single-plane `Gray8` in / out. Factory aliases:
  `signed-distance-field`, `signed-distance`, `sdf`. Validated against
  a brute-force quadratic signed-field oracle on random / solid-block
  masks, plus sign-convention, midpoint-bias, scale, invert, and
  degenerate all-FG / all-BG saturation tests.
- r277: extend `CurveInterpolation` with the two §4.2-alternative
  boundary conditions of the `C²` tridiagonal cubic-spline family per
  `docs/image/filter/curve-interpolation.md` §4.2 (the natural spline's
  doc-flagged alternatives; de Boor 1978, Thomas 1949):
  `ClampedCubic { start_slope_q8, end_slope_q8 }` prescribes the **end
  first derivatives** — differentiating the §4.4 segment polynomial and
  imposing `P'(x_0) = s₀` / `P'(x_{n−1}) = s₁` yields the boundary rows
  `2h_0·M_0 + h_0·M_1 = 6(Δ_0 − s₀)` and `h_{n−2}·M_{n−2} +
  2h_{n−2}·M_{n−1} = 6(s₁ − Δ_{n−2})`, keeping the full `n × n` system
  tridiagonal + diagonally dominant for the §4.3 Thomas sweep (slopes
  are signed Q8.8 fixed point, `slope = q / 256`, so the enum stays
  `Copy + Eq`; identity knots with both slopes at `1.0` solve to
  `M ≡ 0`, the exact identity). `NotAKnotCubic` forces the **third
  derivative continuous** across the first / last interior knot —
  `P'''` on segment `i` is the constant `(M_{i+1} − M_i)/h_i`, so
  `M_0` / `M_{n−1}` are eliminated into the adjacent §4.1 interior rows
  (head row `(h_0+h_1)(h_0+2h_1)·M_1 + (h_1−h_0)(h_1+h_0)·M_2 =
  h_1·d_1`, tail mirrored), the reduced `(n−2)`-row system is solved by
  the same Thomas sweep and the eliminated boundary values are
  recovered by back-substitution; degenerate `n = 3` (one interior knot
  carrying both conditions) resolves to `P''' ≡ 0`, the parabola
  through the three points, and `n = 2` to the straight line. The
  natural-cubic solver + §4.4 evaluator were refactored into a shared
  `SplineBoundary`-parameterised path (`thomas_solve` +
  `solve_spline_second_derivatives` + `build_spline_lut`); the
  `NaturalCubic` output is unchanged. JSON factory parser accepts
  `"clamped"` / `"clamped-cubic"` / `"clamped_cubic"` /
  `"clampedcubic"` (slopes via `start_slope`/`slope0`/`s0` and
  `end_slope`/`slope1`/`s1`, default `1.0`, out-of-range clamped to
  `[-127, 127]`) and `"not-a-knot"` / `"not_a_knot"` / `"notaknot"` /
  `"not-a-knot-cubic"` / `"not_a_knot_cubic"`. Ten new unit tests
  (`clamped_passes_through_control_points`,
  `clamped_identity_slopes_on_identity_knots_is_identity`,
  `clamped_zero_end_slopes_flatten_the_ends`,
  `clamped_solver_honours_prescribed_end_slopes` — the solved `M`
  reconstruct the prescribed end slopes AND satisfy every §4.1 interior
  row, `clamped_differs_from_natural_on_shared_knots`,
  `not_a_knot_passes_through_control_points`,
  `not_a_knot_two_points_is_straight_line`,
  `not_a_knot_three_points_is_the_parabola` — LUT matches the direct
  Lagrange quadratic at all 256 samples,
  `not_a_knot_solver_third_derivative_is_continuous_at_boundary_knots`,
  `not_a_knot_differs_from_natural_on_curved_ends`,
  `not_a_knot_is_c2_smooth`, `clamped_and_not_a_knot_clamp_to_byte_range`)
  plus two JSON-factory alias tests in `src/registry.rs`.

- r270: extend `CurveInterpolation` with `MonotoneCubicBox` — the
  Fritsch-Carlson monotone-cubic interpolant using the **box** form of
  the §2.2 sufficient monotonicity region per
  `docs/image/filter/curve-interpolation.md` §2.2 (F. N. Fritsch,
  R. E. Carlson, *"Monotone Piecewise Cubic Interpolation,"* SIAM J.
  Numer. Anal. 17(2):238–246, 1980). The reference doc flags two
  documented sufficient overshoot-free sub-regions: the circle of
  radius 3 (`α² + β² ≤ 9`, used by the existing `MonotoneCubic`
  default) and the independent-axis box (`0 ≤ α ≤ 3` and `0 ≤ β ≤ 3`
  "applied independently"). The new variant shares every step of the
  existing Fritsch-Carlson tangent computation — §2.1 secant slopes,
  §2.1 three-point central-difference initial tangents, the §2.2
  `Δ_i == 0 ⇒ flat segment` rule and `α, β ≥ 0` sign precondition —
  and differs **only** in the final clamp: instead of projecting the
  normalised tangent pair `(α, β)` onto the radius-3 circle, each
  component is clamped to `[0, 3]` separately. Both forms are provably
  overshoot-free on monotone data; they produce slightly different
  (but still monotone) curve shapes near steep knots because they pull
  escaping tangents back to different boundaries of the Fritsch-Carlson
  admissible set. The plain `MonotoneCubic` default is unchanged, so
  existing callers and JSON jobs are unaffected. JSON factory parser
  accepts six new spellings for the mode parameter (`"monotone-box"`,
  `"monotone_box"`, `"monotonebox"`, `"monotone-cubic-box"`,
  `"monotone_cubic_box"`, `"monotonecubicbox"`); unknown spellings
  continue to fall back to `MonotoneCubic`. Five new unit tests in
  `src/curves.rs` (`monotone_cubic_box_passes_through_control_points` —
  every knot is hit to within byte round-off on a five-knot fixture,
  `monotone_cubic_box_does_not_overshoot` — the LUT is non-decreasing
  and the flat endpoint tails stay flat on a steep-rise fixture,
  `monotone_cubic_box_differs_from_circle_on_steep_knots` — the box
  region produces a distinct LUT from the circle region on a steep
  asymmetric rise so the variant is not a silent alias,
  `monotone_cubic_box_two_points_is_straight_line` — a 2-point ramp
  reproduces the linear identity byte-for-byte, and
  `monotone_cubic_box_flat_segment_stays_flat` — a flat control span
  produces a flat LUT region per the §2.2 `Δ_i == 0` rule). One new
  registry test `curves_factory_accepts_monotone_box_mode_aliases`
  walks all six mode-name spellings. Curve-interpolation count goes
  7 → 8. Backed by §2.2 of
  `docs/image/filter/curve-interpolation.md`, which itself cites the
  original Fritsch-Carlson publication by author/year + DOI link only,
  per the *Feist* uncopyrightable-facts posture.
- r262: extend `CurveInterpolation` with `Cardinal { tension_q8: u8 }`
  — the tension-parameterised generalisation of uniform Catmull-Rom
  per §3.2 of `docs/image/filter/curve-interpolation.md` (E. Catmull,
  R. Rom, *"A class of local interpolating splines,"* Computer Aided
  Geometric Design, Academic Press, 1974). The per-knot tangent
  scales the §3.1 uniform-Catmull-Rom expression by `(1 − c)`:
  `m_i = (1 − c) · (p_{i+1} − p_{i−1}) / 2`. Tension `c ∈ [0, 1]` is
  encoded as `u8` 8.0 fixed-point (`tension_q8 = 0..=255` mapping to
  `c = 0..=1`) so the enum keeps `Copy + Eq + Hash`. Endpoints fall
  through `Catmull-Rom`'s standard centred-difference + one-sided
  collapse with the same `(1 − c)` scaling, so the §1 cubic-Hermite
  evaluator reduces to: the existing `CatmullRom` arm sample-for-sample
  at `c = 0` (the `(1 − c) = 1` factor leaves the secant slope
  unchanged); the flat-tangent convex-combination shape
  `h00·y_i + h01·y_{i+1}` at `c = 1` (every tangent is exactly `0`).
  Intermediate `c` blends between the two regimes, with higher `c`
  monotonically dampening per-segment overshoot above the bracketing
  knot maximum / below the bracketing knot minimum. Distinct from the
  six existing siblings: only `Cardinal` carries a runtime knob (the
  other six are fixed-parameter modes), and only `Cardinal` can be
  driven to a no-overshoot shape without forfeiting the cubic-Hermite
  visual smoothness of the underlying basis. Still `C¹` only and not
  monotone-safe at any `c < 1` (the scaled secant chord tangent allows
  overshoot just like uniform Catmull-Rom — for tone-curve UIs the
  `MonotoneCubic` default remains the safe choice). JSON factory
  parser accepts four new spellings for the mode parameter
  (`"cardinal"`, `"cardinal-spline"`, `"cardinal_spline"`,
  `"cardinalspline"`) plus a `tension` (or `c`) field carrying the
  tension parameter as a JSON number; out-of-range values clamp to
  `[0, 1]` and a missing tension defaults to `0.5`. Eight new unit
  tests in `src/curves.rs`
  (`cardinal_passes_through_control_points` — every knot is hit to
  within u8 round-off on the five-knot reference fixture used by the
  centripetal / chordal siblings,
  `cardinal_zero_tension_equals_catmull_rom` — `tension_q8 = 0` is
  byte-equivalent to `CatmullRom` on the uneven-knot stress fixture,
  `cardinal_full_tension_zeros_every_tangent` — `tension_q8 = 255`
  still interpolates every knot AND is per-segment overshoot-free
  (every LUT entry lies inside the bracketing-knot interval),
  `cardinal_two_points_is_straight_line_at_zero_tension` — 2-point
  ramp at `c = 0` reproduces the linear identity (the
  arbitrary-`c` round-trip does NOT — documented in the test),
  `cardinal_clamps_to_byte_range` — pathological control set at the
  half-tension default still produces a valid `[0, 255]`-clamped LUT
  with no NaN cast / panic,
  `cardinal_higher_tension_dampens_per_segment_overshoot` — sweep
  `c ∈ {0, 0.25, 0.5, 0.75, 1}` and verify the **total per-segment
  overshoot area** (sum of `max(0, lut[x] − bracket_hi[x]) +
  max(0, bracket_lo[x] − lut[x])`) is monotone-non-increasing AND
  vanishes at the high end AND strictly decreases at least once over
  the sweep — the test would be vacuous if cardinal silently aliased
  to a fixed-tangent mode,
  `cardinal_handles_clustered_knot_without_panic` — defensive guard
  against zero `dx` on tightly-clustered knots, mirroring the
  centripetal / chordal stress fixture),
  and one registry test `curves_factory_accepts_cardinal_mode_aliases`
  covering all four mode-name spellings + the `tension` and `c` JSON
  field spellings + the default-when-omitted contract + the
  out-of-range clamp contract.
- r248: add `ReinhardLocal` — the local "dodging-and-burning" variant
  of the Reinhard 2002 tone-mapping operator per
  `docs/image/filter/tone-mapping-operators.md` §3 (E. Reinhard,
  M. Stark, P. Shirley, J. Ferwerda, *"Photographic Tone Reproduction
  for Digital Images,"* ACM TOG / SIGGRAPH 2002, 21(3):267–276). The
  global form's `1 + L` denominator is replaced with a
  spatially-varying local average chosen per-pixel from a geometric
  Gaussian centre / surround scale pyramid: at each scale `s_k = s_0
  · 1.6^k` two Gaussian-blurred copies of the key-scaled luminance
  are built — centre `V1` with `α_1 = 1/(2√2)`, surround `V2` with
  `α_2 = 1.6·α_1` — and the §3.2 normalised difference
  `V = (V1 − V2) / (2^φ · a / s² + V1)` is formed (`φ = 8`). §3.3
  selects the largest scale for which `|V| < ε` (default `0.05`); a
  high-contrast edge truncates the search to the finest scale so
  local detail is preserved. §3.4 evaluates `Ld = L_s / (1 + V1(·,
  s_m))` and chroma-preservingly re-modulates the original linear RGB
  by `Ld / L_w` before re-encoding through the sRGB OETF.
  Parameters: `key` (§2.1 `a`, default `0.18`), `phi` (§3.2,
  default `8`), `epsilon` (§3.3, default `0.05`), `scales` (pyramid
  depth, default `8`), `initial_scale` (`s_0`, default `1.0`). Builder
  helpers normalise non-finite / non-positive values back to the paper
  defaults. Operates on `Gray8` / `Rgb24` / `Rgba`; YUV returns
  `Unsupported` (same constraint as `Reinhard` / `ReinhardExtended`).
  Registry exposes three factory IDs `"reinhard-local"`,
  `"tonemap-reinhard-local"`, and `"dodge-and-burn"` accepting `key`
  (or `a`), `phi` (or `sharpening`), `epsilon` (or `eps` /
  `threshold`), `scales` (or `levels`), and `initial_scale` (or `s0`).
  Eight new unit tests in `src/reinhard_local.rs`
  (`output_in_range_rgb` — shape preservation on an RGB gradient,
  `black_input_stays_black` — zero-luminance frame stays zero,
  `alpha_preserved_on_rgba` — RGBA alpha pass-through,
  `rejects_yuv` — YUV → `Unsupported`,
  `local_differs_from_global_on_edge` — local form must diverge from
  the global form on a step edge (the textbook differentiating case),
  `single_scale_reduces_to_simple_blur_division` — `scales = 1` still
  produces a valid output,
  `epsilon_zero_picks_smallest_scale` — vanishing ε forces the finest
  scale and must not panic,
  `constructor_normalises_nonfinite_key` — `NaN` / negative / zero `key`
  fall back to the §2.1 `0.18` default,
  `with_scales_zero_clamps_to_one` — pyramid depth `0` clamps to `1`,
  `gray8_path_runs` — single-plane Gray8 falls back to the scalar form
  cleanly).
- r237: add `ReinhardExtended` — the unkeyed white-clamping form of
  the Reinhard 2002 tone-mapping operator per
  `docs/image/filter/tone-mapping-operators.md` §5.1
  (E. Reinhard, M. Stark, P. Shirley, J. Ferwerda, *"Photographic
  Tone Reproduction for Digital Images,"* ACM TOG / SIGGRAPH 2002,
  21(3):267–276 — §3.1 "Burn-out" curve, applied without the §3
  log-average key-scaling pre-step). Implements
  `L_d = L · (1 + L / L_white²) / (1 + L)` chroma-preservingly on
  the de-gamma'd linear-light luminance and re-encodes through the
  sRGB OETF. Single `l_white` parameter; `l_white <= 0` (the
  default — also the result of constructing with `f32::NAN` or any
  non-positive value) auto-picks the per-frame `L_max` so the
  brightest input pixel maps exactly to `1`, matching the §5.1
  recommendation. Distinct from the existing keyed `Reinhard`: no
  log-average accumulation across the frame (single pass vs.
  two-pass), no `key` knob — useful when the caller already has
  exposure-correct linear luminance and just wants a soft highlight
  clamp. Operates on `Rgb24`/`Rgba`/`Gray8`; YUV returns
  `Unsupported` (same constraint as `Reinhard`). Registry exposes
  two factory IDs `"reinhard-extended"` + `"tonemap-reinhard-extended"`
  accepting `l_white`/`white`/`white_point` spellings of the
  parameter. Eight new unit tests in `src/reinhard_extended.rs`
  (`output_in_range` — RGB shape preservation,
  `auto_white_brightest_pixel_reaches_white` — auto-`L_max` maps
  the single brightest pixel exactly to encoded sRGB 255,
  `black_input_stays_black` — zero-luminance frame stays zero,
  `small_explicit_white_saturates_highlights_faster` — a small
  explicit `l_white` lifts the dark stripe more than the auto
  mode while not dimming highlights,
  `explicit_white_equals_lmax_matches_auto_mode` — passing the
  re-derived `L_max` explicitly is byte-equivalent to the auto
  default, `non_positive_white_falls_back_to_auto` — `NaN` /
  negative / zero all normalise to the auto sentinel including
  through `with_white`, `alpha_preserved_on_rgba` — RGBA alpha
  pass-through, `rejects_yuv` — YUV returns `Unsupported`).
- r231: extend `CurveInterpolation` with `ChordalCatmullRom` — the
  `α = 1` non-uniform Catmull-Rom variant per §3.3 of
  `docs/image/filter/curve-interpolation.md` (Yuksel, Schaefer, Keyser,
  *"Parameterization and applications of Catmull-Rom curves,"*
  Computer-Aided Design 43(7):747–755, 2011 — the third and final member
  of the alpha-parameterised family after the existing uniform
  (`CatmullRom`, `α = 0`) and centripetal (`CentripetalCatmullRom`,
  `α = 0.5`) modes). Per-knot spacing is the raw chord length
  `t_{i+1} − t_i = |p_{i+1} − p_i|` (the centripetal case's
  fractional `^0.5` exponent dropped to plain `1`); the
  Barry-Goldman three-term tangent shape is unchanged. To avoid
  duplicating the centripetal implementation the r231 patch refactors
  the centripetal arm into a shared `Curve::alpha_catmull_rom_tangents`
  helper parameterised by the `α` exponent — the new chordal arm
  calls into the same helper with `α = 1`, while the centripetal arm
  still calls it with `α = 0.5`. Boundary tangents collapse to the
  one-sided secant of the adjacent segment (one-sided phantom-knot
  duplication as in §3.1 of the reference doc), so a 2-point fixture
  reproduces the linear identity byte-for-byte. Distinct from both
  existing siblings: the chord-length-based spacing is non-trivial
  vs uniform (`Δt` = `1`) on uneven knots, and the raw-length
  spacing is non-trivial vs centripetal (`Δt = √chord`) on the same
  fixture; unlike centripetal the chordal mode does *not* inherit
  the Yuksel et al. cusp-free property (that property holds for
  `α ∈ (0, 1)`, with `α = 0.5` being the only scale-invariant
  choice), so the centripetal variant remains the recommended
  default for path work. Still `C¹` only and not monotone-safe; the
  textbook tone-curve default stays `MonotoneCubic`. JSON factory
  parser accepts five new spellings for the mode parameter:
  `"chordal"`, `"chordal-catmull-rom"`, `"chordal_catmull_rom"`,
  `"chordalcatmullrom"`, `"catmull-rom-chordal"`; unknown spellings
  continue to fall back to the default `MonotoneCubic` so existing
  JSON jobs are unaffected. Seven new unit tests on top of the
  existing curves suite (`chordal_passes_through_control_points` —
  interpolation property at five knots, `chordal_two_points_is_straight_line`
  — 2-point collapse to the linear identity,
  `chordal_clamps_to_byte_range` — pathological overshoot fixture
  stays inside `[0, 255]` byte quantisation,
  `chordal_identity_under_collinear_control_points` — collinear
  knots reproduce the linear identity inside the §3.3 family,
  `chordal_differs_from_uniform_catmull_rom_on_uneven_knots` — the
  new mode is not silently identical to the uniform `α = 0` default
  on uneven knots, `chordal_differs_from_centripetal_on_uneven_knots`
  — the new mode is not silently identical to the centripetal
  `α = 0.5` mode on the same fixture, and
  `chordal_handles_clustered_knot_without_panic` — chord-based
  divisor never collapses to zero even at tightly-clustered x knots
  for `α = 1` either). One new registry test
  (`curves_factory_accepts_chordal_mode_aliases` walks all five
  spellings). Curve-interpolation count goes 5 → 6. Backed by §3.3
  of `docs/image/filter/curve-interpolation.md`, which itself cites
  the original publication (Yuksel et al. 2011 with DOI link only),
  per the *Feist* uncopyrightable-facts posture.

- r226: extend `CurveInterpolation` with `CentripetalCatmullRom` — the
  `α = 0.5` non-uniform Catmull-Rom variant per §3.3 of
  `docs/image/filter/curve-interpolation.md` (Yuksel, Schaefer, Keyser,
  *"Parameterization and applications of Catmull-Rom curves,"*
  Computer-Aided Design 43(7):747–755, 2011 — the centripetal analysis
  on top of the classical 1974 Catmull-Rom construction). Per-knot
  spacing is the chord-length raised to `0.5`,
  `t_{i+1} − t_i = |p_{i+1} − p_i|^0.5`; the per-knot derivative comes
  from the Barry-Goldman three-term form
  `dy/dt = (y_{i+1} − y_i)/(t_{i+1} − t_i)
         − (y_{i+1} − y_{i−1})/(t_{i+1} − t_{i−1})
         + (y_i − y_{i−1})/(t_i − t_{i−1})`, then chain-rule-converted
  to the `dy/dx` tangent the cubic Hermite basis expects via the
  matching `dx/dt = (x_{i+1} − x_{i−1})/(t_{i+1} − t_{i−1})` ratio.
  Boundary tangents collapse to the one-sided secant of the adjacent
  segment (one-sided phantom-knot duplication as in §3.1 of the
  reference doc), so a 2-point fixture reproduces the linear identity
  byte-for-byte. Distinct from the existing uniform `CatmullRom` mode
  (`α = 0` in the same §3.3 family) because the tangent denominators
  track inter-knot distance rather than dropping to plain `1`, so the
  characteristic overshoot ripples of uniform Catmull-Rom around
  tightly-clustered control points are bounded — the cusp / self-loop
  property motivating Yuksel et al. — while keeping the same `C¹`
  continuity. Still not monotone-safe (the cusp-free property does not
  forbid `y`-axis overshoot below `y_min` or above `y_max`); the
  textbook tone-curve default remains `MonotoneCubic`. JSON factory
  parser accepts five new spellings for the mode parameter:
  `"centripetal"`, `"centripetal-catmull-rom"`,
  `"centripetal_catmull_rom"`, `"centripetalcatmullrom"`,
  `"catmull-rom-centripetal"`; unknown spellings continue to fall back
  to the default `MonotoneCubic` so existing JSON jobs are unaffected.
  Seven new unit tests on top of the existing curves suite
  (`centripetal_passes_through_control_points` — interpolation property,
  `centripetal_two_points_is_straight_line` — 2-point collapse to the
  linear identity, `centripetal_clamps_to_byte_range` — pathological
  overshoot fixture stays inside `[0, 255]` byte quantisation,
  `centripetal_identity_under_collinear_control_points` — collinear
  knots reproduce the linear identity inside the cusp-free family,
  `centripetal_differs_from_uniform_catmull_rom_on_uneven_knots` — the
  new mode is not silently identical to the uniform default,
  `centripetal_uniform_knots_match_uniform_catmull_rom` — symmetric
  reverse: evenly-spaced knots have `Δt` constant so the centripetal
  tangent collapses to the §3.1 uniform form, and
  `centripetal_handles_clustered_knot_without_panic` — chord-based
  divisor never collapses to zero even at tightly-clustered x knots).
  One new registry test (`curves_factory_accepts_centripetal_mode_aliases`
  walks all five spellings). Curve-interpolation count goes 4 → 5.
  Backed by §3.3 of `docs/image/filter/curve-interpolation.md`, which
  itself cites the original publication (Yuksel et al. 2011 with DOI
  link only), per the *Feist* uncopyrightable-facts posture.

- r220: extend `DistanceTransform` with a runtime-selectable chamfer
  kernel via the new `ChamferKind` enum + `with_kind` builder. Clean-
  room transcription of `docs/image/filter/distance-transform.md` §3.2,
  generalising the original hard-coded 3-4 mask (Borgefors,
  *Distance transformations in digital images*, CVGIP 34, 1986) to
  every kernel in the reference table:
  - `Chamfer34` (existing default, divisor `a = 3`).
  - `Chamfer5711` — 5-7-11 mask: orthogonal = 5, diagonal = 7,
    knight-move (±1, ±2) / (±2, ±1) = 11 (`a = 5`). The doc's "better
    than 3-4" entry; per-step diagonal ratio `7 / 5 = 1.4` vs the true
    `√2 ≈ 1.414` (3-4 reports `4 / 3 ≈ 1.333`).
  - `CityBlock` — exact L1 / Manhattan metric (orthogonal-only mask
    weighted `1`; `a = 1`); trace ultimately to A. Rosenfeld &
    J. L. Pfaltz, *Sequential operations in digital picture processing*,
    J. ACM 13(4), 1966.
  - `Chessboard` — exact L∞ / Chebyshev metric (orthogonal +
    diagonal weight `1`; `a = 1`).
  The propagation loop is refactored around a per-kernel `Offset =
  (dx, dy, weight)` table (separate forward / backward halves keep
  the two-pass raster invariant from doc §3.1), and the final divide
  uses `ChamferKind::divisor()` so the rescale path stays branch-
  free. The JSON factory (`distance-transform` / `distance`) gains a
  `kind` (or `kernel`) parameter accepting `chamfer-3-4`,
  `chamfer-5-7-11`, `city-block`, `chessboard`, plus the metric-name
  spellings `manhattan` / `l1` / `chebyshev` / `l-infinity` / `linf`;
  unknown values surface as an `Error::invalid` rather than silently
  falling back. Backwards-compatible: the historical builder API
  (`DistanceTransform::new(threshold)` + `with_invert` / `with_scale`)
  and the factory default both still pick `Chamfer34`, so existing
  callers and JSON jobs are unaffected. Seven new unit tests on top
  of the existing distance-transform suite (`city_block_is_l1_metric`
  checks L1 = `|dx| + |dy|`, `chessboard_is_linf_metric` checks
  L∞ = `max(|dx|, |dy|)`, `chamfer_5_7_11_diagonal_is_closer_to_euclid`
  bounds the 5-7-11 estimate above the 3-4 estimate and below `√2`,
  `chamfer_5_7_11_knight_move_uses_weight_11` verifies the
  `11 / 5 → 2 px` rescale on a (±1, ±2) neighbour, `divisor_table`
  pins the published `a` weights, `foreground_pixel_zero_under_every_kernel`
  enforces the seed-pixel invariant across all four kernels, and
  `city_block_distance_is_separable_sum` checks a non-axial L1
  sample). Two new registry tests
  (`distance_transform_factory_accepts_kind_aliases` walks all 17
  spellings under both the `kind` and `kernel` keys;
  `distance_transform_factory_rejects_unknown_kind` asserts the
  unknown-kernel error path). Kernel count goes 1 → 4. Backed by §3
  of `docs/image/filter/distance-transform.md`.

- r215: extend `CurveInterpolation` with `NaturalCubic` — the classical
  `C²` natural cubic spline (de Boor, *A Practical Guide to Splines*,
  Springer 1978; tridiagonal step credited to L. H. Thomas, Watson Sci.
  Comp. Lab. 1949). Clean-room transcription of
  `docs/image/filter/curve-interpolation.md` §4 (§4.1 system definition,
  §4.2 natural boundary `M_0 = M_{n−1} = 0`, §4.3 Thomas forward-
  elimination + back-substitution, §4.4 evaluator). The system
  `h_{i−1}·M_{i−1} + 2(h_{i−1}+h_i)·M_i + h_i·M_{i+1} = 6·(Δ_i −
  Δ_{i−1})` is solved in a single `O(n)` sweep for the per-knot second
  derivatives `M_i = P''(x_i)`; each segment is then evaluated as the
  cubic `P(x) = y_i + (Δ_i − h_i·(2M_i + M_{i+1})/6)·t + (M_i / 2)·t² +
  ((M_{i+1} − M_i)/(6 h_i))·t³` with `t = x − x_i`. Continuous second
  derivative across interior knots makes this the gentlest of the four
  interpolants (compared to the existing piecewise-linear, `C¹`-only
  Catmull-Rom, and `C¹` monotone-clamped Fritsch-Carlson modes); the
  trade-off is overshoot risk, so `MonotoneCubic` remains the default
  for tone-curve sliders where monotonicity must hold. Edge cases:
  with only 2 control points (no interior knots) the tridiagonal
  system has zero rows so `M ≡ 0` and the evaluator collapses to the
  straight-line identity, matching the linear-Hermite path
  sample-by-sample. JSON factory parser accepts three new spellings
  for the mode parameter: `"natural-cubic"`, `"natural_cubic"`,
  `"natural"`. Six new unit tests on top of the existing curves suite
  (identity-on-2-point preservation, control-point pass-through at
  five knots, second-difference proxy stays stable across an interior
  knot — the `C²` continuity signature, second-difference proxy near
  both endpoints is `≈ 0` — the natural boundary signature, 2-point
  collapse-to-linear, byte-range clamp under a pathological overshoot
  fixture). Curve-interpolation count goes 3 → 4. Backed by §4 of
  `docs/image/filter/curve-interpolation.md`, which itself cites the
  original publications by author/year + DOI link only, per the
  *Feist* uncopyrightable-facts posture.

- r209: land `EuclideanDistanceTransform` — exact-Euclidean distance
  transform (Felzenszwalb–Huttenlocher, *"Distance Transforms of
  Sampled Functions"*, Theory of Computing 8(19), 2012). Computes,
  for every pixel of a thresholded binary mask, the **exact**
  Euclidean distance to the nearest foreground pixel — the exact
  counterpart to the existing `DistanceTransform`, which ships the
  cheaper Borgefors 3-4 chamfer approximation. The squared distance
  is the lower envelope of upward parabolas `(p − q)² + f(q)`, one
  per sample; since all parabolas share the same curvature, any two
  intersect at a single abscissa
  `s = ((f[q] + q²) − (f[v] + v²)) / (2q − 2v)` and the envelope is
  built by a single left-to-right march that pushes and pops
  candidates at most once each (`O(n)` per row). A second
  left-to-right pass fills `D(q)` by walking the envelope. The 2-D
  transform runs the 1-D driver once per column then once per row
  (using the column-pass output as `f` for the row pass), so the
  whole transform is `O(d · N)` for an exact result. Single-plane
  `Gray8` input and output of the same dimensions; foreground pixels
  (the `value >= threshold` test, or its inversion when
  `EuclideanDistanceTransform::invert` is set) emit distance `0`,
  every other pixel emits the rounded Euclidean distance to the
  nearest foreground site scaled by `scale` and clamped to
  `[0, 255]`. Knobs: `threshold` (mask cut-off), `invert` (flip the
  FG/BG test), `scale` (compress / expand the rendered dynamic
  range; non-finite or non-positive inputs silently keep the
  previous value). Useful for stroke generation, contour rings,
  signed-distance-field glyph atlases, feathering masks, and
  morphology effects that need a true Euclidean metric rather than
  the chamfer approximation. 18 unit tests (foreground-pixel
  zero-distance, single-source-matches-actual-Euclidean,
  monotone-increasing-along-radius, no-foreground saturation,
  fully-foreground all-zero, invert-swaps-FG-BG, scale
  compress / expand, scale silent-reject of bad input, far-distance
  clamp at 255, 0×0 bypass, RGB / YUV rejection; the 1-D driver
  `dt_1d` is exercised directly against a brute-force squared-
  Euclidean oracle on patterns with two features, all `+∞`, and a
  `k == 0` anchor-replacement edge case; the 2-D path is checked
  against the same brute-force oracle on three deterministic
  patterns — a random-ish point cloud, a solid border ring that
  stresses many envelope candidates, and a diagonal-line FG that
  stresses separable-pass coupling — all agree to `|Δ| < 1e-6`)
  plus 3 factory smoke tests (`euclidean-distance-transform` /
  `euclidean-distance` / `edt` aliases all resolve; output-port
  spec is `Gray8`; non-positive and non-finite `scale` are
  factory-rejected). Filter count goes 130 → 131; factory count
  178 → 181. Clean-room transcription from
  `docs/image/filter/distance-transform.md` §2 (which itself cites
  the original Felzenszwalb–Huttenlocher publication by DOI link
  only, per the *Feist* uncopyrightable-facts posture).

- r209 hygiene: scrub the 142 pre-existing parameter-name brand
  citations across this crate — 36 in `src/lib.rs`, 1 in
  `src/frame.rs`, 2 in `src/morphology.rs`, and 103 in `README.md` —
  rewriting the two-letter abbreviation lead-ins (and their
  "analogue" variant) in doc-comments to the neutral
  "documented CLI" / "documented-CLI analogue" phrasing already
  used in many adjacent comments. No public API change.

- r205: land `Niblack` — Wayne Niblack's adaptive local-statistics
  threshold (Niblack, *An Introduction to Digital Image Processing*,
  Prentice-Hall 1986, §5.1 — page-segmentation example). For each
  pixel the filter computes the mean `μ(x, y)` and standard deviation
  `σ(x, y)` of the `(2·radius + 1)²` neighbourhood centred at
  `(x, y)`, then emits `255` where `sample(x, y) ≥ T(x, y)` with
  `T(x, y) = μ(x, y) + k · σ(x, y)`, `0` elsewhere (or the inverted
  test if [`Niblack::invert`] is set). The default `k = -0.2` is
  Niblack's textbook page-segmentation bias — the threshold sits
  below the local mean by a fraction of the local spread, so dark
  ink against a brightish but locally-noisy background is reliably
  captured; positive `k` biases the threshold above the mean for the
  complementary light-on-dark case. Local mean and standard
  deviation are computed via the `Var(X) = E(X²) − E(X)²` identity
  with two separable box-sum passes (one over `I`, one over `I²`);
  the variance is clamped to `0` before the `sqrt` to absorb the
  tiny floating-point negatives that show up on near-constant
  patches when cancellation eats every significant digit (the
  textbook fix — otherwise we'd ship a `NaN` σ on flat input). The
  whole pipeline runs in `O(W · H)` regardless of `radius`, the
  same cost class as the existing `AdaptiveThreshold`. Border
  samples clamp to the nearest in-bounds pixel so the output keeps
  the input dimensions. Any supported input is collapsed to a luma
  plane first (Gray8 / YUV use the Y plane directly; RGB / RGBA use
  the `(R + 2G + B) / 4` quick luma) via the existing
  `laplacian::build_luma_plane` helper; output is always single-
  plane `Gray8`. The filter joins the segmentation family at the
  "local mean + local σ threshold" position complementing
  [`AdaptiveThreshold`] (local mean only — Niblack with `k = 0`)
  and [`OtsuThreshold`] (a single global cut chosen to maximise
  between-class variance). Tests: 15 (flat input with `k = 0` is
  all-white; flat input with `invert` is all-black; flat input with
  positive `k` near a one-pixel disturbance dips below the
  threshold; ink against a bright background with `k = -0.2`
  correctly binarises ink to black and background to white; the
  separable box-sum implementation matches a brute-force double-
  loop reference on a varied 11×9 pattern across `radius ∈ {0, 1,
  2, 3, 5}` to `|Δ mean| < 1e-9` and `|Δ σ| < 1e-6`; end-to-end
  per-pixel binarisation matches a brute-force reference on a non-
  trivial 13×11 pattern at `radius = 2, k = -0.2`; negative `k`
  splits a ramp toward black on the left and white on the right;
  positive `k` produces no more white pixels than negative `k` on
  the same ramp; RGB and Yuv420P inputs collapse to luma correctly;
  non-finite `k` and zero dimensions are rejected; unsupported
  pixel formats are rejected; output shape matches input; PTS
  pass-through; builder chain composes; a near-constant patch
  with one off-by-one pixel does not ship NaNs through the
  variance-clamping fix; the smallest 3×3 window matches the
  brute-force reference on a bright-centre fixture). Two new
  factory names wired into `register()`: `niblack`,
  `niblack-threshold`. The factory accepts `radius` (integer),
  `k` (finite float), and `invert` (boolean). Three new factory
  smoke tests cover the Gray8 output port, every alias name plus
  the invert flag, and the happy-path k acceptance. Filter count
  climbs from 129 → 130 named types; factory count climbs from
  176 → 178 names.

- r198: land `Gabor` + `GaborMode` — the oriented Gaussian-modulated
  cosine filter (Dennis Gabor, "Theory of Communication", *Journal of
  the Institution of Electrical Engineers* 93(III):429–457, 1946; John
  G. Daugman, "Uncertainty relation for resolution in space, spatial
  frequency, and orientation optimized by two-dimensional visual
  cortical filters", *Journal of the Optical Society of America A*
  2(7):1160–1169, July 1985). The filter samples the continuous
  `exp(-(x'² + γ²·y'²) / (2σ²)) · cos(2π·x'/λ + ψ)` kernel on a
  `(2·radius+1)²` integer grid centred at the kernel origin (where
  `x' = (x − cx)·cos θ + (y − cy)·sin θ`,
  `y' = -(x − cx)·sin θ + (y − cy)·cos θ`); the default radius
  is `ceil(3·σ·max(1, 1/γ))` clamped to `[1, 32]`, so the kernel
  support tracks the elongated envelope when `γ < 1`. The discrete
  coefficients are zero-meaned (DC component subtracted) so a flat
  constant input produces exactly zero response — the same fix
  already applied to the discrete LoG kernel, and the textbook
  recommendation (Petkov & Kruizinga 1997 *Biological Cybernetics*).
  The convolution is dense 2-D (the Gabor is not rank-1 separable
  for general θ and γ ≠ 1) at `O(W·H·(2r+1)²)` cost; border samples
  edge-clamp to the nearest in-bounds pixel so the output keeps the
  input dimensions. Two output modes are offered:
  [`GaborMode::Signed`] (default) linearly remaps the raw response
  from `[-R, +R]` to `[0, 255]` with neutral grey 128 marking zero
  response (preserves the orientation + phase polarity of the
  carrier — the linear "simple cell" response), and
  [`GaborMode::Magnitude`] linearly remaps `|response|` from
  `[0, R]` to `[0, 255]` (classical oriented-energy response — the
  half-rectified simple-cell or one half of a quadrature-pair
  complex-cell magnitude). The renderer's `R` is the maximum
  absolute discrete response against a `[0, 255]` grating
  (half the L1 norm of the zero-mean kernel), computed once at
  kernel-build time. Configurable knobs: `wavelength` (carrier
  period in pixels along `x'`; rejected if `< 2` per the spatial
  Nyquist limit), `orientation_degrees` (CCW from positive
  image-x), `phase_degrees` (0 = even-symmetric cosine for
  bar-like response, 90 = odd-symmetric sine for step-edge
  response), `sigma` (envelope standard deviation in pixels;
  must be `> 0`), `gamma` (envelope spatial-aspect ratio
  `σ_y / σ_x`; `1.0` = isotropic, `< 1.0` = elongated along the
  carrier; must be `> 0`), `radius` (override the
  `ceil(3·σ·max(1, 1/γ))` auto-selection; clamped to `[1, 32]`),
  `output_gain` (global multiplier applied before clamp). Any
  supported input is collapsed to a luma plane first (Gray8 / YUV
  use the Y plane directly; RGB / RGBA use the `(R + 2G + B) / 4`
  quick luma, sharing the existing `laplacian::build_luma_plane`
  helper); the output is always single-plane `Gray8` of the input
  dimensions. The filter joins the edge / texture-energy family at
  the "oriented bandpass" position complementing the isotropic
  `LaplacianOfGaussian` (Marr–Hildreth) and the 1st-derivative
  Sobel / Prewitt / Scharr / Roberts. Tests: 20 (zero-mean
  correction proven across a sweep of `radius × sigma × gamma ×
  wavelength × orientation × phase` to `|sum| < 1e-4`; flat
  Gray8 input → exactly neutral grey 128 on signed output; flat
  input → exactly 0 on magnitude output; a vertical-stripe carrier
  matching the filter's orientation and wavelength excites the
  signed response well off neutral grey; the orientation
  selectivity test compares aligned vs perpendicular filter
  responses on the same grating — aligned mean ≫ perpendicular
  mean; the 180° rotation invariance of the even-symmetric (ψ=0)
  Gabor kernel is preserved bit-exact in the interior; the
  ψ=90° (odd-symmetric sine carrier) Gabor responds strongly at a
  vertical step edge and weakly far from it; RGB / Yuv420P luma
  collapse; PTS pass-through; sigma / gamma / wavelength /
  output_gain rejection of out-of-range values; unsupported-format
  rejection; 3×3 input smaller than the kernel still produces
  zero-meaned flat output via border clamping; signed-noise mean
  centres near 128; radius-clamping at the `[1, 32]` builder
  endpoints; builder-method composition). Three new factory names
  wired into `register()`: `gabor`, `gabor-filter`, `gabor-wavelet`.
  The factory accepts `wavelength` (≥ 2; rejected otherwise),
  `orientation_degrees` (or `orientation` / `theta`),
  `phase_degrees` (or `phase` / `psi`), `sigma` (> 0), `gamma`
  (or `aspect`; > 0), `radius` (integer, clamped),
  `mode` (`"signed"` / `"magnitude"`), `magnitude` (boolean
  shorthand for flipping the mode), and `output_gain` (finite
  float). Four new factory smoke tests cover the Gray8 output
  shape, every alias name, the magnitude / parameter-alias path,
  and the wavelength / sigma / gamma rejection branches. Filter
  count climbs from 128 → 129 named types (one new filter struct
  `Gabor` plus the public companion `GaborMode`); factory count
  climbs from 173 → 176 names.

## [0.1.2](https://github.com/OxideAV/oxideav-image-filter/compare/v0.1.1...v0.1.2) - 2026-05-29

### Added

- add Roberts cross edge operator (r24)

### Other

- r186 — Dither (Bayer ordered + 7 error-diffusion kernels) from clean-room kernel transcription
- r181 — LaplacianOfGaussian (Marr–Hildreth) edge / zero-crossing detector
- r174 — FreiChen 3×3 orthonormal-basis edge / line detector
- r131 — BilateralBlur Tomasi-Manduchi 1998 citation + quantitative tests
- r105 — Scharr 3×3 first-derivative edge operator
- r101 — Prewitt 3×3 first-derivative edge operator
- r23 — MaxRgb / MinRgb (HSV-V) per-pixel channel collapse
- r22 — Reinhard / Hable / Drago tone-mapping + Curves + DistanceTransform + Cyanotype
- r21 — Kuwahara / AnisotropicBlur / ZoomBlur / RadialBlur / EmbossDirectional + DisplacementMap (two-input)
- r20 — Crystallize / Halftone / GradientMap / SelectiveColor / CrossProcess / OtsuThreshold + Comic
- r19 — Heatmap / SplitTone / FloodFill / PosterizeChannels / Toon + Watermark (two-input)
- r18 — HoughCircles / AutoTrim / DropShadow / InnerShadow / Bloom / EdgeDetect (multi) + Difference (two-input)
- r17 — Exposure / Temperature / Vibrance / BwMix / Clarity / ShadowHighlight / BorderedFrame
- r16 — BilateralBlur / Canvas / ColorBalance / GradientRadial / GradientConic / GravityTranslate / HslShift
- r15 — HslRotate / VignetteSoft / ChromaticAberration / Pixelate / ChannelMixer / AdaptiveThreshold
- r14 — Sketch / Deskew / HoughLines / BarrelInverse + Stegano / Stereo (two-input)
- r13 — BlueShift / Frame / Shade / Paint / Quantize + Clut / HaldClut (two-input)
- r12 — Clamp / AutoLevel / Contrast/LinearStretch / ColorMatrix / Function / Laplacian / Canny
- r11 — Evaluate / Cycle / Statistic / Affine / Srt + 4 composite ops
- r10 — Roll / Shave / Extent / Trim / ChannelExtract / MorphologyEdge
- r9 — TiltShift rotated focus band (angle_degrees)
- r9 — Distort tangential coefficients (Brown-Conrady p1, p2)
- r9 — Perspective output_size canvas resize
- r9 — Charcoal Gaussian pre-blur (radius)
- add Composite (Porter–Duff + arithmetic) two-input family
- add TiltShift + surface Polar cx / cy / max_radius keys
- add Distort radial barrel / pincushion lens warp
- add Perspective 4-corner homography warp
- add Morphology dilate / erode / open / close
- add Wave / Spread / Charcoal / Convolve / Polar + factories
- list Tint / SigmoidalContrast / Implode / Swirl / Despeckle
- add Tint / SigmoidalContrast / Implode / Swirl / Despeckle + factories
- list Vignette / Colorize / Equalize / AutoGamma
- add Vignette / Colorize / Equalize / AutoGamma + factories
- wire 16 more filter factories into register()
- wire sharpen / gamma / brightness-contrast factories

### Added

- r186: land `Dither` + `DitherMode` + `BayerMatrix` +
  `DiffusionKernel` — the classic bit-depth-reduction dither family
  backed by the freshly-staged
  `docs/image/filter/dithering-kernels.md` clean-room reference. The
  module ships both ordered-dither (tiled Bayer threshold maps, sizes
  `2×2` / `4×4` / `8×8`, built by the recursive
  `M_2n = 4·M_n + M_2[hi, lo]` rule from Bayer 1973 IEEE ICC) and the
  seven canonical error-diffusion kernels: Floyd–Steinberg (÷16,
  Floyd & Steinberg 1976 SID), Jarvis–Judice–Ninke (÷48, Jarvis et al.
  1976 CGIP), Stucki (÷42, Stucki 1981 IBM RZ1060), Sierra-3 (÷32),
  Sierra-2 (÷16), Sierra-Lite / Filter-Lite / Sierra-2-4A (÷4) — the
  three Sierra kernels are community-attributed c. 1989–1990 — and
  Atkinson (÷8 with coefficient sum 6, so 2/8 of each pixel's
  quantisation error is intentionally discarded; Apple, Macintosh-era
  late 1980s). The error-diffusion path accumulates per-pixel
  residues in an `i32` buffer indexed by `(y·width + x)` so the
  arithmetic stays exact across the whole scan; the per-neighbour
  residue is divided by the kernel divisor exactly once at the
  destination read. Output bit-depth is configurable via `with_levels`
  — the default `levels = 2` gives a 1-bit black-and-white halftone
  (the Macintosh / newsprint use case); `levels = 4` gives a 2-bit
  dithered quantisation; etc. Per-channel for `Rgb24` / `Rgba` (alpha
  on RGBA is pass-through unchanged), luma-only on YUV (chroma
  planes are left untouched so hue/saturation stay put, matching every
  other "tone" filter in this crate). 12 new factory aliases —
  `dither` (configurable via JSON `kernel: "..."` / `levels: N` /
  `matrix: 2|4|8`), `dither-floyd-steinberg` & `dither-fs`,
  `dither-jjn` & `dither-jarvis`, `dither-stucki`, `dither-sierra3`,
  `dither-sierra2`, `dither-sierra-lite`, `dither-atkinson`,
  `dither-bayer` & `ordered-dither`. 24 module-level unit tests pin
  the Bayer recurrence (including the
  `M_4[i, j] = 4·M_2[i mod 2, j mod 2] + M_2[i/2, j/2]` self-similar
  identity), the index-set permutation property of the 8×8 map, the
  coefficient-sum / divisor invariant for every kernel (FS / JJN /
  Stucki / Sierra-3 / Sierra-2 / Sierra-Lite all error-conserving;
  Atkinson divisor 8 with Σ = 6), the binary `{0, 255}` output at
  `levels = 2`, the quartile-only `{0, 85, 170, 255}` output at
  `levels = 4`, mean conservation for Floyd–Steinberg on a flat-grey
  field, the demonstrably non-conserving behaviour for Atkinson,
  endpoint preservation (pure black / pure white round-trip on
  ordered dither), statelessness across repeated `apply` calls for
  both modes, RGB / RGBA / YUV plane handling (chroma untouched on
  YUV; alpha untouched on RGBA), and rejection of unsupported pixel
  formats. Five additional registry smoke tests cover every alias
  via the JSON parameter path. Factory count climbs from 161 → 173
  filter names.

- r181: land `LaplacianOfGaussian` + `LogMode` — the Marr–Hildreth
  Laplacian-of-Gaussian edge / zero-crossing detector (David Marr &
  Ellen Hildreth, "Theory of Edge Detection", *Proceedings of the Royal
  Society of London. Series B, Biological Sciences*
  207(1167):187–217, February 1980). The filter samples the continuous
  LoG kernel `K(x, y) = ((x²+y²−2σ²)/σ⁴) · exp(−(x²+y²)/(2σ²))` on a
  `(2·radius+1)²` integer grid centred at the kernel origin (default
  `radius = ceil(3·σ)` clamped to `[1, 16]`; three sigmas captures
  ~99.7 % of the Gaussian envelope and matches the textbook truncation
  rule), then zero-means the coefficients (subtracts the discrete
  arithmetic mean) so that a flat constant input produces exactly zero
  response everywhere — the load-bearing fix for the discrete
  quantisation error in the kernel's DC component. The convolution is
  dense 2-D (the LoG is **not** rank-1 separable, unlike the bare
  Gaussian) at `O(W·H·(2r+1)²)`; samples on the one-pixel-or-greater
  border are edge-clamped to the nearest in-bounds pixel so the output
  keeps the input dimensions. Two output modes are offered: the
  default [`LogMode::Magnitude`] returns `|LoG(x, y) · output_gain|`
  clamped to `[0, 255]` (a soft second-derivative response that peaks
  on either side of an edge and is zero on the edge itself — the
  scale-selective, noise-suppressed complement to the bare 3×3
  `Laplacian`), and [`LogMode::ZeroCrossings`] returns the binary
  Marr–Hildreth edge map (`255` where the gain-multiplied LoG response
  changes sign between a pixel and one of its 4-neighbours AND the
  absolute response gap straddling the crossing exceeds the configurable
  `slope_threshold`; `0` elsewhere — the slope gate is the textbook
  fix for the detector's tendency to mark flat backgrounds as edges
  through quantisation-noise sign changes). Configurable knobs:
  `sigma` (Gaussian standard deviation in pixels; default `1.4` per
  Marr–Hildreth's worked example), `radius` (override the auto-radius;
  clamped to `[1, 16]`), `output_gain` (global multiplier applied
  before clamping / thresholding; default `1.0`), `slope_threshold`
  (zero-crossings mode only; default `4.0`, set to `0.0` to report
  every sign change). Any supported input is collapsed to a luma
  plane first (Gray8 / YUV use the Y plane directly; RGB / RGBA use
  the `(R + 2G + B) / 4` quick luma, sharing the existing
  `Laplacian::build_luma_plane` helper); the output is always `Gray8`
  of the input dimensions. The filter complements the
  noise-amplifying [`Laplacian`] (bare 3×3, no pre-blur), the
  magnitude-based 1st-derivative kernels (`Edge` Sobel / `Prewitt` /
  `Scharr` / `Roberts`), the multi-stage `Canny` (1st-derivative with
  NMS + hysteresis), and the orthonormal-basis `FreiChen` (1st
  cosine projection) by adding an *isotropic, second-derivative,
  scale-selective* member to the edge-detector family. Tests: 19
  (hand-derived classical sign pattern for the radius-1 / σ=1
  kernel — centre & cardinals negative, corners positive, 4-fold
  rotational symmetry of cardinals & corners; zero-mean correction
  proven across a sweep of `radius ∈ {1,2,3,5,7}` × `sigma ∈
  {0.7,1.0,1.4,2.0,3.0}` to `|mean| < 1e-5`; flat input → zero
  magnitude; single bright pixel produces decaying |response|
  envelope; 4-fold isotropy of the magnitude response under a
  cross-shaped fixture; flat input → empty zero-crossings map;
  vertical step edge produces zero-crossings on or adjacent to the
  central column with quiet far columns; slope-threshold gate
  suppresses faint-ramp crossings entirely while a zero threshold
  reports every sign change; RGB / Yuv420P luma collapse; PTS
  pass-through; sigma-zero rejection; non-finite gain rejection;
  unsupported-format rejection; 1×1 input → zero; builder-method
  composition; negative-slope-threshold clamp; with-radius clamp to
  `[1, 16]`). Three new factory names wired into `register()`:
  `laplacian-of-gaussian`, `log` (short alias), `marr-hildreth`
  (paper-author alias). The factory accepts `sigma` (positive
  float), `radius` (integer, clamped), `mode` (`"magnitude"` /
  `"zero-crossings"`), `zero_crossings` (boolean shorthand for
  flipping the mode), `output_gain` (finite float), and
  `slope_threshold` (non-negative float). Three new factory smoke
  tests cover the magnitude output shape, the zero-crossings mode
  acceptance via both the long-form spelling and the boolean
  shorthand, and sigma rejection.

- r174: land `FreiChen` + `FreiChenMode` — the Frei–Chen 3×3
  orthonormal-basis edge / line detector (Werner Frei & Chung-Ching
  Chen, "Fast Boundary Detection: A Generalization and a New
  Algorithm", *IEEE Transactions on Computers* C-26(10):988–998,
  October 1977). The filter treats each 3×3 luma neighbourhood as a
  9-dimensional vector and projects it onto an orthonormal basis of
  9 templates partitioned into three sub-spaces: an **edge sub-space**
  (`S1..S4`: two `1/(2√2)`-scaled cardinal gradients plus two
  diagonal gradients), a **line sub-space** (`S5..S8`: two cardinal
  ripples plus two discrete-Laplacian variants), and a **mean sub-
  space** (`S9 = 1/3 · 1`). The output at each pixel is the cosine of
  the angle between the neighbourhood vector and the requested sub-
  space — `sqrt(E/T)` for `FreiChenMode::Edge` (default, sensitive
  to step edges) or `sqrt(L/T)` for `FreiChenMode::Line` (sensitive
  to ripples / Laplacian-like ridges) where `T = E + L + p9²`. Because
  the metric is a normalised ratio rather than a raw magnitude, a
  perfect edge / line gives `255` regardless of contrast — a
  qualitatively distinct response from the magnitude-based 3×3
  detectors (`Edge` Sobel / `Prewitt` / `Scharr`). Any supported
  input is luma-collapsed first (Gray8 / YUV use the Y plane
  directly; RGB / RGBA use the `(R + 2G + B) / 4` quick luma); the
  one-pixel border is clamped to the nearest in-bounds sample; the
  output is always `Gray8` of the input dimensions. Cost is `O(W·H)`
  (each 3×3 neighbourhood projects through nine fixed weight vectors).
  Tests: 14 (orthogonality + unit-norm of all 9 templates, hand-
  derived horizontal step response at the centre pixel
  (edge ≈128, line ≈74), pure-edge cosine = 1 for a mean-zero step
  patch, pure-edge cosine for an S2-aligned column step, Laplacian-
  pattern cosine = `sqrt(1/2) ≈ 180` on the line metric and zero on
  the edge metric, `cos²(edge) + cos²(line) ≤ 1` Pythagorean spot-
  check across a 16×16 ramp, RGB / YUV / Gray8 / format-rejection /
  PTS-pass-through). Factory aliases: `frei-chen`, `freichen`.

- r131: add a `BilateralBlur` derivation block citing Tomasi &
  Manduchi (ICCV 1998), document the σ_r → 0 / σ_r → ∞ limits, and
  ship two quantitative behavioural tests: (a) a seeded ±20 LCG
  noise patch at `radius=3, σ_s=2.0, σ_r=25` whose channel
  variance drops ~13.2× (137.95 → 10.43), and (b) a 150-step
  vertical edge at `radius=3, σ_s=1.5, σ_r=8` whose left/right
  pixels stay at 50 / 200 (gap = 150) where a same-radius box mean
  collapses the gap to ~21. No public API change — implementation
  was already correct since r16; round 131 just nails down the
  spec citation and the noise-reduction proof.

- r105: land `Scharr` + `ScharrMagnitude` — the Scharr 3×3 first-
  derivative edge operator (Hannes Scharr, "Optimal Operators in
  Digital Image Processing", PhD thesis, University of Heidelberg,
  2000). The two `±3 ±10 ±3`-weighted 3×3 kernels give `Gx` as the
  Scharr-weighted right-minus-left column and `Gy` as the Scharr-
  weighted bottom-minus-top row over the 3×3 neighbourhood centred
  on `(x, y)`; the row / column weights sum to `16`, so the raw
  magnitude is divided by `4` so the output lands in the same
  `[0, 255]` band as `Edge` (Sobel) and `Prewitt`. The edge
  magnitude is the Euclidean `sqrt(Gx²+Gy²)` (`ScharrMagnitude::L2`,
  default) or the Manhattan `|Gx|+|Gy|` (`L1`), clamped to
  `[0, 255]`. The one-pixel border is edge-clamped so the output
  keeps the input dimensions. Any supported input is luma-collapsed
  first; the output is always `Gray8`. The `±3 ±10 ±3` weighting
  gives the lowest orientation error of the three 3×3 first-
  derivative kernels in this crate (Sobel `±1 ±2 ±1`, Prewitt flat
  `±1`). Unlike `EdgeDetect`'s `L1`-only Scharr kernel, this
  dedicated filter defaults to the true Euclidean magnitude. Factory
  name `scharr` wired into `register()`; accepts `magnitude:
  "l1"|"l2"` (or the `l1: true` boolean shorthand). Stateless,
  single-frame, `O(W·H)`.

- r101: land `Prewitt` + `PrewittMagnitude` — the Prewitt 3×3
  first-derivative edge operator (Judith M. S. Prewitt, "Object
  Enhancement and Extraction", 1970). The two flat `±1`-weighted 3×3
  kernels give `Gx` = (right column − left column) and `Gy` =
  (bottom row − top row), each summed over the orthogonal axis of the
  3×3 neighbourhood centred on `(x, y)`; the edge magnitude is the
  Euclidean `sqrt(Gx²+Gy²)` (`PrewittMagnitude::L2`, default) or the
  Manhattan `|Gx|+|Gy|` (`L1`), clamped to `[0, 255]`. The one-pixel
  border is edge-clamped so the output keeps the input dimensions.
  Any supported input is luma-collapsed first; the output is always
  `Gray8`. Wider, less noise-sensitive support than `Roberts`;
  flatter, less directionally-biased weighting than `Edge` (Sobel).
  Unlike `EdgeDetect`'s `L1`-only Prewitt kernel, this dedicated
  filter defaults to the true Euclidean magnitude. Factory name
  `prewitt` wired into `register()`; accepts `magnitude: "l1"|"l2"`
  (or the `l1: true` boolean shorthand). Stateless, single-frame,
  `O(W·H)`.

- r24: land `Roberts` + `RobertsMagnitude` — the Roberts cross 2×2
  diagonal-difference edge operator (Lawrence Roberts, MIT PhD thesis,
  1963). The two responses are `Gx = a − d` and `Gy = b − c` over the
  2×2 window anchored at `(x, y)`; the edge magnitude is the Euclidean
  `sqrt(Gx²+Gy²)` (`RobertsMagnitude::L2`, default) or the Manhattan
  `|Gx|+|Gy|` (`L1`), clamped to `[0, 255]`. Any supported input is
  luma-collapsed first; the output is always `Gray8`. The smallest
  classic first-derivative detector — a sibling of `Edge` (Sobel) and
  `Laplacian` (second-derivative). Unlike `EdgeDetect`'s `L1`-only
  Roberts kernel, this dedicated filter defaults to the true Euclidean
  magnitude. Two factory names wired into `register()`: `roberts`,
  `roberts-cross`; the factory accepts `magnitude: "l1"|"l2"` (or the
  `l1: true` boolean shorthand). Stateless, single-frame, `O(W·H)`.

- r23: land `MaxRgb` + `MaxRgbMode` — per-pixel `max(R, G, B)` (HSV-V)
  or `min(R, G, B)` channel-collapse to greyscale. Stateless,
  branch-free, `O(W·H)`. Default output is single-plane `Gray8`; the
  `keep_format` flag preserves the input RGB / RGBA shape with all
  three colour channels equal to the picked value (RGBA alpha
  pass-through). Gray8 input is identity; YUV returns `Unsupported`
  because the operator is defined per-RGB-channel. Three new factory
  names wired into `register()`: `max-rgb`, `hsv-value` (alias —
  matches the HSV value-channel definition from Smith 1978), `min-rgb`.
  Filter count: 122 → 123 named types; factory count: 157 → 160 names.

- r22: land six new filters covering three classic global HDR tone-
  mapping operators (Reinhard 2002, Hable Uncharted-2 GDC 2010, Drago
  Eurographics 2003), a per-channel `Curves` adjustment primitive with
  three interpolation modes (Linear / Catmull-Rom 1974 / Fritsch-Carlson
  1980 monotone-cubic), a binary-mask `DistanceTransform` (Borgefors
  1986 3-4 chamfer), and `Cyanotype` (vintage blueprint colour remap).
  New filters: `Reinhard` (chroma-preserving log-average luminance
  scaling with the extended `L · (1 + L/white²) / (1 + L)` curve;
  Gray8 / RGB / RGBA), `Hable` (Uncharted-2 filmic rational-function
  curve `((x(Ax+CB)+DE) / (x(Ax+B)+DF)) - E/F` normalised so a
  configurable linear-white point lands at `1.0`; per-channel LUT;
  Gray8 / RGB / RGBA), `Drago` (adaptive logarithmic compression
  `log(Lw+1) / log(2 + 8·(Lw/Lwmax)^(log(bias)/log(0.5)))` with
  per-frame Lwmax adaptation; chroma-preserving; Gray8 / RGB / RGBA),
  `Curves` + `Curve` + `CurveInterpolation` (per-channel tonal curves
  with master + optional R / G / B overrides; Linear / CatmullRom /
  MonotoneCubic interpolants; cost `O(W·H)` via 256-LUT; Gray8 / RGB /
  RGBA + planar YUV with master curve on luma only),
  `DistanceTransform` (3-4 chamfer two-pass distance from binary mask
  with configurable `threshold` / `invert` / `scale`; emits `Gray8`;
  Gray8 input only), and `Cyanotype` (luminance-driven blend between
  shadow + highlight endpoints, defaults to Prussian blue → paper
  white; configurable endpoints, `strength`, alpha pass-through;
  Gray8 input upgraded to RGB; YUV `Unsupported`). Twelve new factory
  names wired into `register()`: `reinhard`, `tonemap-reinhard`
  (alias), `hable`, `tonemap-hable`, `uncharted2` (aliases), `drago`,
  `tonemap-drago` (alias), `curves`, `distance-transform`, `distance`
  (alias), `cyanotype`, `blueprint` (alias). Filter count: 116 → 122
  named types; factory count: 145 → 157 names.

- r21: land six new filters covering quadrant-variance edge-preserving
  smoothing, iterative anisotropic diffusion, two flavours of motion
  blur (radial-outward and rotational-around-centre), a configurable-
  azimuth relief operator, and a two-input warp driven by a colour-
  encoded vector field. New filters: `Kuwahara` (1976 quadrant-variance
  edge-preserving smoothing — splits each `(2*radius+1)²` window into
  four overlapping quadrants and writes the mean of the lowest-luma-
  variance quadrant, so flat regions still blur cleanly while step edges
  survive; Gray8 / RGB / RGBA, alpha pass-through), `AnisotropicBlur`
  (Perona-Malik 1990 anisotropic diffusion with the Lorentzian edge-
  stopping function `g(s) = 1 / (1 + (s/κ)²)`; iterative four-neighbour
  explicit-Euler — smooth areas diffuse, edges freeze; `iterations` /
  `kappa` / `lambda` knobs with `λ ≤ 0.25` enforced for stability;
  Gray8 / RGB / RGBA, alpha pass-through), `ZoomBlur` (radial outward
  "warp drive" blur sampling along the line from each pixel to a
  configurable centre with geometric step `1 - t · strength`; bilinear
  sampling, edge-clamped; Gray8 / RGB / RGBA), `RadialBlur` (rotational
  / "spin" blur around a configurable centre — samples are bilinearly
  fetched along the arc swept by ±`angle/2` around each pixel's base
  polar angle; complement to `ZoomBlur`; Gray8 / RGB / RGBA),
  `EmbossDirectional` (3×3 relief with a configurable light azimuth
  in degrees CCW from East and a `depth` multiplier; kernel weights are
  `(dx, -dy) · (cos a, sin a)`, so a 180° azimuth flip inverts the
  embossed polarity; distinct from the existing fixed-kernel `Emboss`;
  Gray8 / RGB / RGBA, alpha pass-through, + planar YUV on the luma
  plane only), and `DisplacementMap` (two-input warp — the `dst` map's
  R / G channels carry per-pixel `(dx, dy)` vectors re-centred to
  `[-0.5, 0.5]` and scaled by `scale_x` / `scale_y`; the source is
  bilinear-sampled at the perturbed coordinate; classic water-ripple /
  heat-haze / frosted-glass primitive; both inputs must share
  `(width, height, format)`; Gray8 / RGB / RGBA). Eight new factory
  names wired into `register()`: `kuwahara`, `anisotropic-blur`,
  `anisotropic` (alias), `zoom-blur`, `radial-blur`, `spin-blur`
  (alias), `emboss-directional`, `displacement-map`. Filter count:
  110 → 116 named types; factory count: 137 → 145 names.

- r20: land six new filters covering Voronoi-cell averaging, AM-screen
  halftone, arbitrary gradient remap, per-hue-band HSL adjustment,
  film cross-processing emulation, automatic global threshold, plus a
  comic-book stylise pipeline. New filters: `Crystallize`
  (Voronoi-cell averaging on a jittered point lattice — `cell_size` /
  `jitter` / deterministic `seed`; 3×3 cell-neighbourhood scan keeps
  the work `O(W·H)`; Gray8 / RGB / RGBA), `Halftone` (amplitude-
  modulated dot screening — each cell's luma drives a centred-dot
  radius `(cell/2) · sqrt(coverage)` so ink area tracks coverage;
  `ink_color` / `paper_color` configurable; Gray8 / RGB / RGBA),
  `GradientMap` + `GradientStop` (recolour by per-pixel luminance ⇒
  arbitrary `(position, RGB)` gradient sample; convenience
  constructors `duotone(...)` and `tritone(...)`; Gray8 input is
  upgraded to RGB on output; RGBA alpha preserved; distinct from
  `Heatmap` which only ships fixed built-in ramps), `SelectiveColor`
  + `HueBand` + `BandAdjust` (per-hue-band HSL shifts for Reds /
  Yellows / Greens / Cyans / Blues / Magentas at 60° spacing;
  triangular weighting across band boundaries; achromatic pixels
  pass through; RGB / RGBA only), `CrossProcess` (analogue film
  cross-processing emulation via three independent per-channel
  sigmoid S-curves — warm-biased R, neutral G, cool-biased B; folded
  into per-channel LUTs so cost is `O(W·H)`; `amount` / `warmth` /
  `contrast` knobs; Gray8 / RGB / RGBA / YUV-luma), `OtsuThreshold`
  (1979 Otsu global automatic threshold maximising inter-class
  variance; tie-breaks plateaus at their midpoint so bimodal cuts
  land between the modes; optional `invert`; emits binary `Gray8`;
  Gray8 / RGB / RGBA / planar YUV input), and `Comic` (manga /
  comic-book stylise: edge-preserving bilateral-style smooth +
  per-channel quantise for the flat fill, Sobel-on-luma + threshold
  for the ink overlay; distinct from `Toon` which skips the
  pre-smooth; `smooth_radius` / `colour_sigma` / `levels` /
  `edge_threshold` / `ink_color`; RGB / RGBA only). Twelve new
  factory names wired into `register()`: `crystallize`, `halftone`,
  `gradient-map`, `duotone` (alias), `selective-color`,
  `selective-colour` (alias), `cross-process`, `crossprocess`
  (alias), `otsu-threshold`, `otsu` (alias), `comic`, `manga`
  (alias). Filter count: 103 → 110 named types (seven new filter
  structs: `Crystallize`, `Halftone`, `GradientMap`, `SelectiveColor`,
  `CrossProcess`, `OtsuThreshold`, `Comic`; plus public companion
  types `GradientStop`, `HueBand`, `BandAdjust`); factory count:
  125 → 137 names.

- r19: land six new filters covering false-colour visualisation,
  shadow / highlight tint, per-channel posterise, cel-shading, seeded
  region fill, and two-input watermark overlay. New filters:
  `Heatmap` + `HeatmapRamp` (apply a built-in colour ramp — `Jet` /
  `Viridis` / `Plasma` / `Hot` / `Cool` / `Grayscale` — to a
  luminance-reduced source; input may be Gray8 / RGB / RGBA / planar
  YUV; output is always RGB24 or RGBA when the source was RGBA, with
  alpha preserved), `SplitTone` (independent shadow + highlight tints
  via a triangular tonal mask `w(v) = (1 - 2|v - 0.5|).max(0)` peaking
  at the extremes; `balance` biases shadow vs highlight; RGB / RGBA),
  `FloodFill` (seeded scanline flood-fill with per-channel Chebyshev
  tolerance — matching the documented `-fuzz` CLI; iterative span-fill keeps
  the work `O(W·H)` and rejects out-of-bounds seeds; Gray8 / RGB /
  RGBA), `PosterizeChannels` (per-channel posterise with independent
  `r_levels` / `g_levels` / `b_levels` and optional `alpha_levels`;
  distinct from the existing `Posterize` which collapses every channel
  to the same level count; Gray8 / RGB / RGBA), `Toon` (cel-shaded
  "cartoon" look — per-channel posterise + Sobel edge overlay with
  configurable ink colour; RGB / RGBA), and `Watermark` (two-input
  over-place of a secondary image onto the source at
  `(offset_x, offset_y)` with a `[0, 1]` `opacity` multiplier — the
  overlay shape is independent of the source and clipped on negative
  or oversize placements; straight-alpha on RGBA; the two ports must
  share `PixelFormat`). Eight new factory names wired into
  `register()`: `heatmap`, `false-color` (alias), `split-tone`,
  `flood-fill`, `posterize-channels`, `toon`, `cartoon` (alias),
  `watermark`. Filter count: 97 → 103 named types; factory count:
  117 → 125 names.

- r18: land seven new filters covering Hough-space circle detection,
  arithmetic differencing, content-aware cropping, layered shadow
  effects, additive glow, and runtime-selectable edge kernels. New
  filters: `HoughCircles` (3-D Hough accumulator indexed by
  `(radius, cx, cy)` over Sobel-magnitude voters; emits the rendered
  circle trace on `Gray8`; the radius-axis complement to the existing
  `HoughLines`), `Difference` (two-input pixel-wise `|src - dst|` —
  cheap change-detection / motion mask, no Porter–Duff coverage
  algebra; Gray8 / RGB / RGBA / planar YUV), `AutoTrim` (like `Trim`
  but picks the dominant colour via a 4-bit-per-channel histogram
  vote first, so a noisy `(0, 0)` corner sample no longer poisons the
  inferred background), `DropShadow` (soft offset shadow underlay
  composited *behind* opaque RGBA subject pixels — straight-alpha
  `over`; box-blur approximates Gaussian for cheap halos), `InnerShadow`
  (soft offset shadow rendered *inside* the subject coverage via an
  inverted-alpha mask + offset + blur), `Bloom` (Gaussian-blurred
  highlights additively composited on top of the source — emissive /
  HDR-look glow; Gray8 / RGB / RGBA), and `EdgeDetect` + `EdgeKernel`
  (runtime-selectable gradient kernel — `Sobel` / `Prewitt` / `Scharr`
  / `Roberts`; complements the fixed-Sobel `Edge`). Nine new factory
  names wired into `register()`: `hough-circles`, `auto-trim`,
  `drop-shadow`, `inner-shadow`, `bloom`, `glow` (alias), `edge-detect`,
  `edge-multi` (alias), `difference`. Filter count: 90 → 97 named
  types; factory count: 108 → 117 names.

- r17: land seven new filters covering linear-light exposure
  control, colourist tonal sliders, B&W conversion presets, and a
  flat solid-colour border. New filters: `Exposure` (EV-stop
  adjustment in linear-light space — sRGB → linear → multiply by
  `2^EV` → sRGB, folded into a single 256-entry LUT; `+1.0 EV`
  doubles captured light, `-1.0 EV` halves it; RGB / RGBA / Gray8),
  `Temperature` (warmth slider in `[-1, 1]` driving per-channel R / B
  multipliers up to ±50 % — G and alpha pass through; per-channel
  LUT so the cost is `O(W·H)` regardless of `warmth`; RGB / RGBA),
  `Vibrance` (photo-editor-style saturation boost that spares already-saturated
  pixels via `1 - s` per-pixel weighting — visually distinct from
  `Modulate`'s flat S-multiplier; RGB / RGBA only), `BwMix`
  (black-and-white conversion with per-channel weights; convenience
  constructors `red_filter()` / `green_filter()` / `blue_filter()`
  for the classic photo-filter recipes; default Rec. 601 matches
  `Grayscale`; opt-in `keep_format` flag emits grey-equalled RGB /
  RGBA instead of single-plane `Gray8`), `Clarity` (mid-frequency
  local-contrast boost via large-radius / moderate-amount unsharp
  mask — defaults `radius = 30`, `sigma = 15.0`, `amount = 0.5`,
  `threshold = 10`; delegates to `Unsharp` so YUV-luma-only / RGB-
  all-planes semantics match), `ShadowHighlight` (independent
  shadow lift + highlight recovery gated by a soft tonal mask that
  peaks at the extremes and is zero at midtone — midgrey passes
  through unchanged; RGB / RGBA / Gray8 / YUV-luma-only), and
  `BorderedFrame` (flat solid-coloured border with independent
  per-side widths; distinct from `Frame`'s 3-D bevel; Gray8 / RGB /
  RGBA — IM analogue `-bordercolor C -border WxH`). Nine new factory
  names wired into `register()`: `exposure`, `temperature`,
  `vibrance`, `bw-mix`, `black-and-white` (alias for `bw-mix`),
  `clarity`, `shadow-highlight`, `bordered-frame`, `border` (alias).
  Filter count: 83 → 90 named types; factory count: 99 → 108 names.

- r16: land seven new filters expanding generators, edge-preserving
  smoothing, and colourist tonal control. New filters: `BilateralBlur`
  (joint spatial + range Gaussian — edges are weighted by both pixel
  distance and intensity similarity, so step edges survive a heavy
  smoothing pass; alpha pass-through on RGBA; IM analogue
  `-define blur:bilateral=1` on the Gaussian path), `Canvas`
  (constant-colour generator — every output sample is the configured
  `[R, G, B, A]`; YUV chroma planes are painted neutral 128;
  `Gray8 / Rgb24 / Rgba` + planar YUV; the input frame is consumed
  only for its `pts` so `Canvas` works as a pipeline-head generator),
  `ColorBalance` (three-way ASC CDL-style per-channel `lift` /
  `gamma` / `gain` folded into a single 256-entry per-channel LUT —
  `O(W·H)` regardless of how many adjustments are enabled; alpha
  pass-through on RGBA), `GradientRadial` (radial gradient generator
  centred at `(cx, cy)` with explicit or default-half-diagonal
  `radius`; per-channel linear interpolation between an inner and
  outer colour; RGB / RGBA / Gray8), `GradientConic` (angular sweep
  generator parameterised by `(cx, cy)` + `start_angle`; `t = 0` lies
  along the angle ray and increases counter-clockwise round to 1;
  RGB / RGBA / Gray8), `GravityTranslate` (9-point compass anchor
  placement on a fixed canvas — `NorthWest` / `North` / ... /
  `SouthEast` plus `Centre`; backed by `Extent` so YUV chroma
  alignment matches; IM `-gravity` operator), and `HslShift`
  (independent additive shifts for H (degrees), S, and L (each in
  `[-1, 1]`) via the same RGB ⇄ HSL round-trip as `HslRotate`; alpha
  pass-through; RGB / RGBA only). Ten new factory names wired into
  `register()`: `bilateral-blur`, `canvas`, `gradient-radial`,
  `radial-gradient` (alias), `gradient-conic`, `conic-gradient`
  (alias), `gravity-translate`, `gravity` (alias), `color-balance`,
  `hsl-shift`. Filter count: 76 → 83 named types; factory count:
  89 → 99 names.

- r15: land six new documented-CLI-compatible filters covering colour
  transforms, photographic stylise, and adaptive thresholding. New
  filters: `HslRotate` (rotate the hue channel by N degrees via an
  RGB ⇒ HSL ⇒ rotate ⇒ RGB round-trip; achromatic greys are passed
  through; RGB / RGBA only — IM has no direct one-liner, this is a
  textbook recipe), `VignetteSoft` (raised-cosine soft vignette with
  separate inner / outer normalised radii — smoother seam than the
  Gaussian `Vignette` because both endpoints have zero derivative;
  RGB / RGBA only), `ChromaticAberration` (per-channel pixel offset
  on R and B with G untouched; convenience constructors
  `horizontal(n)` / `vertical(n)` plus explicit `(r_dx, r_dy, b_dx,
  b_dy)` overrides; RGB / RGBA only), `Pixelate` (block-average
  spatial mosaic; each `N×N` tile collapses to its mean colour;
  Gray8 / RGB / RGBA + planar YUV with luma-only pixelation),
  `ChannelMixer` (4×4 linear combination of source channels into
  destination channels plus a 4-vector offset; super-set of
  `ColorMatrix` because it also touches the alpha row; convenience
  constructors `identity()` / `sepia_classic()` / `from_color_matrix(m)`;
  RGB / RGBA only), and `AdaptiveThreshold` (local-mean-based
  threshold with a configurable `(2*radius+1)²` window and signed
  offset; separable box-sum implementation gives `O(W*H)` cost
  regardless of radius; always emits Gray8 — IM `-threshold local`).
  Seven new factory names wired into `register()`: `hsl-rotate`,
  `vignette-soft`, `chromatic-aberration`, `pixelate`, `mosaic`
  (alias for `pixelate`), `channel-mixer`, `adaptive-threshold`.
  Filter count: 70 → 76 named types; factory count: 82 → 89 names.

- r14: land six new documented-CLI-compatible filters covering edge-aware
  stylise, geometric correction, and stereo / steganography composition.
  New filters: `Sketch` (pencil-sketch stylise: directional motion blur
  + Sobel edge magnitude + invert; IM `-sketch radius,sigma,angle`),
  `Deskew` (auto-deskew via histogram-variance scoring of rotated ink
  projections then corrective rotation; IM `-deskew threshold`),
  `HoughLines` (polar Hough-transform line detection on Sobel edge
  magnitude with top-K peak picking and full-image line rendering on
  `Gray8`; IM `-hough-lines WxH`), `BarrelInverse` (inverse-polynomial
  radial distortion `r → r / (a·r³+b·r²+c·r+d)` — the pair to the
  existing forward-radial `Distort`; IM `-distort BarrelInverse
  a,b,c,d`), `Stegano` (two-input LSB-plane steganographic embed —
  stamps `src`'s configurable bit position into `dst`'s LSB per
  channel, alpha pass-through; IM `-stegano offset`), and `Stereo`
  (two-input red/cyan anaglyph: R from `src`, G/B from `dst`, alpha
  from `src`; IM `-stereo`). Six new factory names wired into
  `register()`: `sketch`, `deskew`, `hough-lines`, `barrel-inverse`,
  `stegano`, `stereo`. Filter count: 64 → 70 named types; factory
  count: 76 → 82 names.

- r13: land seven new documented-CLI-style filters: five single-input
  effects + two two-input colour-grading CLUTs. New filters:
  `BlueShift` (moonlight / scotopic-vision tint, per-pixel
  `(min/factor, min/factor, max/factor)`, IM `+blue-shift factor`),
  `Frame` (decorative bordered frame with a 3-D bevel — top / left
  highlight, bottom / right shadow — RGB / RGBA only, IM
  `-frame WxH+inner+outer-mat`), `Shade` (directional Lambertian
  relief shading from an `(azimuth, elevation)` light vector;
  optional colour pass-through `+shade` mode, IM `-shade az,el`),
  `Paint` (oil-paint stylise: per-pixel modal-bucket vote in a
  `(2*radius+1)²` window then mean-of-mode RGB, IM `-paint radius`),
  `Quantize` (uniform-grid colour quantizer: round each channel to
  one of `cbrt(N)` evenly-spaced palette entries, IM `-colors N`),
  `Clut` (two-input 1-D Colour Look-Up Table — `src` is the image,
  `dst` is the CLUT read row-major; per-channel index lookup; alpha
  pass-through, IM `-clut`), and `HaldClut` (two-input Hald CLUT
  image-as-LUT — `dst` is a `(L²)×(L²)` Hald cube; trilinear
  sampling per pixel; RGB / RGBA only, IM `-hald-clut`). Seven new
  factory names wired into `register()`: `blue-shift`, `frame`,
  `shade`, `paint`, `quantize`, `clut`, `hald-clut`. Filter count:
  57 → 64 named types; factory count: 69 → 76 names.

- r12: land seven new documented-CLI-style filters covering tonal range
  control, colour matrices, parametric pixel-function maps, and
  spectral edge detectors. New filters: `Clamp` (clamp every tone
  sample into `[low, high]` with alpha / chroma preservation, IM
  `-clamp`), `AutoLevel` (per-channel auto-stretch — independently
  fill `[0, 255]` for each of R / G / B, IM `-auto-level`),
  `ContrastStretch` (burn `black%` darkest + `white%` brightest
  pixels per channel before linear remap, IM
  `-contrast-stretch black%xwhite%`), `LinearStretch` (same algorithm
  with absolute pixel-count cut-offs, IM `-linear-stretch`),
  `ColorMatrix` (3×3 colour matrix with optional 3-vector offset,
  RGB / RGBA only, IM `-color-matrix` / `-recolor`), `Function` +
  `FunctionOp` (per-pixel mathematical map evaluated in normalised
  `[0, 1]` space — `Polynomial` / `Sinusoid` / `ArcSin` / `ArcTan`,
  IM `-function <kind> args`), `Laplacian` (3×3 second-derivative
  Laplacian → `Gray8`, IM `-laplacian`), and `Canny` (textbook
  4-step pipeline: Gaussian → Sobel + direction → non-max
  suppression → hysteresis → binary `Gray8`, IM
  `-canny RxS+L%+H%`). Nine new factory names wired into
  `register()`: `clamp`, `auto-level`, `contrast-stretch`,
  `linear-stretch`, `color-matrix`, `recolor` (alias for
  `color-matrix`), `function`, `laplacian`, `canny`. Filter count:
  50 → 57 named types; factory count: 60 → 69 names.

- r11: land five new documented-CLI-style filters plus four overlay-family
  composite operators. New filters: `Evaluate` (per-pixel arithmetic
  LUT — `Add` / `Subtract` / `Multiply` / `Divide` / `Pow` / `Max` /
  `Min` / `Set` / `And` / `Or` / `Xor` / `Threshold`, IM
  `-evaluate <op> N`), `Cycle` (modular per-channel value rotation
  `out = (src + amount) mod 256`, IM analogue `-cycle N`),
  `Statistic` (rolling-window `Median` / `Min` / `Max` / `Mean` over
  a `WxH` neighbourhood, IM `-statistic <op> WxH`), `Affine`
  (six-coefficient 2-D affine warp with bilinear resampling, IM
  `-distort Affine "sx,ry,rx,sy,tx,ty"`), and `Srt` (Scale / Rotate
  / Translate composite warp collapsing to a single 2×3 affine
  matrix, IM `-distort SRT "ox,oy sx[,sy] angle tx,ty"`). The
  `Composite` family also gains `HardLight`, `SoftLight`,
  `ColorDodge`, `ColorBurn` (PDF 1.7 §11.3.5 conventions, with
  Pegtop's smooth soft-light formula). Five new single-input
  factories wired into `register()`: `evaluate`, `cycle`,
  `statistic`, `affine`, `srt`. Four new two-input factories:
  `composite-hardlight`, `composite-softlight`,
  `composite-colordodge`, `composite-colorburn`. Filter count:
  45 → 50 named types; factory count: 51 → 60 names.

- r10: land six documented-CLI-style geometric / channel / morphology
  filters: `Roll` (circular pixel shift, IM `-roll +X+Y`), `Shave`
  (uniform border trim, IM `-shave XxY`), `Extent` (set canvas to
  `WxH+X+Y` with configurable background, IM `-extent`), `Trim`
  (auto-crop to non-background bbox with `fuzz` tolerance, IM
  `-fuzz N% -trim`), `ChannelExtract` (pull one channel out as a
  single-plane `Gray8` frame, IM `-channel <ch> -separate`), and
  `MorphologyEdge` (morphological edge / gradient operators —
  `EdgeIn`, `EdgeOut`, `EdgeMagnitude` — built on the existing
  dilate / erode primitives, IM `-morphology EdgeIn|EdgeOut|Edge`).
  Eight new factory names wired into `register()`: `roll`, `shave`,
  `extent`, `trim`, `channel-extract`, `morphology-edgein`,
  `morphology-edgeout`, `morphology-edge-magnitude`. Filter count:
  39 → 45 named types; factory count: 43 → 51 names (+8 new
  factories on top of the existing twelve `composite-<op>` ones).

- r9: rotate the `TiltShift` focus band around the image centre via a
  new `angle_degrees: f32` parameter (default `0.0` = the legacy
  horizontal band; `90.0` = vertical band; any finite angle works).
  The pre-r9 row-only fast path is kept for `angle_degrees == 0` so
  existing horizontal-band outputs stay bit-exact identical; non-zero
  angles fall back to a per-pixel `focus_weight_xy` evaluator. New
  public surface: `TiltShift::angle_degrees` field,
  `TiltShift::with_angle_degrees(angle)` builder, JSON keys
  `angle_degrees` (long) + `angle` (alias) on the `tilt-shift`
  factory.

- r9: extend `Distort` with the standard Brown-Conrady tangential
  ("decentering") coefficients `p1` and `p2`. Both default to `0.0`
  — the pre-r9 pure-radial output is bit-exact preserved when
  tangential coefficients are not supplied. Non-zero values warp the
  image off-axis (the asymmetry produced when lens elements are not
  perfectly aligned with the sensor). New public surface:
  `Distort::p1`, `Distort::p2` fields, `Distort::with_tangential(p1, p2)`
  builder, JSON keys `p1` + `p2` on the `distort` factory. Source-
  rectangle bounds checks pick up a tiny epsilon so floating-point
  round-off on identity back-maps doesn't kick on-boundary pixels
  into the background fill.

- r9: add an optional output canvas size to `Perspective` (new
  `output_size: Option<(u32, u32)>` field + `Perspective::with_output_size`
  builder; new JSON keys `output_width` + `output_height`, both
  required together). When set, the filter emits a `w × h` frame
  regardless of the input shape — pixels outside the destination
  quad's footprint receive the configured background colour. The
  `make_perspective` factory rebuilds the output port spec to the new
  shape so downstream pipeline nodes see the updated dimensions.
  Source-rectangle bounds checks pick up a tiny epsilon to keep
  floating-point round-off from kicking on-boundary back-maps into
  the background fill. Three new tests
  (`output_size_grows_canvas_and_preserves_quad_mapping`,
  `output_size_shrink_canvas_clamps_to_quad_footprint`,
  `perspective_factory_accepts_output_size_keys`,
  `perspective_factory_rejects_partial_output_size`).

- r9: extend `Charcoal` with an optional Gaussian pre-blur (new
  `radius: u32` field + `Charcoal::with_radius` builder; new JSON key
  `radius`). Default `radius = 0` is bit-exact identical to the r6
  charcoal output (no pre-blur). Larger radii thicken the strokes by
  smoothing fine texture before the Sobel pass. The pre-blur uses a
  separable Gaussian with sigma = `radius / 2` (matching `Blur`'s
  default heuristic), edge-clamped at the borders.

- r8: introduce a two-input filter contract (`TwoInputImageFilter`
  trait + `TwoInputImageFilterAdapter` `StreamFilter` shim) and land
  the Porter–Duff and arithmetic `Composite` family. Twelve operator
  variants — `Over`, `In`, `Out`, `Atop`, `Xor`, `Plus`, `Multiply`,
  `Screen`, `Overlay`, `Darken`, `Lighten`, `Difference` — each
  registered as a `composite-<op>` factory. The adapter buffers the
  most-recent frame from each input port (`0 = src`, `1 = dst`) and
  emits whenever both are in hand; mismatched input shapes are
  rejected at factory time. Operates on `Gray8` / `Rgb24` / `Rgba`
  with straight (non-premultiplied) alpha; YUV / planar / higher-bit
  formats return `Unsupported`. Each operator has a 2×2 fixture-pair
  unit test through the registered factory plus per-pixel arithmetic
  unit tests in the `composite` module. Filter count: 38 → 39 named
  types (12 new factories).
- r7: implement `Morphology` (greyscale dilate / erode with a 3×3 square
  or cross structuring element + N iterations) and `MorphologyChain`
  (open / close composition). Wires four factory names —
  `morphology-dilate`, `morphology-erode`, `morphology-open`,
  `morphology-close` — into `register()`. Supports Gray8 / Rgb24 / Rgba
  (alpha pass-through) and planar YUV; out-of-bounds taps clamp to the
  nearest edge.
- r7: implement `TiltShift` — selective Gaussian blur masked by a
  horizontal in-focus band (miniature-photography depth-of-field).
  Builds the blurred reference frame via the existing `Blur` filter
  then per-row blends `weight · sharp + (1 - weight) · blur`, where
  weight is `1.0` inside the focus band and ramps linearly to `0.0`
  across `falloff_height`. Supports Gray8 / Rgb24 / Rgba (alpha
  pass-through) / planar YUV. JSON schema: `focus_centre`,
  `focus_height`, `falloff_height` (or short aliases `centre` /
  `height` / `falloff`), plus `blur_radius` / `blur_sigma` (or short
  aliases `radius` / `sigma`).
- r7: surface `cx` / `cy` / `max_radius` (alias `max_r`) overrides
  through the JSON schema for `polar` and `depolar` factories. Also
  exposes new `Polar::with_centre` / `Polar::with_max_radius` builder
  methods (the previous defaults — image centre + farthest-corner
  radius — remain unchanged when no override is supplied).
- r7: implement `Distort` — radial-polynomial barrel / pincushion lens
  distortion. Inverse-maps each output pixel through the polynomial
  `r' = r · (1 + k1·r² + k2·r⁴)` (with `r` normalised against
  `min(w, h) / 2` by default; overridable via `with_r_norm`) then
  bilinear-samples. Convenience constructors `Distort::barrel(s)` /
  `Distort::pincushion(s)` set `k1` directly. Operates on Rgb24 / Rgba.
  Wires the `distort` factory into `register()` accepting either
  `mode` + `strength` sugar or explicit `k1` / `k2` coefficients, plus
  optional `cx`/`cy`, `r_norm`, and `background` keys.
- r7: implement `Perspective` — 4-corner perspective warp. Solves the
  3×3 homography between source and destination quads via 8×8
  Gauss-Jordan elimination, then inverse-maps every output pixel
  through `H⁻¹` with bilinear sampling. Out-of-bounds back-maps fall
  back to a configurable `with_background([R, G, B, A])` colour
  (default opaque black). Operates on Rgb24 / Rgba; rejects YUV /
  planar / higher-bit formats. Wires the `perspective` factory into
  `register()` accepting either flat 8-element or nested 4×2 corner
  arrays.
- Wire `sharpen`, `gamma`, `brightness-contrast`, `brightness`, and `contrast`
  filter factories into the runtime registry so pipeline jobs and
  oxideav-cli-convert IM-flag mapping can resolve them by name.
- Wire 16 additional filter factories into `register()`: `unsharp`,
  `threshold`, `level`, `normalize`, `posterize`, `solarize`, `flip`, `flop`,
  `rotate`, `crop`, `negate`, `sepia`, `modulate`, `grayscale`,
  `motion-blur`, and `emboss`. Output port shape is recomputed when the
  filter changes dimensions/format (`crop`, `rotate`, `grayscale` with
  `output_gray8`). One smoke test per newly-wired filter exercises the
  factory + adapter `push` path on a 4×4 fixture.
- `Crop` is now re-exported from the crate root.
- Implement four new documented-CLI-style filters and wire factories into
  `register()`: `Vignette` (Gaussian radial darkening; Rgb24/Rgba),
  `Colorize` (linear blend toward a target colour by `amount`;
  Rgb24/Rgba), `Equalize` (per-channel CDF histogram equalisation;
  Gray8/Rgb24/Rgba/YUV planar), and `AutoGamma` (geometric-mean-driven
  per-channel gamma correction; Gray8/Rgb24/Rgba/YUV planar). Alpha is
  preserved on Rgba; YUV runs only on the luma plane for Equalize /
  AutoGamma.
- Implement five more documented-CLI-style filters and wire factories into
  `register()`: `Tint` (luminance-weighted blend toward a target colour;
  Rgb24/Rgba), `SigmoidalContrast` (sigmoid-curve contrast adjustment
  via 256-entry LUT; Gray8/Rgb24/Rgba/YUV-luma), `Implode` (radial
  pinch / explode bilinear-resampled; Rgb24/Rgba), `Swirl`
  (radius-decaying rotational distortion; Rgb24/Rgba), and `Despeckle`
  (median-window edge-preserving noise reduction; Rgb24/Rgba with
  alpha pass-through). Each filter has identity-case bit-exact
  pass-through tests.
- r6: implement five new filters and wire factories into `register()`
  (six factory names; `Polar` ships under both `polar` and `depolar`):
  `Wave` (sinusoidal vertical pixel displacement; Rgb24/Rgba),
  `Spread` (random pixel perturbation with a deterministic PRNG;
  Rgb24/Rgba), `Charcoal` (Sobel-on-luma + invert ⇒ Gray8 sketch;
  Gray8/Rgb24/Rgba/YUV planar), `Convolve` (user-supplied square `N×N`
  kernel with optional bias / divisor; Gray8/Rgb24/Rgba, alpha
  pass-through on RGBA), and `Polar` / `DePolar` (Cartesian ⇄ polar
  coordinate distortion with bilinear sampling; Rgb24/Rgba).

## [0.1.1](https://github.com/OxideAV/oxideav-image-filter/compare/v0.1.0...v0.1.1) - 2026-05-06

### Other

- reframe FFI claim — HW-engine crates use OS FFI by necessity
- drop stale REGISTRARS / with_all_features intra-doc links
- drop dead `linkme` dep
- re-export __oxideav_entry from registry sub-module
- auto-register via oxideav_core::register! macro (linkme distributed slice)
- release v0.1.0

## [0.1.0](https://github.com/OxideAV/oxideav-image-filter/compare/v0.0.4...v0.1.0) - 2026-05-03

### Other

- promote to 0.1

## [0.0.4](https://github.com/OxideAV/oxideav-image-filter/compare/v0.0.3...v0.0.4) - 2026-05-03

### Other

- drop unused TimeBase imports + ignore unused let-binds in tests
- cargo fmt: pending rustfmt cleanup
- replace never-match regex with semver_check = false
- migrate to centralized OxideAV/.github reusable workflows
- stay on 0.1.x during heavy dev (semver_check=false)
- adopt slim VideoFrame/AudioFrame shape
- pin release-plz to patch-only bumps

## [0.0.3](https://github.com/OxideAV/oxideav-image-filter/compare/v0.0.2...v0.0.3) - 2026-04-25

### Other

- don't commit Cargo.lock for library crates
- drop Cargo.lock — library crate, lock causes CI drift
- add `register(&mut RuntimeContext)` + adopt image-filter factories

## [0.0.2](https://github.com/OxideAV/oxideav-image-filter/compare/v0.0.1...v0.0.2) - 2026-04-24

### Other

- rustfmt pass + README now lists all 19 filters
- add MotionBlur
- add Solarize
- fix emboss clippy warnings
- add Posterize
- add Emboss
- add Crop
- add Normalize
- add Unsharp
- add Sharpen
- add Level
- add Grayscale
- add BrightnessContrast
- add Sepia
- add Gamma
- add Modulate
- add Flop
- add Threshold
- add Flip
- add Negate
