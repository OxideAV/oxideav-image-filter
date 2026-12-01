//! The separable resampler as a row pipeline.
//!
//! A separable resize is two one-dimensional passes. Run over whole
//! pictures they need the source as `f32` and an intermediate picture
//! between the passes; run row by row they need a handful of rows:
//! output row `y` is a weighted sum of the few source rows its vertical
//! taps name, so a ring of those rows is all that has to be held. The
//! pipeline here reads source rows straight from the plane's storage,
//! keeps the ring, and hands each finished output row to the caller,
//! who writes it into the output plane — no picture-sized `f32` buffer
//! exists at any point.
//!
//! The two passes cost differently. The vertical pass adds whole rows
//! scaled by one weight each (contiguous, vectorised); the horizontal
//! pass gathers scattered taps per output position. Which pass runs
//! first decides how many rows the gather has to process: every source
//! row when it runs first, only the output rows when it runs second. So
//! the vertical pass goes first when that makes the total cheaper (a
//! reduction), the horizontal pass otherwise (an enlargement) — see
//! [`Separable::new`]. The order is a function of the two extents and
//! the tap counts alone, so the output does not depend on the thread
//! budget: bands of output rows are independent and each recomputes the
//! ring rows it needs.

use oxideav_core::VideoPlane;

use crate::layout::SampleKind;

/// Precomputed taps of one axis: for every output index the
/// `(source index, weight)` pairs it gathers, stored end to end (one
/// allocation for the axis, none per output position).
pub(crate) struct Contribs {
    pub(crate) taps: Vec<(u32, f32)>,
    /// `ends[k]` is one past the last tap of output index `k`.
    pub(crate) ends: Vec<usize>,
}

impl Contribs {
    /// The taps of output index `k`.
    #[inline]
    pub(crate) fn of(&self, k: usize) -> &[(u32, f32)] {
        let first = if k == 0 { 0 } else { self.ends[k - 1] };
        &self.taps[first..self.ends[k]]
    }

    /// The longest run of source indices any output index reaches over
    /// (last − first + 1), at least 1.
    fn span(&self) -> usize {
        (0..self.ends.len())
            .map(|k| {
                let t = self.of(k);
                let lo = t.iter().map(|t| t.0).min().unwrap_or(0);
                let hi = t.iter().map(|t| t.0).max().unwrap_or(0);
                (hi - lo) as usize + 1
            })
            .max()
            .unwrap_or(1)
    }
}

/// One image plane as `f32` samples: `ch` samples per position, tight
/// row-major storage.
pub(crate) struct Samples {
    pub(crate) w: usize,
    pub(crate) h: usize,
    pub(crate) ch: usize,
    pub(crate) data: Vec<f32>,
}

/// One row of the horizontal pass for `N` samples per position: every
/// output position is the weighted sum of its taps, added in tap order
/// onto what `line` holds (zero).
///
/// The sum of one position is a chain of dependent additions, so one
/// position at a time the pass runs at the latency of an addition per
/// tap. Four neighbouring positions are independent chains: they are
/// advanced together, tap by tap, which keeps every chain's own order
/// (and so every result, bit for bit) while four times as many
/// additions are in flight.
#[inline]
fn gather_row<const N: usize>(line: &mut [f32], row: &[f32], table: &Contribs) {
    let row = row.as_chunks::<N>().0;
    let out = line.as_chunks_mut::<N>().0;
    let mut k = 0;
    while k + 4 <= out.len() {
        let taps = [
            table.of(k),
            table.of(k + 1),
            table.of(k + 2),
            table.of(k + 3),
        ];
        let common = taps.iter().map(|t| t.len()).min().unwrap_or(0);
        let mut acc = [out[k], out[k + 1], out[k + 2], out[k + 3]];
        for i in 0..common {
            for (a, t) in acc.iter_mut().zip(&taps) {
                let (sx, w) = t[i];
                for (o, v) in a.iter_mut().zip(&row[sx as usize]) {
                    *o += w * *v;
                }
            }
        }
        for (a, t) in acc.iter_mut().zip(&taps) {
            for &(sx, w) in &t[common..] {
                for (o, v) in a.iter_mut().zip(&row[sx as usize]) {
                    *o += w * *v;
                }
            }
        }
        out[k..k + 4].copy_from_slice(&acc);
        k += 4;
    }
    for (px, k) in out[k..].iter_mut().zip(k..) {
        for &(sx, w) in table.of(k) {
            for (o, v) in px.iter_mut().zip(&row[sx as usize]) {
                *o += w * *v;
            }
        }
    }
}

/// The horizontal pass of one row into a zeroed `line`, then the
/// per-position divisor of an area average.
fn gather(line: &mut [f32], row: &[f32], table: &Contribs, ch: usize, div: Option<&[f32]>) {
    match ch {
        1 => gather_row::<1>(line, row, table),
        2 => gather_row::<2>(line, row, table),
        3 => gather_row::<3>(line, row, table),
        4 => gather_row::<4>(line, row, table),
        _ => {
            for (k, px) in line.chunks_exact_mut(ch).enumerate() {
                for &(sx, w) in table.of(k) {
                    let sx = sx as usize;
                    for (o, v) in px.iter_mut().zip(&row[sx * ch..sx * ch + ch]) {
                        *o += w * *v;
                    }
                }
            }
        }
    }
    if let Some(div) = div {
        for (px, len) in line.chunks_exact_mut(ch).zip(div) {
            for o in px.iter_mut() {
                *o /= len;
            }
        }
    }
}

/// Where source rows come from.
pub(crate) enum RowSource<'a> {
    /// A plane in its storage; samples are widened on the way in.
    Plane {
        plane: &'a VideoPlane,
        row_bytes: usize,
        kind: SampleKind,
    },
    /// A plane already held as `f32`.
    Floats(&'a Samples),
    /// A point-sampled view of a plane in its storage: row `y` is
    /// source row `rows[y]`, position `x` the source position at byte
    /// offset `cols[x]`.
    Picked {
        plane: &'a VideoPlane,
        kind: SampleKind,
        position_bytes: usize,
        cols: Vec<usize>,
        rows: Vec<usize>,
    },
}

impl RowSource<'_> {
    /// Source row `y` as `f32` codes into `dst`.
    #[inline]
    pub(crate) fn fetch(&self, y: usize, dst: &mut [f32]) {
        match self {
            RowSource::Plane {
                plane,
                row_bytes,
                kind,
            } => {
                let row = &plane.data[y * plane.stride..y * plane.stride + row_bytes];
                match kind {
                    SampleKind::U8 => {
                        for (d, &b) in dst.iter_mut().zip(row) {
                            *d = b as f32;
                        }
                    }
                    SampleKind::U16 { .. } => {
                        for (d, c) in dst.iter_mut().zip(row.as_chunks::<2>().0) {
                            *d = u16::from_le_bytes(*c) as f32;
                        }
                    }
                    SampleKind::F32 => {
                        for (d, c) in dst.iter_mut().zip(row.as_chunks::<4>().0) {
                            *d = f32::from_le_bytes(*c);
                        }
                    }
                }
            }
            RowSource::Floats(s) => {
                let n = s.w * s.ch;
                dst.copy_from_slice(&s.data[y * n..(y + 1) * n]);
            }
            RowSource::Picked {
                plane,
                kind,
                position_bytes,
                cols,
                rows,
            } => {
                let row = &plane.data[rows[y] * plane.stride..];
                let ch = (position_bytes / kind.bytes()).max(1);
                for (px, &c) in dst.chunks_exact_mut(ch).zip(cols) {
                    let bytes = &row[c..c + position_bytes];
                    match kind {
                        SampleKind::U8 => {
                            for (d, &b) in px.iter_mut().zip(bytes) {
                                *d = b as f32;
                            }
                        }
                        SampleKind::U16 { .. } => {
                            for (d, c) in px.iter_mut().zip(bytes.as_chunks::<2>().0) {
                                *d = u16::from_le_bytes(*c) as f32;
                            }
                        }
                        SampleKind::F32 => {
                            for (d, c) in px.iter_mut().zip(bytes.as_chunks::<4>().0) {
                                *d = f32::from_le_bytes(*c);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// What is done to a source row before it is filtered.
#[derive(Clone)]
pub(crate) struct Prep {
    /// Samples per position.
    pub(crate) ch: usize,
    /// Position of alpha among them (never transferred, the weight of a
    /// premultiplication).
    pub(crate) alpha: Option<usize>,
    /// Full-scale code of the storage (1 for float).
    pub(crate) full: f32,
    /// Decode the intensity samples to linear light.
    pub(crate) linear: Option<Transfer>,
    /// Weight the colour by coverage.
    pub(crate) premultiply: bool,
}

/// A transfer curve on the normalised scale, tabulated per code for
/// integer storage (the table holds exactly what the curve returns for
/// each code, so the lookup changes nothing but the time).
#[derive(Clone)]
pub(crate) struct Transfer {
    curve: fn(f32) -> f32,
    table: Option<std::sync::Arc<[f32]>>,
}

impl Transfer {
    /// `curve` for samples whose codes run `0..=max_code` (`None`:
    /// float samples, evaluated one by one).
    pub(crate) fn new(curve: fn(f32) -> f32, max_code: Option<u32>, full: f32) -> Self {
        let inv = 1.0 / full;
        let table = max_code.map(|m| (0..=m).map(|c| curve(c as f32 * inv) * full).collect());
        Self { curve, table }
    }

    #[inline]
    fn apply(&self, v: f32, inv: f32, full: f32) -> f32 {
        match &self.table {
            Some(t) if v >= 0.0 && v.fract() == 0.0 && (v as usize) < t.len() => t[v as usize],
            _ => (self.curve)(v * inv) * full,
        }
    }
}

impl Prep {
    /// No transfer, no weighting.
    pub(crate) fn none(ch: usize) -> Self {
        Self {
            ch,
            alpha: None,
            full: 1.0,
            linear: None,
            premultiply: false,
        }
    }

    fn is_identity(&self) -> bool {
        self.linear.is_none() && !self.premultiply
    }

    /// Prepare one row in place.
    pub(crate) fn apply(&self, row: &mut [f32]) {
        let ch = self.ch;
        let alpha = self.alpha.filter(|_| ch > 1);
        if let Some(t) = &self.linear {
            let inv = 1.0 / self.full;
            for px in row.chunks_exact_mut(ch) {
                for (c, v) in px.iter_mut().enumerate() {
                    if Some(c) != alpha {
                        *v = t.apply(*v, inv, self.full);
                    }
                }
            }
        }
        if self.premultiply
            && let Some(ai) = alpha
        {
            let inv_full = 1.0 / self.full;
            for px in row.chunks_exact_mut(ch) {
                // Scale the whole pixel, then put alpha back.
                let alpha = px[ai];
                let a = alpha * inv_full;
                for v in px.iter_mut() {
                    *v *= a;
                }
                px[ai] = alpha;
            }
        }
    }
}

/// A separable resize of one plane, ready to produce output rows.
pub(crate) struct Separable<'a> {
    source: RowSource<'a>,
    prep: Prep,
    sw: usize,
    dw: usize,
    ch: usize,
    cx: &'a Contribs,
    cy: &'a Contribs,
    /// Per-output divisors of an area average (after the weighted sum).
    div_x: Option<&'a [f32]>,
    div_y: Option<&'a [f32]>,
    vertical_first: bool,
    /// Ring capacity in rows.
    span: usize,
}

/// The scratch of one band of output rows.
pub(crate) struct Band {
    /// `span` rows: prepared source rows (vertical first) or
    /// horizontally resampled rows (horizontal first).
    ring: Vec<f32>,
    /// The source row each ring slot holds (`usize::MAX`: none).
    held: Vec<usize>,
    /// One source row.
    wide: Vec<f32>,
    /// One output row.
    out: Vec<f32>,
}

impl<'a> Separable<'a> {
    /// A resize of a `sw × sh` plane of `ch` samples per position to
    /// `dw` positions per row, `cy` naming the source rows of every
    /// output row.
    ///
    /// The pass order is chosen by cost. With `t_x`, `t_y` the mean tap
    /// counts, the gather costs about three times a vectorised
    /// row-add per tap, so
    ///
    /// ```text
    ///   horizontal first: 3·sh·dw·t_x + dh·dw·t_y
    ///   vertical first:   dh·sw·t_y   + 3·dh·dw·t_x
    /// ```
    ///
    /// and the cheaper one runs (horizontal first on a tie).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        source: RowSource<'a>,
        prep: Prep,
        (sw, sh): (usize, usize),
        dw: usize,
        ch: usize,
        cx: &'a Contribs,
        cy: &'a Contribs,
        div_x: Option<&'a [f32]>,
        div_y: Option<&'a [f32]>,
    ) -> Self {
        let dh = cy.ends.len();
        let tx = cx.taps.len() as f64 / dw.max(1) as f64;
        let ty = cy.taps.len() as f64 / dh.max(1) as f64;
        let (swf, shf, dwf, dhf) = (sw as f64, sh as f64, dw as f64, dh as f64);
        let horizontal_first = 3.0 * shf * dwf * tx + dhf * dwf * ty;
        let vertical_first = dhf * swf * ty + 3.0 * dhf * dwf * tx;
        Self {
            source,
            prep,
            sw,
            dw,
            ch,
            cx,
            cy,
            div_x,
            div_y,
            vertical_first: vertical_first < horizontal_first,
            span: cy.span(),
        }
    }

    /// Scratch for one band.
    pub(crate) fn band(&self) -> Band {
        let wide = self.sw * self.ch;
        let narrow = self.dw * self.ch;
        let cached = if self.vertical_first { wide } else { narrow };
        Band {
            ring: vec![0.0; cached * self.span],
            held: vec![usize::MAX; self.span],
            wide: vec![0.0; wide],
            out: vec![0.0; narrow],
        }
    }

    /// Output row `y` (`dw × ch` samples, in codes), valid until the
    /// next call. Rows may be asked for in any order; ascending order
    /// reuses the ring.
    pub(crate) fn row<'b>(&self, band: &'b mut Band, y: usize) -> &'b mut [f32] {
        let taps = self.cy.of(y);
        let ch = self.ch;
        let cached = if self.vertical_first {
            self.sw * ch
        } else {
            self.dw * ch
        };
        for &(sy, _) in taps {
            let sy = sy as usize;
            let slot = sy % self.span;
            if band.held[slot] == sy {
                continue;
            }
            let dst = &mut band.ring[slot * cached..(slot + 1) * cached];
            if self.vertical_first {
                self.source.fetch(sy, dst);
                self.prep.apply(dst);
            } else {
                let row: &[f32] = match &self.source {
                    // Rows already in `f32` that need no preparation
                    // are gathered where they lie.
                    RowSource::Floats(s) if self.prep.is_identity() => {
                        &s.data[sy * s.w * s.ch..(sy + 1) * s.w * s.ch]
                    }
                    source => {
                        source.fetch(sy, &mut band.wide);
                        self.prep.apply(&mut band.wide);
                        &band.wide
                    }
                };
                dst.fill(0.0);
                gather(dst, row, self.cx, ch, self.div_x);
            }
            band.held[slot] = sy;
        }
        // The vertical pass: whole rows scaled by one weight each.
        let acc: &mut [f32] = if self.vertical_first {
            &mut band.wide
        } else {
            &mut band.out
        };
        acc.fill(0.0);
        for &(sy, w) in taps {
            let slot = sy as usize % self.span;
            let row = &band.ring[slot * cached..(slot + 1) * cached];
            for (o, v) in acc.iter_mut().zip(row) {
                *o += w * *v;
            }
        }
        if let Some(div) = self.div_y {
            let len = div[y];
            for o in acc.iter_mut() {
                *o /= len;
            }
        }
        if self.vertical_first {
            band.out.fill(0.0);
            gather(&mut band.out, &band.wide, self.cx, ch, self.div_x);
        }
        &mut band.out
    }

    /// Every output row into a new [`Samples`], bands under the thread
    /// budget.
    pub(crate) fn collect(&self) -> Samples {
        let dh = self.cy.ends.len();
        let row_len = self.dw * self.ch;
        let mut data = vec![0.0f32; row_len * dh];
        crate::exec::par_bands(&mut data, row_len.max(1), |y0, rows| {
            let mut band = self.band();
            for (i, line) in rows.chunks_exact_mut(row_len.max(1)).enumerate() {
                line.copy_from_slice(self.row(&mut band, y0 + i));
            }
        });
        Samples {
            w: self.dw,
            h: dh,
            ch: self.ch,
            data,
        }
    }
}

/// A source of finished output rows in `f32` codes, one band of output
/// rows at a time.
pub(crate) trait Rows: Sync {
    /// The scratch of one band.
    type Band;
    /// Scratch for one band.
    fn band(&self) -> Self::Band;
    /// Output row `y`, valid until the next call.
    fn row<'b>(&self, band: &'b mut Self::Band, y: usize) -> &'b mut [f32];
}

impl Rows for Separable<'_> {
    type Band = Band;

    fn band(&self) -> Band {
        Separable::band(self)
    }

    fn row<'b>(&self, band: &'b mut Band, y: usize) -> &'b mut [f32] {
        Separable::row(self, band, y)
    }
}

/// The bilinear blend of the four source samples around each output
/// centre, row by row: output `(x, y)` reads the source at `((x + ½)·
/// sw/dw − ½, (y + ½)·sh/dh − ½)`, edge samples replicated.
pub(crate) struct Bilinear<'a> {
    source: RowSource<'a>,
    prep: Prep,
    sw: usize,
    sh: usize,
    dw: usize,
    ch: usize,
    scale_y: f32,
    /// Per output column: the two source columns and the blend.
    cols: Vec<(usize, usize, f32)>,
}

/// Two prepared source rows and one output row.
pub(crate) struct BilinearBand {
    rows: [Vec<f32>; 2],
    held: [usize; 2],
    out: Vec<f32>,
}

impl<'a> Bilinear<'a> {
    pub(crate) fn new(
        source: RowSource<'a>,
        prep: Prep,
        (sw, sh): (usize, usize),
        (dw, dh): (usize, usize),
        ch: usize,
    ) -> Self {
        let scale_x = sw as f32 / dw as f32;
        let cols = (0..dw)
            .map(|x| {
                let sx = (x as f32 + 0.5) * scale_x - 0.5;
                let x0 = sx.floor().clamp(0.0, (sw - 1) as f32) as usize;
                (x0, (x0 + 1).min(sw - 1), (sx - x0 as f32).clamp(0.0, 1.0))
            })
            .collect();
        Self {
            source,
            prep,
            sw,
            sh,
            dw,
            ch,
            scale_y: sh as f32 / dh as f32,
            cols,
        }
    }
}

impl Rows for Bilinear<'_> {
    type Band = BilinearBand;

    fn band(&self) -> BilinearBand {
        let wide = self.sw * self.ch;
        BilinearBand {
            rows: [vec![0.0; wide], vec![0.0; wide]],
            held: [usize::MAX; 2],
            out: vec![0.0; self.dw * self.ch],
        }
    }

    fn row<'b>(&self, band: &'b mut BilinearBand, y: usize) -> &'b mut [f32] {
        let (sh, ch) = (self.sh, self.ch);
        let sy = (y as f32 + 0.5) * self.scale_y - 0.5;
        let y0 = sy.floor().clamp(0.0, (sh - 1) as f32) as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let fy = (sy - y0 as f32).clamp(0.0, 1.0);
        // Slot by parity: consecutive rows land in different slots, so
        // stepping down one source row re-reads one row only.
        for r in [y0, y1] {
            let slot = r & 1;
            if band.held[slot] != r {
                self.source.fetch(r, &mut band.rows[slot]);
                self.prep.apply(&mut band.rows[slot]);
                band.held[slot] = r;
            }
        }
        let top = &band.rows[y0 & 1];
        let bottom = &band.rows[y1 & 1];
        for (px, &(x0, x1, fx)) in band.out.chunks_exact_mut(ch).zip(&self.cols) {
            let (a, b) = (&top[x0 * ch..x0 * ch + ch], &top[x1 * ch..x1 * ch + ch]);
            let (c, d) = (
                &bottom[x0 * ch..x0 * ch + ch],
                &bottom[x1 * ch..x1 * ch + ch],
            );
            for (i, o) in px.iter_mut().enumerate() {
                *o = a[i] * (1.0 - fx) * (1.0 - fy)
                    + b[i] * fx * (1.0 - fy)
                    + c[i] * (1.0 - fx) * fy
                    + d[i] * fx * fy;
            }
        }
        &mut band.out
    }
}

/// Mesh interpolation, row by row: each output position reads the
/// source at its centre; the four samples around that point are split
/// into two triangles along the diagonal whose ends are closer in
/// intensity and every channel is the plane through the three corners
/// of the triangle the point falls in (see [`crate::AdaptiveResize`]).
/// Channels are read by count: 1 grey, 2 grey + alpha, 3 RGB, 4 RGBA.
pub(crate) struct Mesh<'a> {
    source: RowSource<'a>,
    sw: usize,
    dw: usize,
    ch: usize,
    /// Full-scale code (1 for float): the unit of coverage.
    full: f32,
    /// Per output column / row: the two source indices and the fraction.
    cols: Vec<(usize, usize, f32)>,
    rows: Vec<(usize, usize, f32)>,
}

impl<'a> Mesh<'a> {
    pub(crate) fn new(
        source: RowSource<'a>,
        (sw, sh): (usize, usize),
        (dw, dh): (usize, usize),
        ch: usize,
        full: f32,
    ) -> Self {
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
        Self {
            source,
            sw,
            dw,
            ch,
            full,
            cols: axis(dw, sw),
            rows: axis(dh, sh),
        }
    }
}

impl Rows for Mesh<'_> {
    type Band = BilinearBand;

    fn band(&self) -> BilinearBand {
        let wide = self.sw * self.ch;
        BilinearBand {
            rows: [vec![0.0; wide], vec![0.0; wide]],
            held: [usize::MAX; 2],
            out: vec![0.0; self.dw * self.ch],
        }
    }

    fn row<'b>(&self, band: &'b mut BilinearBand, y: usize) -> &'b mut [f32] {
        let ch = self.ch;
        let (y0, y1, v) = self.rows[y];
        for r in [y0, y1] {
            let slot = r & 1;
            if band.held[slot] != r {
                self.source.fetch(r, &mut band.rows[slot]);
                band.held[slot] = r;
            }
        }
        let top = &band.rows[y0 & 1];
        let bottom = &band.rows[y1 & 1];
        let alpha = (ch == 2 || ch == 4).then_some(ch - 1);
        let luma = |p: &[f32]| -> f32 {
            if ch >= 3 {
                0.212_656 * p[0] + 0.715_158 * p[1] + 0.072_186 * p[2]
            } else {
                p[0]
            }
        };
        let vacant = 1e-6 * self.full;
        for (px, &(x0, x1, u)) in band.out.chunks_exact_mut(ch).zip(&self.cols) {
            let a = &top[x0 * ch..x0 * ch + ch];
            let b = &top[x1 * ch..x1 * ch + ch];
            let c = &bottom[x0 * ch..x0 * ch + ch];
            let d = &bottom[x1 * ch..x1 * ch + ch];
            let along_ad = (luma(a) - luma(d)).abs() < (luma(b) - luma(c)).abs();
            // The plane through the triangle's corners, as one weight
            // per corner (the fourth corner's is zero):
            //   a–d split, u ≥ v:  a + (b − a)u + (d − b)v
            //   a–d split, u < v:  a + (c − a)v + (d − c)u
            //   b–c split, u + v ≤ 1:  a + (b − a)u + (c − a)v
            //   b–c split, else:   d + (c − d)(1 − u) + (b − d)(1 − v)
            let k: [f32; 4] = if along_ad {
                if u >= v {
                    [1.0 - u, u - v, 0.0, v]
                } else {
                    [1.0 - v, 0.0, v - u, u]
                }
            } else if u + v <= 1.0 {
                [1.0 - u - v, u, v, 0.0]
            } else {
                [0.0, 1.0 - v, 1.0 - u, u + v - 1.0]
            };
            let plane = |a: f32, b: f32, c: f32, d: f32| -> f32 {
                a * k[0] + b * k[1] + c * k[2] + d * k[3]
            };
            match alpha {
                None => {
                    for (i, o) in px.iter_mut().enumerate() {
                        *o = plane(a[i], b[i], c[i], d[i]);
                    }
                }
                Some(ai) => {
                    // Colour weighted by coverage; where none reaches
                    // the pixel, the unweighted colour.
                    let cover = plane(a[ai], b[ai], c[ai], d[ai]);
                    for i in 0..ai {
                        px[i] = if cover > vacant {
                            plane(a[i] * a[ai], b[i] * b[ai], c[i] * c[ai], d[i] * d[ai]) / cover
                        } else {
                            plane(a[i], b[i], c[i], d[i])
                        };
                    }
                    px[ai] = cover;
                }
            }
        }
        &mut band.out
    }
}

/// Round one row of `f32` codes into its storage: nearest code, clamped
/// to the depth's full scale for integer words; binary32 as it is.
#[inline]
pub(crate) fn pack_row(src: &[f32], kind: SampleKind, row: &mut [u8]) {
    match kind {
        SampleKind::U8 => {
            for (d, &v) in row.iter_mut().zip(src) {
                *d = v.round().clamp(0.0, 255.0) as u8;
            }
        }
        SampleKind::U16 { bits } => {
            let max = ((1u32 << bits) - 1) as f32;
            for (d, &v) in row.as_chunks_mut::<2>().0.iter_mut().zip(src) {
                *d = (v.round().clamp(0.0, max) as u16).to_le_bytes();
            }
        }
        SampleKind::F32 => {
            for (d, &v) in row.as_chunks_mut::<4>().0.iter_mut().zip(src) {
                *d = v.to_le_bytes();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    impl Separable<'_> {
        fn with_vertical_first(mut self, on: bool) -> Self {
            self.vertical_first = on;
            self
        }
    }

    /// Box taps for an integer reduction by `n` along `len` outputs.
    fn box_taps(len: usize, n: usize) -> Contribs {
        let mut c = Contribs {
            taps: Vec::new(),
            ends: Vec::new(),
        };
        for k in 0..len {
            for i in 0..n {
                c.taps.push(((k * n + i) as u32, 1.0 / n as f32));
            }
            c.ends.push(c.taps.len());
        }
        c
    }

    /// Smooth taps with negative lobes, `t` per output, for a `src →
    /// dst` axis.
    fn lobed_taps(dst: usize, src: usize, t: usize) -> Contribs {
        let mut c = Contribs {
            taps: Vec::new(),
            ends: Vec::new(),
        };
        for k in 0..dst {
            let centre = (k as f32 + 0.5) * src as f32 / dst as f32;
            let first = (centre as isize - t as isize / 2).clamp(0, src as isize - t as isize);
            let raw: Vec<f32> = (0..t)
                .map(|i| {
                    let d = (first as f32 + i as f32 + 0.5 - centre) / (t as f32 / 2.0);
                    (1.0 - d * d) * (1.0 - 2.2 * d * d)
                })
                .collect();
            let sum: f32 = raw.iter().sum();
            for (i, w) in raw.iter().enumerate() {
                c.taps.push(((first as usize + i) as u32, w / sum));
            }
            c.ends.push(c.taps.len());
        }
        c
    }

    fn noise(w: usize, h: usize, ch: usize) -> Samples {
        let mut s = 99u32;
        let data = (0..w * h * ch)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 24) as f32
            })
            .collect();
        Samples { w, h, ch, data }
    }

    #[test]
    fn both_pass_orders_give_the_same_picture() {
        // 8-bit codes through lobed kernels, both directions of scale:
        // the two orders differ only in the order of binary32 sums, so
        // after rounding to codes almost every sample is identical and
        // none is further than one code.
        for (sw, sh, dw, dh, t) in [
            (96usize, 80usize, 31usize, 23usize, 14usize),
            (40, 30, 97, 71, 6),
        ] {
            for ch in [1usize, 3, 4, 5] {
                let src = noise(sw, sh, ch);
                let cx = lobed_taps(dw, sw, t);
                let cy = lobed_taps(dh, sh, t);
                let run = |vertical_first: bool| {
                    Separable::new(
                        RowSource::Floats(&src),
                        Prep::none(ch),
                        (sw, sh),
                        dw,
                        ch,
                        &cx,
                        &cy,
                        None,
                        None,
                    )
                    .with_vertical_first(vertical_first)
                    .collect()
                };
                let (a, b) = (run(false), run(true));
                let mut differing = 0usize;
                for (x, y) in a.data.iter().zip(&b.data) {
                    assert!((x - y).abs() < 1e-2, "{x} vs {y}");
                    let (cx, cy) = (x.round().clamp(0.0, 255.0), y.round().clamp(0.0, 255.0));
                    assert!((cx - cy).abs() <= 1.0);
                    differing += (cx != cy) as usize;
                }
                assert!(
                    differing * 1000 <= a.data.len(),
                    "{differing} of {} codes differ between the pass orders",
                    a.data.len()
                );
            }
        }
    }

    #[test]
    fn exact_box_reduction_is_the_block_mean_in_either_order_and_any_row_order() {
        let (sw, sh, n) = (24usize, 18usize, 3usize);
        let src = noise(sw, sh, 2);
        let cx = box_taps(sw / n, n);
        let cy = box_taps(sh / n, n);
        for vertical_first in [false, true] {
            let p = Separable::new(
                RowSource::Floats(&src),
                Prep::none(2),
                (sw, sh),
                sw / n,
                2,
                &cx,
                &cy,
                None,
                None,
            )
            .with_vertical_first(vertical_first);
            let all = p.collect();
            // Rows asked for out of order come out the same.
            let mut band = p.band();
            for y in [5usize, 0, 3, 3, 1, 4, 2] {
                assert_eq!(p.row(&mut band, y), &all.data[y * 16..(y + 1) * 16]);
            }
            for y in 0..sh / n {
                for x in 0..sw / n {
                    for c in 0..2 {
                        let mut sum = 0.0f32;
                        for j in 0..n {
                            for i in 0..n {
                                sum += src.data[((y * n + j) * sw + x * n + i) * 2 + c];
                            }
                        }
                        let got = all.data[(y * (sw / n) + x) * 2 + c];
                        assert!((got - sum / 9.0).abs() < 1e-3, "{got} vs {}", sum / 9.0);
                    }
                }
            }
        }
    }

    #[test]
    fn the_cheaper_pass_goes_first() {
        let src = noise(8, 8, 1);
        let order = |dw: usize, dh: usize, t: usize| {
            let cx = lobed_taps(dw, 8, t.min(8));
            let cy = lobed_taps(dh, 8, t.min(8));
            Separable::new(
                RowSource::Floats(&src),
                Prep::none(1),
                (8, 8),
                dw,
                1,
                &cx,
                &cy,
                None,
                None,
            )
            .vertical_first
        };
        assert!(order(2, 2, 8), "a reduction filters rows first");
        assert!(!order(32, 32, 4), "an enlargement gathers first");
        assert!(order(8, 2, 4), "fewer rows out: rows first");
        assert!(!order(2, 8, 4), "same rows, fewer columns: gather first");
    }

    #[test]
    fn transfer_table_holds_the_curve_per_code() {
        fn square(v: f32) -> f32 {
            v * v
        }
        let t = Transfer::new(square, Some(255), 255.0);
        for code in [0u32, 1, 17, 128, 255] {
            let direct = square(code as f32 / 255.0 * 1.0) * 255.0;
            let direct2 = square(code as f32 * (1.0 / 255.0)) * 255.0;
            let got = t.apply(code as f32, 1.0 / 255.0, 255.0);
            assert_eq!(got, direct2, "code {code} ({direct})");
        }
        // Off-table values take the curve.
        assert_eq!(
            t.apply(300.0, 1.0 / 255.0, 255.0),
            square(300.0 / 255.0) * 255.0
        );
        assert_eq!(
            t.apply(0.5, 1.0 / 255.0, 255.0),
            square(0.5 * (1.0 / 255.0)) * 255.0
        );
    }
}
