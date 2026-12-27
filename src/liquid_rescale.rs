//! Content-aware rescaling by seam carving (`-liquid-rescale`).
//!
//! A *seam* is a path of one pixel per row, each within one column of
//! the pixel above. Narrowing a picture removes the seam whose removal
//! costs least, again and again; widening duplicates the cheapest seams.
//! Flat regions give way first, so detailed objects keep their shape
//! where a plain resize would squeeze them.
//!
//! The cost is the *forward energy* of Rubinstein, Shamir and Avidan
//! (2008): what a seam is charged is the intensity difference its
//! removal creates between the pixels that become neighbours, not the
//! gradient it removes. With `I` the intensity and `(i, j)` row and
//! column:
//!
//! ```text
//! C_U = |I(i, j+1) − I(i, j−1)|
//! C_L = C_U + |I(i−1, j) − I(i, j−1)|
//! C_R = C_U + |I(i−1, j) − I(i, j+1)|
//! M(i, j) = min(M(i−1, j−1) + C_L + r, M(i−1, j) + C_U, M(i−1, j+1) + C_R + r)
//! ```
//!
//! `r` is the *rigidity*, a charge on every sideways step that keeps
//! seams straighter. The cheapest seam ends at the smallest `M` of the
//! last row and is traced back up. Intensity is the Rec. 601 luma
//! weighted by coverage; neighbours past the edge repeat the edge.
//!
//! Widening by `k` columns finds the `k` cheapest disjoint seams of the
//! original (by carving them from a working copy) and inserts beside
//! each of their pixels the average of it and its right neighbour; more
//! than half the width is added in several such rounds, so the same
//! seam is not stretched into a smear. Rows are handled by the same code
//! on the transposed picture, after the columns.
//!
//! The validator binary available to this crate's tests is built without
//! its seam-carving delegate, so the operation is defined by the
//! mathematics above and held by its own properties.

use crate::deep::{self, FloatImage};
use crate::{PixelFilter, VideoStreamParams, layout};
use oxideav_core::{Error, PixelFormat, VideoFrame};

/// Content-aware resize to an exact extent by seam carving.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiquidRescale {
    /// Output width.
    pub width: u32,
    /// Output height.
    pub height: u32,
    /// The largest sideways step of a seam from one row to the next:
    /// `0` carves straight columns / rows, `1` (the default) or more
    /// lets a seam move one pixel per row.
    pub delta_x: u32,
    /// Charge on every sideways step of a seam, in intensity units
    /// (`0` by default). Larger values give straighter seams.
    pub rigidity: f32,
}

impl LiquidRescale {
    /// Rescale to exactly `width × height` (each at least 1).
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width: width.max(1),
            height: height.max(1),
            delta_x: 1,
            rigidity: 0.0,
        }
    }

    /// The extent is `geometry` resolved against a `src_width ×
    /// src_height` picture.
    pub fn for_geometry(geometry: &crate::ResizeGeometry, src_width: u32, src_height: u32) -> Self {
        let (w, h) = geometry.resolve(src_width, src_height);
        Self::new(w, h)
    }

    /// Set the largest sideways step of a seam (`0`: straight seams).
    pub fn with_delta_x(mut self, delta_x: u32) -> Self {
        self.delta_x = delta_x;
        self
    }

    /// Set the charge on sideways steps (negative values count as 0).
    pub fn with_rigidity(mut self, rigidity: f32) -> Self {
        self.rigidity = if rigidity.is_finite() {
            rigidity.max(0.0)
        } else {
            0.0
        };
        self
    }

    /// The operation on a float picture of any channel count.
    pub fn apply_float(&self, img: &FloatImage) -> FloatImage {
        if img.width() == 0 || img.height() == 0 {
            return img.clone();
        }
        let columns = self.carve_width(img, self.width);
        if columns.height() == self.height {
            return columns;
        }
        let turned = transpose(&columns);
        transpose(&self.carve_width(&turned, self.height))
    }

    /// `img` brought to `target` columns.
    fn carve_width(&self, img: &FloatImage, target: u32) -> FloatImage {
        let mut current = img.clone();
        while current.width() != target {
            let w = current.width();
            current = if target < w {
                let seams = self.seams(&current, (w - target) as usize);
                remove(&current, &seams)
            } else {
                // At most half the width per round.
                let add = (target - w).min(w.div_ceil(2));
                let seams = self.seams(&current, add as usize);
                insert(&current, &seams)
            };
        }
        current
    }

    /// The `count` cheapest disjoint seams of `img`, as a mask over its
    /// pixels (`true`: on a seam), found by carving them one after the
    /// other from a working copy of the intensity.
    fn seams(&self, img: &FloatImage, count: usize) -> Vec<bool> {
        let (w, h) = (img.width() as usize, img.height() as usize);
        let count = count.min(w.saturating_sub(1));
        let ch = img.channels();
        // Coverage-weighted luma, and each working pixel's original column.
        let mut grey: Vec<f32> = img
            .samples()
            .chunks_exact(ch)
            .map(|p| match ch {
                2 => p[0] * p[1],
                4 => FloatImage::luma(&p[..3]) * p[3],
                _ => FloatImage::luma(p),
            })
            .collect();
        let mut column: Vec<u32> = (0..h).flat_map(|_| 0..w as u32).collect();
        let mut mask = vec![false; w * h];
        let mut cost = vec![0.0f32; w * h];
        let mut from = vec![0i8; w * h];
        let mut live = w;
        let straight = self.delta_x == 0;
        for _ in 0..count {
            let path = if straight {
                straight_seam(&grey, w, live, h)
            } else {
                cheapest_seam(&grey, w, live, h, self.rigidity, &mut cost, &mut from)
            };
            for (y, &x) in path.iter().enumerate() {
                let row = y * w;
                mask[row + column[row + x] as usize] = true;
                grey.copy_within(row + x + 1..row + live, row + x);
                column.copy_within(row + x + 1..row + live, row + x);
            }
            live -= 1;
        }
        mask
    }
}

/// The column whose removal joins the least different neighbours, as a
/// seam (the same position in every row). `stride` is the buffer's row
/// length, `live` the columns still in use.
fn straight_seam(grey: &[f32], stride: usize, live: usize, h: usize) -> Vec<usize> {
    let mut best = (f32::INFINITY, 0usize);
    for x in 0..live {
        let (l, r) = (x.saturating_sub(1), (x + 1).min(live - 1));
        let total: f32 = (0..h)
            .map(|y| (grey[y * stride + r] - grey[y * stride + l]).abs())
            .sum();
        if total < best.0 {
            best = (total, x);
        }
    }
    vec![best.1; h]
}

/// The seam of least forward energy: its column in each row, top to
/// bottom. `cost` and `from` are scratch of `stride × h`.
fn cheapest_seam(
    grey: &[f32],
    stride: usize,
    live: usize,
    h: usize,
    rigidity: f32,
    cost: &mut [f32],
    from: &mut [i8],
) -> Vec<usize> {
    let last = live - 1;
    for (x, c) in cost[..live].iter_mut().enumerate() {
        let (l, r) = (x.saturating_sub(1), (x + 1).min(last));
        *c = (grey[r] - grey[l]).abs();
    }
    for y in 1..h {
        let (above, here) = cost.split_at_mut(y * stride);
        let above = &above[(y - 1) * stride..(y - 1) * stride + live];
        let here = &mut here[..live];
        let row = &grey[y * stride..y * stride + live];
        let up = &grey[(y - 1) * stride..(y - 1) * stride + live];
        let steps = &mut from[y * stride..y * stride + live];
        for x in 0..live {
            let (l, r) = (x.saturating_sub(1), (x + 1).min(last));
            let across = (row[r] - row[l]).abs();
            let mut best = above[x] + across;
            let mut step = 0i8;
            if x > 0 {
                let c = above[x - 1] + across + (up[x] - row[l]).abs() + rigidity;
                if c < best {
                    best = c;
                    step = -1;
                }
            }
            if x < last {
                let c = above[x + 1] + across + (up[x] - row[r]).abs() + rigidity;
                if c < best {
                    best = c;
                    step = 1;
                }
            }
            here[x] = best;
            steps[x] = step;
        }
    }
    let end = &cost[(h - 1) * stride..(h - 1) * stride + live];
    let mut x = (0..live)
        .min_by(|&a, &b| end[a].total_cmp(&end[b]))
        .unwrap_or(0);
    let mut path = vec![0usize; h];
    for y in (0..h).rev() {
        path[y] = x;
        if y > 0 {
            x = (x as isize + from[y * stride + x] as isize) as usize;
        }
    }
    path
}

/// `img` without its masked pixels (the same number in every row).
fn remove(img: &FloatImage, mask: &[bool]) -> FloatImage {
    let (w, h, ch) = (img.width() as usize, img.height() as usize, img.channels());
    let gone = mask[..w].iter().filter(|&&m| m).count();
    let mut data = Vec::with_capacity((w - gone) * h * ch);
    for (px, &m) in img.samples().chunks_exact(ch).zip(mask) {
        if !m {
            data.extend_from_slice(px);
        }
    }
    FloatImage::from_samples((w - gone) as u32, h as u32, ch, data)
        .expect("every row loses the same number of pixels")
}

/// `img` with, after each masked pixel, the average of that pixel and
/// its right neighbour (colour averaged by coverage).
fn insert(img: &FloatImage, mask: &[bool]) -> FloatImage {
    let (w, h, ch) = (img.width() as usize, img.height() as usize, img.channels());
    let added = mask[..w].iter().filter(|&&m| m).count();
    let alpha = matches!(ch, 2 | 4);
    let mut data = Vec::with_capacity((w + added) * h * ch);
    let src = img.samples();
    for y in 0..h {
        for x in 0..w {
            let at = (y * w + x) * ch;
            let px = &src[at..at + ch];
            data.extend_from_slice(px);
            if !mask[y * w + x] {
                continue;
            }
            let right = if x + 1 < w {
                &src[at + ch..at + 2 * ch]
            } else {
                px
            };
            if alpha {
                let (a, b) = (px[ch - 1], right[ch - 1]);
                let sum = a + b;
                for c in 0..ch - 1 {
                    data.push(if sum > 0.0 {
                        (px[c] * a + right[c] * b) / sum
                    } else {
                        0.5 * (px[c] + right[c])
                    });
                }
                data.push(0.5 * sum);
            } else {
                data.extend(px.iter().zip(right).map(|(p, q)| 0.5 * (p + q)));
            }
        }
    }
    FloatImage::from_samples((w + added) as u32, h as u32, ch, data)
        .expect("every row gains the same number of pixels")
}

/// Rows and columns exchanged.
fn transpose(img: &FloatImage) -> FloatImage {
    let (w, h, ch) = (img.width() as usize, img.height() as usize, img.channels());
    let src = img.samples();
    let mut data = vec![0.0f32; src.len()];
    for y in 0..h {
        for x in 0..w {
            let (a, b) = ((y * w + x) * ch, (x * h + y) * ch);
            data[b..b + ch].copy_from_slice(&src[a..a + ch]);
        }
    }
    FloatImage::from_samples(h as u32, w as u32, ch, data).expect("same sample count")
}

impl PixelFilter for LiquidRescale {
    fn accepted_formats(&self) -> &'static [PixelFormat] {
        layout::PACKED_8BIT_DEEP
    }

    fn apply_pixels(
        &self,
        input: &VideoFrame,
        params: VideoStreamParams,
    ) -> Result<VideoFrame, Error> {
        deep::run_any(input, params, |img| Ok(self.apply_float(&img)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grey(w: u32, h: u32, f: impl Fn(u32, u32) -> f32) -> FloatImage {
        let mut data = Vec::new();
        for y in 0..h {
            for x in 0..w {
                data.push(f(x, y));
            }
        }
        FloatImage::from_samples(w, h, 1, data).unwrap()
    }

    /// Deterministic texture in `[0, 1)`.
    fn noise(x: u32, y: u32) -> f32 {
        let mut v = x.wrapping_mul(0x9e37_79b1) ^ y.wrapping_mul(0x85eb_ca6b);
        v ^= v >> 15;
        v = v.wrapping_mul(0x2c1b_3c6d);
        v ^= v >> 12;
        (v & 0xffff) as f32 / 65536.0
    }

    #[test]
    fn extent_is_exact_in_every_direction() {
        let img = grey(20, 14, noise);
        for (w, h) in [
            (20, 14),
            (13, 14),
            (20, 9),
            (11, 8),
            (31, 14),
            (20, 30),
            (47, 33),
            (9, 25),
            (1, 1),
        ] {
            let out = LiquidRescale::new(w, h).apply_float(&img);
            assert_eq!((out.width(), out.height()), (w, h));
        }
        let same = LiquidRescale::new(20, 14).apply_float(&img);
        assert_eq!(same.samples(), img.samples());
    }

    #[test]
    fn a_flat_picture_stays_flat() {
        let img = FloatImage::from_samples(12, 9, 3, [0.3, 0.6, 0.9].repeat(108)).unwrap();
        for (w, h) in [(7, 9), (12, 5), (19, 14)] {
            let out = LiquidRescale::new(w, h).apply_float(&img);
            for p in out.samples().as_chunks::<3>().0 {
                assert_eq!(*p, [0.3, 0.6, 0.9]);
            }
        }
    }

    /// A textured block on a flat ground: narrowing by no more than the
    /// ground's width takes only ground, so the block survives sample
    /// for sample — where a plain resize would squeeze it.
    #[test]
    fn narrowing_takes_the_flat_ground_and_keeps_the_object() {
        let block = |x: u32, y: u32| (10..22).contains(&x) && (4..16).contains(&y);
        let img = grey(40, 20, |x, y| {
            if block(x, y) {
                0.25 + 0.75 * noise(x, y)
            } else {
                0.1
            }
        });
        let out = LiquidRescale::new(26, 20).apply_float(&img);
        assert_eq!((out.width(), out.height()), (26, 20));
        for y in 4..16u32 {
            let row: Vec<f32> = (0..26).map(|x| out.pixel(x, y)[0]).collect();
            let kept: Vec<f32> = row.iter().copied().filter(|&v| v != 0.1).collect();
            let want: Vec<f32> = (10..22).map(|x| img.pixel(x, y)[0]).collect();
            assert_eq!(kept, want, "row {y}");
        }
        // Rows outside the block are ground only.
        for y in (0..4).chain(16..20) {
            assert!((0..26).all(|x| out.pixel(x, y)[0] == 0.1));
        }
    }

    #[test]
    fn widening_adds_ground_and_keeps_the_object() {
        let block = |x: u32, y: u32| (10..22).contains(&x) && (4..16).contains(&y);
        let img = grey(40, 20, |x, y| {
            if block(x, y) {
                0.25 + 0.75 * noise(x, y)
            } else {
                0.1
            }
        });
        let out = LiquidRescale::new(52, 20).apply_float(&img);
        for y in 4..16u32 {
            let kept: Vec<f32> = (0..52)
                .map(|x| out.pixel(x, y)[0])
                .filter(|&v| v != 0.1)
                .collect();
            let want: Vec<f32> = (10..22).map(|x| img.pixel(x, y)[0]).collect();
            assert_eq!(kept, want, "row {y}");
        }
        // More than half the width again: still exact extent, values in range.
        let wide = LiquidRescale::new(100, 20).apply_float(&img);
        assert_eq!(wide.width(), 100);
        assert!(wide.samples().iter().all(|v| (0.1..=1.0).contains(v)));
    }

    /// A seam bends round an obstacle only when it may step sideways.
    #[test]
    fn straight_seams_remove_whole_columns() {
        // Two textured blocks, top-left and bottom-right, overlapping in
        // their columns: no column is free of both, but a path through
        // the flat rows between them is.
        let object = |x: u32, y: u32| (x < 13 && y < 8) || (x >= 11 && y >= 16);
        let img = grey(24, 24, |x, y| {
            if object(x, y) {
                0.25 + 0.75 * noise(x, y)
            } else {
                0.1
            }
        });
        let straight = LiquidRescale::new(23, 24).with_delta_x(0).apply_float(&img);
        // One column is gone: every row equals the source row with the
        // same position deleted.
        let fits = |k: usize, y: u32| {
            (0..23usize).all(|x| {
                let sx = if x < k { x } else { x + 1 };
                straight.pixel(x as u32, y)[0] == img.pixel(sx as u32, y)[0]
            })
        };
        assert!((0..24usize).any(|k| (0..24u32).all(|y| fits(k, y))));
        // Free seams go round both blocks; straight cuts cannot.
        let textured = |o: &FloatImage| o.samples().iter().filter(|&&v| v != 0.1).count();
        let free = LiquidRescale::new(21, 24).apply_float(&img);
        let cut = LiquidRescale::new(21, 24).with_delta_x(0).apply_float(&img);
        assert_eq!(textured(&free), textured(&img));
        assert!(textured(&cut) < textured(&img));
    }

    #[test]
    fn rigidity_straightens_seams() {
        let img = grey(30, 30, noise);
        let bends = |r: f32| {
            let f = LiquidRescale::new(29, 30).with_rigidity(r);
            let mask = f.seams(&img, 1);
            let xs: Vec<usize> = (0..30)
                .map(|y| (0..30).find(|&x| mask[y * 30 + x]).unwrap())
                .collect();
            xs.windows(2).filter(|p| p[0] != p[1]).count()
        };
        assert!(bends(0.0) > 0);
        assert_eq!(bends(1e6), 0);
        assert!(bends(0.3) <= bends(0.0));
    }

    #[test]
    fn transparent_pixels_do_not_colour_inserted_ones() {
        // Left half opaque red, right half transparent green.
        let mut data = Vec::new();
        for _y in 0..6 {
            for x in 0..8 {
                data.extend(if x < 4 {
                    [1.0, 0.0, 0.0, 1.0]
                } else {
                    [0.0, 1.0, 0.0, 0.0]
                });
            }
        }
        let img = FloatImage::from_samples(8, 6, 4, data).unwrap();
        let out = LiquidRescale::new(12, 6).apply_float(&img);
        for p in out.samples().as_chunks::<4>().0 {
            assert!(p[3] == 0.0 || (p[0] == 1.0 && p[1] == 0.0), "{p:?}");
        }
    }

    #[test]
    fn eight_bit_frames_keep_their_layout() {
        use crate::ImageFilter;
        use oxideav_core::VideoPlane;
        let params = VideoStreamParams {
            format: PixelFormat::Rgb24,
            width: 16,
            height: 10,
        };
        let data: Vec<u8> = (0..16 * 10 * 3).map(|i| (i * 7 % 251) as u8).collect();
        let frame = VideoFrame {
            pts: Some(3),
            planes: vec![VideoPlane { stride: 48, data }],
        };
        let out = LiquidRescale::new(11, 7).apply(&frame, params).unwrap();
        assert_eq!(out.pts, Some(3));
        assert_eq!(out.planes[0].data.len(), 11 * 7 * 3);
    }
}
