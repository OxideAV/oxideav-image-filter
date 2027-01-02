//! Rolling, edge-replicated square sums for local threshold filters.

use std::ops::{AddAssign, Mul, SubAssign};

/// Accumulate one or more quantities per input sample. Visit the output
/// in raster order, keeping just the vertical sums at each column.
/// The entering and leaving rows are contiguous. Even when the radius
/// exceeds an axis length, initialisation visits each real sample at
/// most once per axis and multiplies the extra edge copies in bulk.
pub(super) fn windows<T: Copy, A, const N: usize>(
    samples: &[T],
    width: usize,
    radius: u32,
    lift: impl Fn(T) -> [A; N],
    mut emit: impl FnMut(T, [A; N]),
) where
    A: Copy + Default + From<u32> + AddAssign + SubAssign + Mul<Output = A>,
{
    debug_assert!(width > 0 && !samples.is_empty() && samples.len().is_multiple_of(width));
    let height = samples.len() / width;
    let r = radius as usize;
    let row = |y: usize| &samples[y * width..][..width];
    let mut columns = vec![[A::default(); N]; width];

    // At y = 0 there are r copies above the image. There can also
    // be copies below it, including when both edges are the same row.
    let top = A::from(radius);
    let bottom = A::from(r.saturating_sub(height - 1) as u32);
    for ((col, &a), &b) in columns.iter_mut().zip(row(0)).zip(row(height - 1)) {
        let (a, b) = (lift(a), lift(b));
        for i in 0..N {
            col[i] = a[i] * top;
            col[i] += b[i] * bottom;
        }
    }
    for y in 0..=r.min(height - 1) {
        for (col, &v) in columns.iter_mut().zip(row(y)) {
            let v = lift(v);
            for i in 0..N {
                col[i] += v[i];
            }
        }
    }

    let right = A::from(r.saturating_sub(width - 1) as u32);
    for y in 0..height {
        if y != 0 {
            let drop = row((y - 1).saturating_sub(r));
            let add = row(y.saturating_add(r).min(height - 1));
            for ((col, &a), &b) in columns.iter_mut().zip(drop).zip(add) {
                let (a, b) = (lift(a), lift(b));
                for i in 0..N {
                    col[i] -= a[i];
                    col[i] += b[i];
                }
            }
        }
        let mut sum = [A::default(); N];
        for i in 0..N {
            sum[i] = columns[0][i] * top;
            sum[i] += columns[width - 1][i] * right;
        }
        for col in &columns[..=r.min(width - 1)] {
            for i in 0..N {
                sum[i] += col[i];
            }
        }
        for (x, &v) in row(y).iter().enumerate() {
            emit(v, sum);
            let a = &columns[x.saturating_sub(r)];
            let b = &columns[(x + 1).saturating_add(r).min(width - 1)];
            for i in 0..N {
                sum[i] -= a[i];
                sum[i] += b[i];
            }
        }
    }
}

/// Keep the existing grey buffer when no colour projection is needed.
pub(super) fn float_luma(img: crate::deep::FloatImage, weights: [f32; 3]) -> Vec<f32> {
    let channels = img.channels();
    let mut data = img.into_samples();
    if channels > 1 {
        let [r, g, b] = weights;
        for i in 0..data.len() / channels {
            let px = &data[i * channels..];
            data[i] = px[0] * r + px[1] * g + px[2] * b;
        }
        data.truncate(data.len() / channels);
    }
    data
}

/// A NaN or infinity cannot be subtracted out of a sum. Count them
/// separately only for frames that have them, so a window recovers as
/// soon as the last such sample leaves.
pub(super) fn float_windows(
    luma: &[f32],
    width: usize,
    radius: u32,
    mut emit: impl FnMut(f32, [f64; 2]),
) {
    if luma.iter().all(|v| v.is_finite()) {
        windows(
            luma,
            width,
            radius,
            |v| {
                let x = f64::from(v);
                [x, x * x]
            },
            emit,
        );
        return;
    }
    windows(
        luma,
        width,
        radius,
        |v| {
            let x = if v.is_finite() { f64::from(v) } else { 0.0 };
            [
                x,
                x * x,
                u8::from(v == f32::INFINITY) as f64,
                u8::from(v == f32::NEG_INFINITY) as f64,
                u8::from(v.is_nan()) as f64,
            ]
        },
        |v, [sum, squares, pos, neg, nan]| {
            let stats = if nan > 0.0 || (pos > 0.0 && neg > 0.0) {
                [f64::NAN; 2]
            } else if pos > 0.0 {
                [f64::INFINITY; 2]
            } else if neg > 0.0 {
                [f64::NEG_INFINITY, f64::INFINITY]
            } else {
                [sum, squares]
            };
            emit(v, stats);
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn special_values_affect_only_their_own_neighbourhood() {
        let samples = [
            f32::NAN,
            1.,
            2.,
            3.,
            f32::INFINITY,
            f32::NEG_INFINITY,
            4.,
            5.,
            6.,
        ];
        let mut sums = vec![];
        float_windows(&samples, samples.len(), 1, |_, values| sums.push(values));
        assert!(sums[0][0].is_nan() && sums[1][0].is_nan());
        assert_eq!(sums[2], [18., 42.]);
        assert_eq!(sums[3][0], f64::INFINITY);
        assert!(sums[4][0].is_nan() && sums[5][0].is_nan());
        assert_eq!(sums[6][0], f64::NEG_INFINITY);
        assert_eq!(sums[7], [45., 231.]);
        assert_eq!(sums[8], [51., 291.]);
    }
}
