//! Inverse transforms (H.265 8.6.4).

use crate::simd;

/// First column of the even/odd basis: entry `i` is the coefficient for the
/// angle `i * pi / 64`. All DCT matrix entries follow from it by symmetry.
#[rustfmt::skip]
const COS: [i32; 33] = [
    64, 90, 90, 90, 89, 88, 87, 85, 83, 82, 80, 78, 75, 73, 70, 67, 64,
    61, 57, 54, 50, 46, 43, 38, 36, 31, 25, 22, 18, 13, 9, 4, 0,
];

/// The 32x32 matrix. Row `k` of a smaller size N is row `k * 32 / N` of it.
pub(crate) const DCT: [[i32; 32]; 32] = {
    let mut m = [[0; 32]; 32];
    let mut k = 0;
    while k < 32 {
        let mut n = 0;
        while n < 32 {
            let angle = (2 * n + 1) * k % 128;
            let angle = if angle > 64 { 128 - angle } else { angle };
            m[k][n] = if angle > 32 { -COS[64 - angle] } else { COS[angle] };
            n += 1;
        }
        k += 1;
    }
    m
};

/// Inverse DCT of `N` values with stride `step` in the matrix, by splitting
/// off the odd rows. `used` is the number of leading inputs that may be nonzero.
#[inline]
fn idct<const N: usize>(src: &[i32; N], used: usize) -> [i32; N] {
    let mut out = [0; N];
    let mut size = N;
    // Odd parts of size N/2, N/4, ... are stored in the upper half of each range.
    let mut odd = [0; N];
    while size > 4 {
        let half = size / 2;
        let input_step = N / size;
        let row_step = 32 / size;
        for n in 0..half {
            let mut sum = 0;
            let mut k = 1;
            while k < size && k * input_step < used {
                sum += src[k * input_step] * DCT[k * row_step][n];
                k += 2;
            }
            odd[half + n] = sum;
        }
        size = half;
    }
    let s = N / 4;
    let e0 = (src[0] + src[2 * s]) * 64;
    let e1 = (src[0] - src[2 * s]) * 64;
    let o0 = src[s] * 83 + src[3 * s] * 36;
    let o1 = src[s] * 36 - src[3 * s] * 83;
    out[0] = e0 + o0;
    out[1] = e1 + o1;
    out[2] = e1 - o1;
    out[3] = e0 - o0;
    while size < N {
        for n in 0..size {
            let (e, o) = (out[n], odd[size + n]);
            // The mirrored half is written from the far end inwards, so the
            // even part must be kept until both sums are formed.
            out[2 * size - 1 - n] = e - o;
            out[n] = e + o;
        }
        size *= 2;
    }
    out
}

/// The matrix of the sine transform.
pub(crate) const DST: [[i16; 4]; 4] =
    [[29, 55, 74, 84], [74, 74, 0, -74], [84, -29, -74, 55], [55, -84, 74, -29]];

#[inline]
fn idst(s: &[i32; 4]) -> [i32; 4] {
    std::array::from_fn(|n| (0..4).map(|k| s[k] * DST[k][n] as i32).sum())
}

/// Value ranges that depend on the bit depth and on extended_precision_processing.
#[derive(Clone, Copy)]
pub(crate) struct Precision {
    /// Bits of a coefficient without its sign.
    pub coefficient_bits: u32,
    /// Final shift from intermediate values to the residual (bdShift).
    shift: u32,
}

impl Precision {
    pub fn new(bit_depth: u32, coefficient_bits: u32) -> Precision {
        // Coefficients have more than 15 bits only with extended precision,
        // which also asks for a shift of at least 11.
        let min = if coefficient_bits > 15 { 11 } else { 0 };
        Precision { coefficient_bits, shift: (20 - bit_depth).max(min) }
    }

    /// Whether coefficients and residuals fit into 16 bits.
    fn is_narrow(self) -> bool {
        self.coefficient_bits <= 15 && self.shift >= 8
    }

    /// Whether sums may need more than 32 bits.
    fn is_wide(self) -> bool {
        self.coefficient_bits > 18
    }

    pub fn clamp(self, v: i64) -> i32 {
        v.clamp(-1 << self.coefficient_bits, (1 << self.coefficient_bits) - 1) as i32
    }
}

/// Transforms columns, then rows. `columns` and `rows` bound the area that
/// holds nonzero coefficients.
#[inline]
fn inverse_2d<const N: usize>(
    coeffs: &mut [i32],
    precision: Precision,
    columns: usize,
    rows: usize,
    transform: impl Fn(&[i32; N], usize) -> [i32; N],
) {
    for x in 0..columns {
        let input: [i32; N] = std::array::from_fn(|y| coeffs[y * N + x]);
        let output = transform(&input, rows);
        for (y, v) in output.into_iter().enumerate() {
            coeffs[y * N + x] = precision.clamp(((v + 64) >> 7) as i64);
        }
    }
    let shift = precision.shift;
    let round = 1 << (shift - 1);
    for row in coeffs[..N * N].chunks_exact_mut(N) {
        let mut input = [0; N];
        input.copy_from_slice(row);
        let output = transform(&input, columns);
        for (d, v) in row.iter_mut().zip(output) {
            *d = (v + round) >> shift;
        }
    }
}

/// Replaces the scaled coefficients of a block by its residual.
pub(crate) fn inverse_dct(
    coeffs: &mut [i32],
    log2_size: u32,
    precision: Precision,
    columns: usize,
    rows: usize,
) {
    if columns == 1 && rows == 1 {
        let shift = precision.shift;
        let first = (coeffs[0] * 64 + 64) >> 7;
        coeffs[..1 << (2 * log2_size)].fill((first * 64 + (1 << (shift - 1))) >> shift);
        return;
    }
    if precision.is_narrow() && simd::inverse_dct(coeffs, log2_size, precision.shift, columns, rows)
    {
        return;
    }
    safe_dct(coeffs, log2_size, precision, columns, rows);
}

/// Like `inverse_2d` for coefficients with so many bits that sums of 32 bits
/// overflow. `matrix(k, n)` is the factor of coefficient `k` for sample `n`.
fn wide_2d(
    coeffs: &mut [i32],
    size: usize,
    precision: Precision,
    columns: usize,
    rows: usize,
    matrix: impl Fn(usize, usize) -> i64,
) {
    let mut input = [0i64; 32];
    for x in 0..columns {
        for (y, d) in input[..rows].iter_mut().enumerate() {
            *d = coeffs[y * size + x] as i64;
        }
        for y in 0..size {
            let sum: i64 = input[..rows].iter().enumerate().map(|(k, v)| v * matrix(k, y)).sum();
            coeffs[y * size + x] = precision.clamp((sum + 64) >> 7);
        }
    }
    let shift = precision.shift;
    for row in coeffs[..size * size].chunks_exact_mut(size) {
        for (d, &v) in input[..columns].iter_mut().zip(&*row) {
            *d = v as i64;
        }
        for (x, d) in row.iter_mut().enumerate() {
            let sum: i64 = input[..columns].iter().enumerate().map(|(k, v)| v * matrix(k, x)).sum();
            *d = ((sum + (1 << (shift - 1))) >> shift) as i32;
        }
    }
}

fn safe_dct(coeffs: &mut [i32], log2_size: u32, precision: Precision, columns: usize, rows: usize) {
    if precision.is_wide() {
        let size = 1 << log2_size;
        let matrix = |k: usize, n: usize| DCT[k * 32 / size][n] as i64;
        return wide_2d(coeffs, size, precision, columns, rows, matrix);
    }
    match log2_size {
        2 => inverse_2d::<4>(coeffs, precision, columns, rows, idct),
        3 => inverse_2d::<8>(coeffs, precision, columns, rows, idct),
        4 => inverse_2d::<16>(coeffs, precision, columns, rows, idct),
        _ => inverse_2d::<32>(coeffs, precision, columns, rows, idct),
    }
}

/// The 4x4 sine transform used for intra luma blocks.
pub(crate) fn inverse_dst(coeffs: &mut [i32], precision: Precision) {
    if !precision.is_narrow() || !simd::inverse_dst(coeffs, precision.shift) {
        safe_dst(coeffs, precision);
    }
}

fn safe_dst(coeffs: &mut [i32], precision: Precision) {
    if precision.is_wide() {
        return wide_2d(coeffs, 4, precision, 4, 4, |k, n| DST[k][n] as i64);
    }
    inverse_2d::<4>(coeffs, precision, 4, 4, |s, _| idst(s));
}

/// Scaling for blocks whose transform is skipped (8.6.4.2).
pub(crate) fn transform_skip(coeffs: &mut [i32], log2_size: u32, precision: Precision) {
    let Precision { shift, coefficient_bits } = precision;
    let extended = coefficient_bits > 15;
    let up = log2_size + if extended { 5.min(shift - 2) } else { 5 };
    if precision.is_wide() {
        for c in coeffs {
            *c = ((((*c as i64) << up) + (1 << (shift - 1))) >> shift) as i32;
        }
        return;
    }
    for c in coeffs {
        *c = ((*c << up) + (1 << (shift - 1))) >> shift;
    }
}

/// Direction in which residuals are coded as differences (RDPCM).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Differences {
    Horizontal,
    Vertical,
}

/// Turns differences between neighbouring residuals into residuals (8.6.6).
pub(crate) fn accumulate(residual: &mut [i32], size: usize, direction: Differences) {
    match direction {
        Differences::Horizontal => {
            for row in residual.chunks_exact_mut(size) {
                for x in 1..size {
                    row[x] += row[x - 1];
                }
            }
        }
        Differences::Vertical => {
            for i in size..residual.len() {
                residual[i] += residual[i - size];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check<const N: usize>() {
        let src: [i32; N] = std::array::from_fn(|i| (i as i32 * 7919 + 13) % 2001 - 1000);
        let fast = idct::<N>(&src, N);
        for n in 0..N {
            let direct: i32 = (0..N).map(|k| src[k] * DCT[k * 32 / N][n]).sum();
            assert_eq!(fast[n], direct, "size {N}, sample {n}");
        }
    }

    #[test]
    fn butterflies_match_the_matrix() {
        check::<4>();
        check::<8>();
        check::<16>();
        check::<32>();
    }

    #[test]
    fn vector_code_matches_safe_code() {
        let mut seed = 5u64;
        let mut random = |n: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) % n
        };
        for round in 0..2000 {
            let log2 = 2 + round % 4;
            let size = 1usize << log2;
            let (columns, rows) =
                (1 + random(size as u64) as usize, 1 + random(size as u64) as usize);
            let mut coeffs = vec![0; size * size];
            for y in 0..rows {
                for x in 0..columns {
                    coeffs[y * size + x] = match random(4) {
                        0 => [-32768, 32767][random(2) as usize],
                        1 => 0,
                        _ => random(65536) as i32 - 32768,
                    };
                }
            }
            let precision = Precision::new(8 + random(5) as u32, 15);
            let [mut a, mut b] = [coeffs.clone(), coeffs.clone()];
            if simd::inverse_dct(&mut a, log2, precision.shift, columns, rows) {
                safe_dct(&mut b, log2, precision, columns, rows);
                assert_eq!(a, b, "size {size}, {columns} x {rows} coefficients");
            }
            if log2 == 2 {
                let [mut a, mut b] = [coeffs.clone(), coeffs];
                if simd::inverse_dst(&mut a, precision.shift) {
                    safe_dst(&mut b, precision);
                    assert_eq!(a, b);
                }
            }
        }
    }

    #[test]
    fn dc_shortcut_matches() {
        for log2 in 2..=5 {
            for dc in [-32768, -77, -1, 0, 1, 63, 1234, 32767] {
                let mut a = vec![0; 1 << (2 * log2)];
                a[0] = dc;
                let mut b = a.clone();
                let precision = Precision::new(8, 15);
                inverse_dct(&mut a, log2, precision, 1, 1);
                inverse_dct(&mut b, log2, precision, 2, 2);
                assert_eq!(a, b);
            }
        }
    }
}
