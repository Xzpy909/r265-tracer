//! Inverse transforms (H.265 8.6.4).

/// First column of the even/odd basis: entry `i` is the coefficient for the
/// angle `i * pi / 64`. All DCT matrix entries follow from it by symmetry.
#[rustfmt::skip]
const COS: [i32; 33] = [
    64, 90, 90, 90, 89, 88, 87, 85, 83, 82, 80, 78, 75, 73, 70, 67, 64,
    61, 57, 54, 50, 46, 43, 38, 36, 31, 25, 22, 18, 13, 9, 4, 0,
];

/// The 32x32 matrix. Row `k` of a smaller size N is row `k * 32 / N` of it.
const DCT: [[i32; 32]; 32] = {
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

#[inline]
fn idst(s: &[i32; 4]) -> [i32; 4] {
    [
        29 * s[0] + 74 * s[1] + 84 * s[2] + 55 * s[3],
        55 * s[0] + 74 * s[1] - 29 * s[2] - 84 * s[3],
        74 * s[0] - 74 * s[2] + 74 * s[3],
        84 * s[0] - 74 * s[1] + 55 * s[2] - 29 * s[3],
    ]
}

/// Transforms columns, then rows. `columns` and `rows` bound the area that
/// holds nonzero coefficients.
#[inline]
fn inverse_2d<const N: usize>(
    coeffs: &mut [i32],
    bit_depth: u32,
    columns: usize,
    rows: usize,
    transform: impl Fn(&[i32; N], usize) -> [i32; N],
) {
    for x in 0..columns {
        let input: [i32; N] = std::array::from_fn(|y| coeffs[y * N + x]);
        let output = transform(&input, rows);
        for (y, v) in output.into_iter().enumerate() {
            coeffs[y * N + x] = ((v + 64) >> 7).clamp(-32768, 32767);
        }
    }
    let shift = 20 - bit_depth;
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
    bit_depth: u32,
    columns: usize,
    rows: usize,
) {
    if columns == 1 && rows == 1 {
        let shift = 20 - bit_depth;
        let first = (coeffs[0] * 64 + 64) >> 7;
        coeffs[..1 << (2 * log2_size)].fill((first * 64 + (1 << (shift - 1))) >> shift);
        return;
    }
    match log2_size {
        2 => inverse_2d::<4>(coeffs, bit_depth, columns, rows, idct),
        3 => inverse_2d::<8>(coeffs, bit_depth, columns, rows, idct),
        4 => inverse_2d::<16>(coeffs, bit_depth, columns, rows, idct),
        _ => inverse_2d::<32>(coeffs, bit_depth, columns, rows, idct),
    }
}

/// The 4x4 sine transform used for intra luma blocks.
pub(crate) fn inverse_dst(coeffs: &mut [i32], bit_depth: u32) {
    inverse_2d::<4>(coeffs, bit_depth, 4, 4, |s, _| idst(s));
}

/// Scaling for 4x4 blocks whose transform is skipped (8.6.4.2).
pub(crate) fn transform_skip(coeffs: &mut [i32], bit_depth: u32) {
    let shift = 20 - bit_depth;
    for c in &mut coeffs[..16] {
        *c = ((*c << 7) + (1 << (shift - 1))) >> shift;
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
    fn dc_shortcut_matches() {
        for log2 in 2..=5 {
            for dc in [-32768, -77, -1, 0, 1, 63, 1234, 32767] {
                let mut a = vec![0; 1 << (2 * log2)];
                a[0] = dc;
                let mut b = a.clone();
                inverse_dct(&mut a, log2, 8, 1, 1);
                inverse_dct(&mut b, log2, 8, 2, 2);
                assert_eq!(a, b);
            }
        }
    }
}
