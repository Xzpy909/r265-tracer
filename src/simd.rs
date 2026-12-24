//! Vector instructions for the slowest loops, chosen at run time.
//!
//! This is the only module with `unsafe` code. Each function does the same as
//! a safe one elsewhere, and returns false if the processor lacks the
//! instructions, so that the caller falls back to that one. Tests compare
//! both. Without the feature `simd`, there is only the safe code.
//!
//! What makes the code `unsafe` is that the compiler cannot check two things:
//! that the processor has AVX2, which the functions at the top make sure of,
//! and that memory accesses stay in bounds, which `load` and `store` ensure by
//! taking slices of the right length.

#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
pub(crate) use fallback::*;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) use x86::*;

/// A block for an interpolation filter, which begins at the first sample that
/// the filter needs.
#[cfg_attr(not(all(feature = "simd", target_arch = "x86_64")), allow(dead_code))]
pub(crate) struct Block<'a, T> {
    pub src: &'a [T],
    pub stride: usize,
    /// Width of the output, a multiple of 8.
    pub width: usize,
    /// Filter coefficients, 4 or 8.
    pub taps: &'a [i16],
    /// How far sums are shifted to the right.
    pub shift: u32,
    /// What is subtracted after that.
    pub offset: i16,
}

/// How to turn the results of the interpolation filters into samples.
pub(crate) struct Output<'a> {
    /// Results for one or both lists; the second is empty if there is only one.
    pub sums: [&'a [i16]; 2],
    pub sums_stride: usize,
    pub width: usize,
    pub height: usize,
    /// How far sums are shifted to the right, with rounding.
    pub shift: u32,
    /// What is added after that.
    pub offset: i16,
    /// Largest sample.
    pub max: i16,
}

#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
mod fallback {
    use super::{Block, Output};

    pub(crate) fn inverse_dct(_: &mut [i32], _: u32, _: u32, _: usize, _: usize) -> bool {
        false
    }

    pub(crate) fn inverse_dst(_: &mut [i32], _: u32) -> bool {
        false
    }

    pub(crate) fn add_residual(_: &mut [u16], _: usize, _: &[i32], _: usize, _: i16) -> bool {
        false
    }

    pub(crate) fn output(_: &Output, _: &mut [u16], _: usize) -> bool {
        false
    }

    pub(crate) fn rows_of_bytes(_: &Block<u8>, _: &mut [i16]) -> bool {
        false
    }

    pub(crate) fn rows_of_words(_: &Block<u16>, _: &mut [i16]) -> bool {
        false
    }

    pub(crate) fn columns_of_bytes(_: &Block<u8>, _: &mut [i16]) -> bool {
        false
    }

    pub(crate) fn columns_of_words(_: &Block<u16>, _: &mut [i16]) -> bool {
        false
    }

    pub(crate) fn columns_of_sums(_: &Block<i16>, _: &mut [i16]) -> bool {
        false
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
// Newer compilers accept more of this without `unsafe` than older ones.
#[allow(unsafe_code, unused_unsafe)]
#[allow(clippy::needless_range_loop)]
mod x86 {
    use super::{Block, Output};
    use crate::transform::{DCT, DST};
    use std::arch::x86_64::*;

    /// Calls a function for blocks if the processor has AVX2, with the number
    /// of filter coefficients as constant.
    macro_rules! dispatch {
        ($name:ident, $sample:ty, $function:ident) => {
            pub(crate) fn $name(block: &Block<$sample>, out: &mut [i16]) -> bool {
                if !is_x86_feature_detected!("avx2") {
                    return false;
                }
                // SAFETY: The processor has AVX2.
                unsafe {
                    match block.taps.len() {
                        8 => $function::<8, $sample>(block, out),
                        _ => $function::<4, $sample>(block, out),
                    }
                }
                true
            }
        };
    }

    dispatch!(rows_of_bytes, u8, byte_rows);
    dispatch!(rows_of_words, u16, word_rows);
    dispatch!(columns_of_bytes, u8, byte_columns);
    dispatch!(columns_of_words, u16, word_columns);
    dispatch!(columns_of_sums, i16, word_columns);

    pub(crate) fn output(output: &Output, out: &mut [u16], stride: usize) -> bool {
        if !is_x86_feature_detected!("avx2") {
            return false;
        }
        // SAFETY: The processor has AVX2.
        unsafe {
            if output.sums[1].is_empty() {
                output_rows::<false>(output, out, stride);
            } else {
                output_rows::<true>(output, out, stride);
            }
        }
        true
    }

    /// Integers that vectors can be read from.
    trait Word: Copy {}
    impl Word for u16 {}
    impl Word for i16 {}
    trait Byte: Copy {}
    impl Byte for u8 {}

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load<T: Word>(src: &[T], at: usize) -> __m256i {
        let src = &src[at..at + 16];
        // SAFETY: 16 values of 16 bits are 32 bytes.
        unsafe { _mm256_loadu_si256(src.as_ptr().cast()) }
    }

    /// Loads 8 values into the lower half.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load_half<T: Word>(src: &[T], at: usize) -> __m256i {
        let src = &src[at..at + 8];
        // SAFETY: 8 values of 16 bits are 16 bytes.
        unsafe { _mm256_castsi128_si256(_mm_loadu_si128(src.as_ptr().cast())) }
    }

    /// Loads 16 values, or 8 if `FULL` is not set.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load_some<const FULL: bool, T: Word>(src: &[T], at: usize) -> __m256i {
        // SAFETY: The caller has made sure of AVX2.
        unsafe {
            if FULL {
                load(src, at)
            } else {
                load_half(src, at)
            }
        }
    }

    /// Stores 16 values, or 8 if `FULL` is not set.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn store<const FULL: bool>(out: &mut [i16], at: usize, v: __m256i) {
        let out = &mut out[at..at + if FULL { 16 } else { 8 }];
        // SAFETY: The slice has as many bytes as each instruction writes.
        unsafe {
            if FULL {
                _mm256_storeu_si256(out.as_mut_ptr().cast(), v);
            } else {
                _mm_storeu_si128(out.as_mut_ptr().cast(), _mm256_castsi256_si128(v));
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load_8_bytes<T: Byte>(src: &[T], at: usize) -> __m128i {
        let src = &src[at..at + 8];
        // SAFETY: The instruction reads 8 bytes.
        unsafe { _mm_loadl_epi64(src.as_ptr().cast()) }
    }

    /// Two neighbouring coefficients as pairs of 16 bits.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn word_pair(taps: &[i16], k: usize) -> __m256i {
        // SAFETY: The caller has made sure of AVX2.
        unsafe { _mm256_set1_epi32((taps[k] as u16 as u32 | (taps[k + 1] as u32) << 16) as i32) }
    }

    /// Two neighbouring coefficients as pairs of 8 bits.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn byte_pair(taps: &[i16], k: usize) -> __m256i {
        // SAFETY: The caller has made sure of AVX2.
        unsafe { _mm256_set1_epi16(taps[k] & 255 | taps[k + 1] << 8) }
    }

    /// Filters rows of 8-bit samples. Nothing is shifted.
    #[target_feature(enable = "avx2")]
    unsafe fn byte_rows<const TAPS: usize, T: Byte>(block: &Block<T>, out: &mut [i16]) {
        let &Block { src, stride, width, taps, offset, .. } = block;
        // SAFETY: The caller has made sure of AVX2.
        unsafe {
            let offset = _mm256_set1_epi16(offset);
            // Each half holds the 8 samples from the first tap on and the 8
            // from the last tap on. Shuffles collect those for a pair of taps.
            let mut shuffles = [_mm256_setzero_si256(); 4];
            let mut factors = [_mm256_setzero_si256(); 4];
            for k in 0..TAPS / 2 {
                let mut bytes = [0u8; 16];
                for (i, byte) in bytes.iter_mut().enumerate() {
                    let at = i / 2 + 2 * k + i % 2;
                    *byte = if at < 8 { at } else { at + 9 - TAPS } as u8;
                }
                shuffles[k] = _mm256_broadcastsi128_si256(_mm_loadu_si128(bytes.as_ptr().cast()));
                factors[k] = byte_pair(taps, 2 * k);
            }
            for (line, row) in out.chunks_exact_mut(width).zip(src.chunks(stride)) {
                for x in (0..width).step_by(16) {
                    let last = TAPS - 1;
                    let low = _mm_unpacklo_epi64(load_8_bytes(row, x), load_8_bytes(row, x + last));
                    let full = x + 16 <= width;
                    let samples = if full {
                        let x = x + 8;
                        let high =
                            _mm_unpacklo_epi64(load_8_bytes(row, x), load_8_bytes(row, x + last));
                        _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(low), high)
                    } else {
                        _mm256_castsi128_si256(low)
                    };
                    let mut sum = _mm256_setzero_si256();
                    for k in 0..TAPS / 2 {
                        let pairs = _mm256_shuffle_epi8(samples, shuffles[k]);
                        sum = _mm256_add_epi16(sum, _mm256_maddubs_epi16(pairs, factors[k]));
                    }
                    let sum = _mm256_sub_epi16(sum, offset);
                    if full {
                        store::<true>(line, x, sum);
                    } else {
                        store::<false>(line, x, sum);
                    }
                }
            }
        }
    }

    /// Filters columns of 8-bit samples. Nothing is shifted.
    #[target_feature(enable = "avx2")]
    unsafe fn byte_columns<const TAPS: usize, T: Byte>(block: &Block<T>, out: &mut [i16]) {
        let &Block { src, stride, width, taps, offset, .. } = block;
        // SAFETY: The caller has made sure of AVX2.
        unsafe {
            let offset = _mm256_set1_epi16(offset);
            let mut factors = [_mm256_setzero_si256(); 4];
            for k in 0..TAPS / 2 {
                factors[k] = byte_pair(taps, 2 * k);
            }
            for (y, line) in out.chunks_exact_mut(width).enumerate() {
                let src = &src[y * stride..];
                for x in (0..width).step_by(16) {
                    let full = x + 16 <= width;
                    let mut sum = _mm256_setzero_si256();
                    for k in 0..TAPS / 2 {
                        let (a, b) = (x + 2 * k * stride, x + (2 * k + 1) * stride);
                        let low = _mm_unpacklo_epi8(load_8_bytes(src, a), load_8_bytes(src, b));
                        let mut pairs = _mm256_castsi128_si256(low);
                        if full {
                            let (a, b) = (load_8_bytes(src, a + 8), load_8_bytes(src, b + 8));
                            pairs = _mm256_inserti128_si256::<1>(pairs, _mm_unpacklo_epi8(a, b));
                        }
                        sum = _mm256_add_epi16(sum, _mm256_maddubs_epi16(pairs, factors[k]));
                    }
                    let sum = _mm256_sub_epi16(sum, offset);
                    if full {
                        store::<true>(line, x, sum);
                    } else {
                        store::<false>(line, x, sum);
                    }
                }
            }
        }
    }

    /// Filters rows of samples with up to 12 bits.
    #[target_feature(enable = "avx2")]
    unsafe fn word_rows<const TAPS: usize, T: Word>(block: &Block<T>, out: &mut [i16]) {
        let &Block { src, stride, width, .. } = block;
        for (line, row) in out.chunks_exact_mut(width).zip(src.chunks(stride)) {
            let full = width / 16 * 16;
            // SAFETY: The caller has made sure of AVX2.
            unsafe {
                for x in (0..full).step_by(16) {
                    word_group::<TAPS, true, true, T>(block, row, x, 1, line);
                }
                if full < width {
                    word_group::<TAPS, false, true, T>(block, row, full, 1, line);
                }
            }
        }
    }

    /// Filters columns of samples with up to 12 bits or of 16-bit sums.
    #[target_feature(enable = "avx2")]
    unsafe fn word_columns<const TAPS: usize, T: Word>(block: &Block<T>, out: &mut [i16]) {
        let &Block { src, stride, width, .. } = block;
        for (y, line) in out.chunks_exact_mut(width).enumerate() {
            let src = &src[y * stride..];
            let full = width / 16 * 16;
            // SAFETY: The caller has made sure of AVX2.
            unsafe {
                for x in (0..full).step_by(16) {
                    word_group::<TAPS, true, false, T>(block, src, x, stride, line);
                }
                if full < width {
                    word_group::<TAPS, false, false, T>(block, src, full, stride, line);
                }
            }
        }
    }

    /// Calculates 16 values, or 8 if `FULL` is not set, at `x` in a line.
    /// `step` is the distance between the samples for neighbouring taps.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn word_group<const TAPS: usize, const FULL: bool, const ROWS: bool, T: Word>(
        block: &Block<T>,
        src: &[T],
        x: usize,
        step: usize,
        line: &mut [i16],
    ) {
        // SAFETY: The caller has made sure of AVX2.
        unsafe {
            // Sums of 32 bits, for two halves of the group.
            let mut sums = [_mm256_setzero_si256(); 2];
            for k in (0..TAPS).step_by(2) {
                let factors = word_pair(block.taps, k);
                let a = load_some::<FULL, T>(src, x + k * step);
                let b = load_some::<FULL, T>(src, x + (k + 1) * step);
                let pairs = if ROWS {
                    // `a` has the pairs for even positions, `b` for odd ones.
                    [a, b]
                } else {
                    [_mm256_unpacklo_epi16(a, b), _mm256_unpackhi_epi16(a, b)]
                };
                for (sum, pairs) in sums.iter_mut().zip(pairs) {
                    *sum = _mm256_add_epi32(*sum, _mm256_madd_epi16(pairs, factors));
                }
            }
            let shift = _mm_cvtsi32_si128(block.shift as i32);
            let offset = _mm256_set1_epi32(block.offset as i32);
            let [first, second] = sums;
            let first = _mm256_sub_epi32(_mm256_sra_epi32(first, shift), offset);
            let second = _mm256_sub_epi32(_mm256_sra_epi32(second, shift), offset);
            let result = if ROWS {
                _mm256_blend_epi16::<0xaa>(first, _mm256_slli_epi32::<16>(second))
            } else {
                _mm256_packs_epi32(first, second)
            };
            store::<FULL>(line, x, result);
        }
    }

    /// Adds the predictions up if there are two, and makes samples of them.
    #[target_feature(enable = "avx2")]
    unsafe fn output_rows<const BOTH: bool>(output: &Output, out: &mut [u16], stride: usize) {
        let &Output { sums: [p0, p1], sums_stride, width, height, shift, offset, max } = output;
        // SAFETY: The caller has made sure of AVX2.
        unsafe {
            let round = _mm256_set1_epi16(1 << (shift - 1));
            let shift = _mm_cvtsi32_si128(shift as i32);
            let offset = _mm256_set1_epi16(offset);
            let max = _mm256_set1_epi16(max);
            for (y, row) in out.chunks_mut(stride).take(height).enumerate() {
                let row = &mut row[..width];
                let p0 = &p0[y * sums_stride..][..sums_stride];
                let p1 = if BOTH { &p1[y * sums_stride..][..sums_stride] } else { p0 };
                for x in (0..width).step_by(16) {
                    let full = x + 16 <= width;
                    let mut sum = if full { load(p0, x) } else { load_partly(p0, x) };
                    if BOTH {
                        let other = if full { load(p1, x) } else { load_partly(p1, x) };
                        sum = _mm256_adds_epi16(sum, other);
                    }
                    let sum = _mm256_sra_epi16(_mm256_adds_epi16(sum, round), shift);
                    let sum = _mm256_add_epi16(sum, offset);
                    let v = _mm256_min_epi16(_mm256_max_epi16(sum, _mm256_setzero_si256()), max);
                    if full {
                        let row = &mut row[x..x + 16];
                        _mm256_storeu_si256(row.as_mut_ptr().cast(), v);
                    } else {
                        let mut samples = [0u16; 16];
                        _mm256_storeu_si256(samples.as_mut_ptr().cast(), v);
                        let row = &mut row[x..];
                        row.copy_from_slice(&samples[..row.len()]);
                    }
                }
            }
        }
    }

    /// Loads 8 or 16 values, depending on how many there are.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load_partly<T: Word>(src: &[T], at: usize) -> __m256i {
        // SAFETY: The caller has made sure of AVX2.
        unsafe {
            if at + 16 <= src.len() {
                load(src, at)
            } else {
                load_half(src, at)
            }
        }
    }

    /// Replaces coefficients with up to 16 bits by the residual, see
    /// `transform::inverse_dct`.
    pub(crate) fn inverse_dct(
        coeffs: &mut [i32],
        log2_size: u32,
        shift: u32,
        columns: usize,
        rows: usize,
    ) -> bool {
        if !is_x86_feature_detected!("avx2") {
            return false;
        }
        // SAFETY: The processor has AVX2.
        unsafe {
            match log2_size {
                2 => inverse_2d::<4>(coeffs, &DCT_4, shift, columns, rows),
                3 => inverse_2d::<8>(coeffs, &DCT_4, shift, columns, rows),
                4 => inverse_2d::<16>(coeffs, &DCT_4, shift, columns, rows),
                _ => inverse_2d::<32>(coeffs, &DCT_4, shift, columns, rows),
            }
        }
        true
    }

    pub(crate) fn inverse_dst(coeffs: &mut [i32], shift: u32) -> bool {
        if !is_x86_feature_detected!("avx2") {
            return false;
        }
        // SAFETY: The processor has AVX2.
        unsafe { inverse_2d::<4>(coeffs, &DST_4, shift, 4, 4) };
        true
    }

    /// Two matrix entries as one value for multiplications of pairs.
    const fn pair(a: i16, b: i16) -> i32 {
        (a as u16 as u32 | (b as u16 as u32) << 16) as i32
    }

    /// Entries of rows 0 and 1, then 2 and 3 of a 4x4 matrix.
    const fn pairs_4(m: [[i16; 4]; 4]) -> [[i32; 4]; 2] {
        let mut out = [[0; 4]; 2];
        let mut n = 0;
        while n < 4 {
            out[0][n] = pair(m[0][n], m[1][n]);
            out[1][n] = pair(m[2][n], m[3][n]);
            n += 1;
        }
        out
    }

    static DCT_4: [[i32; 4]; 2] =
        pairs_4([[64, 64, 64, 64], [83, 36, -36, -83], [64, -64, -64, 64], [36, -83, 83, -36]]);
    static DST_4: [[i32; 4]; 2] = pairs_4(DST);

    /// Entries of the odd rows of the matrices of size 8, 16 and 32, for
    /// pairs of rows and the first half of the columns.
    static ODD: [[[i32; 16]; 8]; 3] = {
        let mut out = [[[0; 16]; 8]; 3];
        let mut size = 0;
        while size < 3 {
            let row_step = 4 >> size;
            let mut j = 0;
            while j < 2 << size {
                let mut n = 0;
                while n < 4 << size {
                    let (a, b) = ((4 * j + 1) * row_step, (4 * j + 3) * row_step);
                    out[size][j][n] = pair(DCT[a][n] as i16, DCT[b][n] as i16);
                    n += 1;
                }
                j += 1;
            }
            size += 1;
        }
        out
    };

    #[target_feature(enable = "avx2")]
    unsafe fn inverse_2d<const N: usize>(
        coeffs: &mut [i32],
        matrix: &[[i32; 4]; 2],
        shift: u32,
        columns: usize,
        rows: usize,
    ) {
        let mut middle = [0; 32 * 32];
        // SAFETY: The caller has made sure of AVX2.
        unsafe {
            transform_columns::<N>(coeffs, &mut middle, matrix, 7, columns, rows);
            transform_columns::<N>(&middle, coeffs, matrix, shift, N, columns);
        }
    }

    /// Loads 8 values, or 4 for blocks of that size.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load_row<const N: usize>(src: &[i32], at: usize) -> __m256i {
        let src = &src[at..at + if N == 4 { 4 } else { 8 }];
        // SAFETY: The slice has as many bytes as each instruction reads.
        unsafe {
            if N == 4 {
                _mm256_zextsi128_si256(_mm_loadu_si128(src.as_ptr().cast()))
            } else {
                _mm256_loadu_si256(src.as_ptr().cast())
            }
        }
    }

    /// Transforms the first `columns` columns, of which only the first `rows`
    /// values may be nonzero. The output is transposed and has 16 bits.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn transform_columns<const N: usize>(
        src: &[i32],
        dst: &mut [i32],
        matrix: &[[i32; 4]; 2],
        shift: u32,
        columns: usize,
        rows: usize,
    ) {
        // SAFETY: The caller has made sure of AVX2.
        unsafe {
            let round = _mm256_set1_epi32(1 << (shift - 1));
            let count = _mm_cvtsi32_si128(shift as i32);
            for x in (0..columns).step_by(8) {
                let mut out = [_mm256_setzero_si256(); 32];
                let s = N / 4;
                let first = load_pairs::<N>(src, x, 0, s);
                let second = load_pairs::<N>(src, x, 2 * s, 3 * s);
                for n in 0..4 {
                    let a = _mm256_madd_epi16(first, _mm256_set1_epi32(matrix[0][n]));
                    let b = _mm256_madd_epi16(second, _mm256_set1_epi32(matrix[1][n]));
                    // Rounding goes into all outputs from here.
                    out[n] = _mm256_add_epi32(_mm256_add_epi32(a, b), round);
                }
                let mut size = 0;
                while 8 << size <= N {
                    let half = 4 << size;
                    let step = N / (2 * half);
                    let mut inputs = [_mm256_setzero_si256(); 8];
                    let mut used = 0;
                    while used < half / 2 && (4 * used + 1) * step < rows {
                        let k = 4 * used + 1;
                        inputs[used] = load_pairs::<N>(src, x, k * step, (k + 2) * step);
                        used += 1;
                    }
                    for n in 0..half {
                        let mut odd = _mm256_setzero_si256();
                        for j in 0..used {
                            let factors = _mm256_set1_epi32(ODD[size][j][n]);
                            odd = _mm256_add_epi32(odd, _mm256_madd_epi16(inputs[j], factors));
                        }
                        let even = out[n];
                        out[n] = _mm256_add_epi32(even, odd);
                        out[2 * half - 1 - n] = _mm256_sub_epi32(even, odd);
                    }
                    size += 1;
                }
                for n in (0..N).step_by(8) {
                    let mut block = [_mm256_setzero_si256(); 8];
                    for (d, &v) in block.iter_mut().zip(&out[n..n + 8]) {
                        *d = _mm256_sra_epi32(v, count);
                    }
                    let block = transpose(block);
                    for (i, &row) in block.iter().enumerate().take(N) {
                        store_row::<N>(dst, (x + i) * N + n, row, shift == 7);
                    }
                }
            }
        }
    }

    /// Loads two rows of values with 16 bits and interleaves them.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load_pairs<const N: usize>(src: &[i32], x: usize, a: usize, b: usize) -> __m256i {
        // SAFETY: The caller has made sure of AVX2.
        unsafe {
            let (a, b) = (load_row::<N>(src, a * N + x), load_row::<N>(src, b * N + x));
            _mm256_blend_epi16::<0xaa>(a, _mm256_slli_epi32::<16>(b))
        }
    }

    /// Stores 8 values, or 4 for blocks of that size.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn store_row<const N: usize>(dst: &mut [i32], at: usize, row: __m256i, clamp: bool) {
        let dst = &mut dst[at..at + if N == 4 { 4 } else { 8 }];
        // SAFETY: The slice has as many bytes as each instruction writes.
        unsafe {
            let row = if clamp {
                let (min, max) = (_mm256_set1_epi32(-32768), _mm256_set1_epi32(32767));
                _mm256_min_epi32(_mm256_max_epi32(row, min), max)
            } else {
                row
            };
            if N == 4 {
                _mm_storeu_si128(dst.as_mut_ptr().cast(), _mm256_castsi256_si128(row));
            } else {
                _mm256_storeu_si256(dst.as_mut_ptr().cast(), row);
            }
        }
    }

    /// Transposes a block of 8x8 values.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn transpose(m: [__m256i; 8]) -> [__m256i; 8] {
        // SAFETY: The caller has made sure of AVX2.
        unsafe {
            let mut halves = [_mm256_setzero_si256(); 8];
            for i in [0, 4] {
                let a = _mm256_unpacklo_epi32(m[i], m[i + 1]);
                let b = _mm256_unpackhi_epi32(m[i], m[i + 1]);
                let c = _mm256_unpacklo_epi32(m[i + 2], m[i + 3]);
                let d = _mm256_unpackhi_epi32(m[i + 2], m[i + 3]);
                halves[i] = _mm256_unpacklo_epi64(a, c);
                halves[i + 1] = _mm256_unpackhi_epi64(a, c);
                halves[i + 2] = _mm256_unpacklo_epi64(b, d);
                halves[i + 3] = _mm256_unpackhi_epi64(b, d);
            }
            let mut out = [_mm256_setzero_si256(); 8];
            for i in 0..4 {
                out[i] = _mm256_permute2x128_si256::<0x20>(halves[i], halves[i + 4]);
                out[i + 4] = _mm256_permute2x128_si256::<0x31>(halves[i], halves[i + 4]);
            }
            out
        }
    }

    /// Adds the residual to a square block of samples.
    pub(crate) fn add_residual(
        data: &mut [u16],
        stride: usize,
        residual: &[i32],
        size: usize,
        max: i16,
    ) -> bool {
        if !is_x86_feature_detected!("avx2") {
            return false;
        }
        // SAFETY: The processor has AVX2.
        unsafe {
            if size == 4 {
                add_rows::<4>(data, stride, residual, max);
            } else {
                add_rows::<8>(data, stride, residual, max);
            }
        }
        true
    }

    /// Adds rows of 4 or of a multiple of 8 values. `GROUP` is 4 or 8.
    #[target_feature(enable = "avx2")]
    unsafe fn add_rows<const GROUP: usize>(
        data: &mut [u16],
        stride: usize,
        residual: &[i32],
        max: i16,
    ) {
        let size = 1usize << (residual.len().trailing_zeros() / 2);
        // SAFETY: The caller has made sure of AVX2. The slices have as many
        // bytes as the instructions read and write.
        unsafe {
            let max = _mm_set1_epi16(max);
            let rows = data.chunks_mut(stride).zip(residual.chunks_exact(size));
            for (data, residual) in rows {
                let groups = data[..size].chunks_exact_mut(GROUP);
                for (d, r) in groups.zip(residual.chunks_exact(GROUP)) {
                    // Saturation only affects samples that get clamped anyway.
                    if GROUP == 4 {
                        let r = _mm_loadu_si128(r.as_ptr().cast());
                        let sum = _mm_adds_epi16(
                            _mm_loadl_epi64(d.as_ptr().cast()),
                            _mm_packs_epi32(r, r),
                        );
                        let v = _mm_min_epi16(_mm_max_epi16(sum, _mm_setzero_si128()), max);
                        _mm_storel_epi64(d.as_mut_ptr().cast(), v);
                    } else {
                        let r = _mm256_loadu_si256(r.as_ptr().cast());
                        let r = _mm_packs_epi32(
                            _mm256_castsi256_si128(r),
                            _mm256_extracti128_si256::<1>(r),
                        );
                        let sum = _mm_adds_epi16(_mm_loadu_si128(d.as_ptr().cast()), r);
                        let v = _mm_min_epi16(_mm_max_epi16(sum, _mm_setzero_si128()), max);
                        _mm_storeu_si128(d.as_mut_ptr().cast(), v);
                    }
                }
            }
        }
    }
}
