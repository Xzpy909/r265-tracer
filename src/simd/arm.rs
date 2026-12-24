//! NEON code for 64-bit ARM processors, all of which have NEON.
//!
//! This only covers interpolation of 8-bit samples and its last step. For the
//! filters of 16-bit values and the transforms, the compiler already makes
//! equally fast NEON code from the safe versions.

pub(crate) use super::fallback::{add_residual, inverse_dct, inverse_dst};
pub(crate) use super::fallback::{columns_of_sums, columns_of_words, rows_of_words};
use super::{Block, Output};
use std::arch::aarch64::*;
use std::arch::is_aarch64_feature_detected;

/// Runs a statement for each filter coefficient, with its number as constant.
/// Instructions want the number of a lane as such.
macro_rules! for_each_tap {
    ($taps:expr, $k:ident => $body:block) => {
        for_each_tap!(@ $taps, $k, $body, 0 1 2 3 4 5 6 7)
    };
    (@ $taps:expr, $k:ident, $body:block, $($n:literal)*) => {
        $(if $n < $taps {
            const $k: i32 = $n;
            $body
        })*
    };
}

/// Calls a function for blocks, with the number of filter coefficients as
/// constant.
macro_rules! dispatch {
    ($name:ident, $function:ident) => {
        pub(crate) fn $name(block: &Block<u8>, out: &mut [i16]) -> bool {
            if !is_aarch64_feature_detected!("neon") {
                return false;
            }
            // SAFETY: The processor has NEON.
            unsafe {
                match block.taps.len() {
                    8 => $function::<8>(block, out),
                    _ => $function::<4>(block, out),
                }
            }
            true
        }
    };
}

dispatch!(rows_of_bytes, byte_rows);
dispatch!(columns_of_bytes, byte_columns);

#[inline]
#[target_feature(enable = "neon")]
unsafe fn load(src: &[i16], at: usize) -> int16x8_t {
    let src = &src[at..at + 8];
    // SAFETY: The instruction reads 8 values of 16 bits.
    unsafe { vld1q_s16(src.as_ptr()) }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_bytes(src: &[u8], at: usize) -> uint8x8_t {
    let src = &src[at..at + 8];
    // SAFETY: The instruction reads 8 bytes.
    unsafe { vld1_u8(src.as_ptr()) }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn store(out: &mut [i16], at: usize, v: int16x8_t) {
    let out = &mut out[at..at + 8];
    // SAFETY: The instruction writes 8 values of 16 bits.
    unsafe { vst1q_s16(out.as_mut_ptr(), v) }
}

/// Loads the filter coefficients. Those that are missing are 0.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_taps(taps: &[i16]) -> int16x8_t {
    let mut all = [0; 8];
    all[..taps.len()].copy_from_slice(taps);
    // SAFETY: The caller has made sure of NEON.
    unsafe { load(&all, 0) }
}

/// Turns bytes into signed values of 16 bits.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn widen(bytes: uint8x8_t) -> int16x8_t {
    // SAFETY: The caller has made sure of NEON.
    unsafe { vreinterpretq_s16_u16(vmovl_u8(bytes)) }
}

/// Filters rows of 8-bit samples. Nothing is shifted.
#[target_feature(enable = "neon")]
unsafe fn byte_rows<const TAPS: usize>(block: &Block<u8>, out: &mut [i16]) {
    let &Block { src, stride, width, taps, offset, .. } = block;
    // SAFETY: The caller has made sure of NEON.
    unsafe {
        let factors = load_taps(taps);
        let start = vdupq_n_s16(offset.wrapping_neg());
        // The samples from the last tap on overlap the first 8. This moves
        // the others to the front.
        let excess = vdup_n_s64(-8 * (9 - TAPS as i64));
        for (line, row) in out.chunks_exact_mut(width).zip(src.chunks(stride)) {
            for x in (0..width).step_by(8) {
                let first = widen(load_bytes(row, x));
                let last = vreinterpret_u64_u8(load_bytes(row, x + TAPS - 1));
                let second = widen(vreinterpret_u8_u64(vshl_u64(last, excess)));
                let mut sum = start;
                for_each_tap!(TAPS, K => {
                    let samples = vextq_s16::<K>(first, second);
                    sum = vmlaq_laneq_s16::<K>(sum, samples, factors);
                });
                store(line, x, sum);
            }
        }
    }
}

/// Filters columns of 8-bit samples. Nothing is shifted.
#[target_feature(enable = "neon")]
unsafe fn byte_columns<const TAPS: usize>(block: &Block<u8>, out: &mut [i16]) {
    let &Block { src, stride, width, taps, offset, .. } = block;
    // SAFETY: The caller has made sure of NEON.
    unsafe {
        let factors = load_taps(taps);
        let start = vdupq_n_s16(offset.wrapping_neg());
        for (y, line) in out.chunks_exact_mut(width).enumerate() {
            let src = &src[y * stride..];
            for x in (0..width).step_by(8) {
                let mut sum = start;
                for_each_tap!(TAPS, K => {
                    let samples = widen(load_bytes(src, x + K as usize * stride));
                    sum = vmlaq_laneq_s16::<K>(sum, samples, factors);
                });
                store(line, x, sum);
            }
        }
    }
}

pub(crate) fn output(output: &Output, out: &mut [u16], stride: usize) -> bool {
    if !is_aarch64_feature_detected!("neon") {
        return false;
    }
    // SAFETY: The processor has NEON.
    unsafe {
        if output.sums[1].is_empty() {
            output_rows::<false>(output, out, stride);
        } else {
            output_rows::<true>(output, out, stride);
        }
    }
    true
}

/// Adds the predictions up if there are two, and makes samples of them.
#[target_feature(enable = "neon")]
unsafe fn output_rows<const BOTH: bool>(output: &Output, out: &mut [u16], stride: usize) {
    let &Output { sums: [p0, p1], sums_stride, width, height, shift, offset, max } = output;
    // SAFETY: The caller has made sure of NEON. The slices have as many bytes
    // as the instructions write.
    unsafe {
        let shift = vdupq_n_s16(-(shift as i16));
        let offset = vdupq_n_s16(offset);
        let max = vdupq_n_s16(max);
        for (y, row) in out.chunks_mut(stride).take(height).enumerate() {
            let p0 = &p0[y * sums_stride..][..sums_stride];
            let p1 = if BOTH { &p1[y * sums_stride..][..sums_stride] } else { p0 };
            for (n, samples) in row[..width].chunks_mut(8).enumerate() {
                let mut sum = load(p0, 8 * n);
                if BOTH {
                    sum = vqaddq_s16(sum, load(p1, 8 * n));
                }
                // This rounds without overflow.
                let sum = vaddq_s16(vrshlq_s16(sum, shift), offset);
                let v = vminq_s16(vmaxq_s16(sum, vdupq_n_s16(0)), max);
                let v = vreinterpretq_u16_s16(v);
                if samples.len() == 8 {
                    vst1q_u16(samples.as_mut_ptr(), v);
                } else {
                    let mut all = [0; 8];
                    vst1q_u16(all.as_mut_ptr(), v);
                    samples.copy_from_slice(&all[..samples.len()]);
                }
            }
        }
    }
}
