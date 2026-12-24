//! Vector instructions for the slowest loops, chosen at run time.
//!
//! This module and its parts are the only ones with `unsafe` code. Each
//! function does the same as a safe one elsewhere, and returns false if the
//! processor lacks the instructions, so that the caller falls back to that
//! one. Tests compare both. Without the feature `simd`, there is only the safe
//! code.
//!
//! What makes the code `unsafe` is that the compiler cannot check two things:
//! that the processor has the instructions, which the functions that the rest
//! of the crate calls make sure of, and that memory accesses stay in bounds,
//! which the functions that load and store ensure by taking slices of the right
//! length.

// Newer compilers accept more of this without `unsafe` than older ones.
#[cfg(all(feature = "simd", target_arch = "aarch64", target_endian = "little"))]
#[allow(unsafe_code, unused_unsafe)]
#[path = "simd/arm.rs"]
mod vector;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[allow(unsafe_code, unused_unsafe)]
#[allow(clippy::needless_range_loop)]
#[path = "simd/x86.rs"]
mod vector;
#[cfg(not(all(
    feature = "simd",
    any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little"))
)))]
use fallback as vector;
#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
#[allow(dead_code)] // The ARM code only needs a part of it.
#[path = "simd/fallback.rs"]
mod fallback;

pub(crate) use vector::*;

/// A block for an interpolation filter, which begins at the first sample that
/// the filter needs.
#[allow(dead_code)] // The fallback does not read it.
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
