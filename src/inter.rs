//! Inter sample prediction: interpolation and weighting (H.265 8.5.3.3).

use crate::motion::{Block, Motion};
use crate::picture::Picture;
use crate::reference::{RefPicture, Samples};
use crate::simd;
use crate::slice::SliceHeader;
use crate::work::RefLists;
use views::{Illumination, ResidualSource};

pub(crate) mod views;
mod wide;

const LUMA: [[i16; 8]; 4] = [
    [0, 0, 0, 64, 0, 0, 0, 0],
    [-1, 4, -10, 58, 17, -5, 1, 0],
    [-1, 4, -11, 40, 40, -11, 4, -1],
    [0, 1, -5, 17, 58, -10, 4, -1],
];

const CHROMA: [[i16; 4]; 8] = [
    [0, 64, 0, 0],
    [-2, 58, 10, -2],
    [-4, 54, 16, -2],
    [-6, 46, 28, -4],
    [-4, 36, 36, -4],
    [-4, 28, 46, -6],
    [-2, 16, 54, -4],
    [-2, 10, 58, -2],
];

/// An interpolation filter. As the coefficients are part of the type, there is
/// code for each filter and compilers can pick the best instructions.
trait Filter {
    const TAPS: &'static [i16];
}

struct Luma<const FRACTION: usize>;

impl<const FRACTION: usize> Filter for Luma<FRACTION> {
    const TAPS: &'static [i16] = &LUMA[FRACTION];
}

struct Chroma<const FRACTION: usize>;

impl<const FRACTION: usize> Filter for Chroma<FRACTION> {
    const TAPS: &'static [i16] = &CHROMA[FRACTION];
}

/// Calls a function with the filter for a fraction as type parameter.
macro_rules! with_filter {
    ($is_luma:expr, $fraction:expr, $function:ident $arguments:tt) => {
        match ($is_luma, $fraction) {
            (true, 1) => $function::<_, Luma<1>> $arguments,
            (true, 2) => $function::<_, Luma<2>> $arguments,
            (true, _) => $function::<_, Luma<3>> $arguments,
            (false, 1) => $function::<_, Chroma<1>> $arguments,
            (false, 2) => $function::<_, Chroma<2>> $arguments,
            (false, 3) => $function::<_, Chroma<3>> $arguments,
            (false, 4) => $function::<_, Chroma<4>> $arguments,
            (false, 5) => $function::<_, Chroma<5>> $arguments,
            (false, 6) => $function::<_, Chroma<6>> $arguments,
            (false, _) => $function::<_, Chroma<7>> $arguments,
        }
    };
}

const MAX: usize = 64;
/// Rows and columns that the longest filter needs besides the block itself.
const MARGIN: usize = 7;
/// Samples are processed in groups of this size, which compilers turn into
/// vector instructions. Blocks are padded to a multiple of it on the right.
const LANES: usize = 8;
/// Predictions are stored minus this. They have 14 bits, but filters can
/// overshoot so far that some would not fit into 16 bits otherwise.
const OFFSET: i32 = 1 << 13;

/// Source samples of one block, of whichever type the reference picture has.
struct Sources {
    bytes: Vec<u8>,
    words: Vec<u16>,
}

/// Buffers for the prediction of one block.
pub(crate) struct Scratch {
    /// Source samples of blocks that are not in one piece.
    sources: Sources,
    /// Output of the horizontal filter.
    rows: Vec<i16>,
    /// Prediction from each list with 14 bits, padded to whole groups.
    predictions: [Vec<i16>; 2],
    /// Only for more than 12 bits per sample.
    wide: wide::WideScratch,
    /// Only for 3D-HEVC.
    residual: Option<Box<views::ResidualScratch>>,
}

impl Scratch {
    pub fn new() -> Scratch {
        let extended = (MAX + MARGIN) * (MAX + MARGIN);
        Scratch {
            sources: Sources { bytes: vec![0; extended], words: vec![0; extended] },
            rows: vec![0; extended],
            predictions: [vec![0; MAX * MAX], vec![0; MAX * MAX]],
            wide: Default::default(),
            residual: None,
        }
    }
}

/// What 3D-HEVC adds to the prediction of a block.
#[derive(Default)]
pub(crate) struct Extras<'a> {
    /// Unit of motion vectors, as a power of two of quarter samples.
    pub mv_shift: u32,
    /// By list. If set, both the block and its residual are predicted.
    residual: [Option<ResidualSource<'a>>; 2],
    /// Compensation by list and component. If any is set, the weights of the
    /// slice do not apply.
    pub illumination: Option<[[Option<Illumination>; 3]; 2]>,
}

/// Whole samples that a vector moves a block by, and the fractions that are
/// left, as indices of the filters. `sampling` is the subsampling of
/// component `c`.
fn split_vector(
    (mx, my): (i32, i32),
    c: usize,
    sampling: (usize, usize),
) -> ((isize, isize), (usize, usize)) {
    // Vectors count quarter luma samples, so the unit is finer in subsampled
    // planes. The chroma filters are for eighths in any case.
    let split = |v: i32, sampling: usize| {
        let shift = 1 + sampling as u32;
        let fraction = (v & ((1 << shift) - 1)) as usize;
        ((v >> shift) as isize, if c == 0 { fraction } else { fraction << (3 - shift) })
    };
    let ((x, fx), (y, fy)) = (split(mx, sampling.0), split(my, sampling.1));
    ((x, y), (fx, fy))
}

/// Predicts all components of an inter block.
pub(crate) fn predict(
    pic: &mut Picture,
    refs: &RefLists,
    header: &SliceHeader,
    block: &Block,
    motion: &Motion,
    extras: &Extras,
    scratch: &mut Scratch,
) {
    let sps = pic.sps.clone();
    'components: for c in 0..pic.planes.len() {
        let (sx, sy) = if c == 0 { (1, 1) } else { sps.chroma.subsampling() };
        let (width, height) = (block.width / sx, block.height / sy);
        let (x, y) = (block.x / sx, block.y / sy);
        let bit_depth = sps.bit_depth(c);
        if bit_depth > 12 {
            // Not for 3D-HEVC, which has nothing like that.
            wide::predict(pic, refs, header, block, motion, c, scratch);
            continue;
        }
        let padded = width.next_multiple_of(LANES);
        // Not for the chroma of small blocks.
        let large = c == 0 || block.width > 8;
        let illumination = extras.illumination.as_ref().filter(|_| large);
        for l in 0..2 {
            if !motion.uses(l) {
                continue;
            }
            if let Some(source) = &extras.residual[l] {
                let Scratch { predictions, residual, .. } = scratch;
                let residual = residual.get_or_insert_with(Default::default);
                let out = &mut predictions[l][..padded * height];
                let size = (width, height);
                views::predict_with_residual(source, c, (x, y), size, padded, large, residual, out);
                continue;
            }
            let reference = &*refs[l][motion.ref_idx[l] as usize];
            let (mx, my) = (motion.mv[l].0 as i32, motion.mv[l].1 as i32);
            let (mx, my) = (mx << extras.mv_shift, my << extras.mv_shift);
            let ((dx, dy), fractions) = split_vector((mx, my), c, (sx, sy));
            let at = (x as isize + dx, y as isize + dy);
            let plain = header.weights.is_none() && illumination.is_none();
            if fractions == (0, 0) && plain && !motion.uses(1 - l) {
                // Nothing to calculate.
                let plane = &mut pic.planes[c];
                let stride = plane.width;
                let rows = plane.data[y * stride + x..].chunks_mut(stride).take(height);
                gather(reference, c, at, width, rows.map(|row| &mut row[..width]));
                continue 'components;
            }
            let size = (padded, height);
            let Scratch { sources, rows, predictions, .. } = scratch;
            let out = &mut predictions[l][..padded * height];
            interpolate(reference, c, at, size, fractions, bit_depth, sources, rows, out);
        }

        let plane = &mut pic.planes[c];
        let stride = plane.width;
        if let Some(parameters) = illumination {
            let out = &mut plane.data[y * stride + x..];
            let parameters = [parameters[0][c], parameters[1][c]];
            let size = (width, height);
            views::compensate(scratch, motion, parameters, bit_depth, size, padded, out, stride);
            continue;
        }
        let rows = plane.data[y * stride + x..].chunks_mut(stride).take(height);
        let rows = rows.map(|row| &mut row[..width]);
        let [p0, p1] = &scratch.predictions;
        let (p0, p1) = (p0.chunks_exact(padded), p1.chunks_exact(padded));
        let max = (1i32 << bit_depth) - 1;
        // Precision of the predictions beyond that of samples.
        let extra = 14 - bit_depth;
        let bi = motion.uses(0) && motion.uses(1);
        if let Some(weights) = &header.weights {
            let entry = |l: usize| weights.entries[l][motion.ref_idx[l].max(0) as usize][c];
            let shift = weights.denominator[(c > 0) as usize] + extra;
            if bi {
                let ((w0, o0), (w1, o1)) = (entry(0), entry(1));
                let round = ((o0 + o1 + 1) << shift) + OFFSET * (w0 + w1);
                for ((row, p0), p1) in rows.zip(p0).zip(p1) {
                    for ((d, &a), &b) in row.iter_mut().zip(p0).zip(p1) {
                        let v = (a as i32 * w0 + b as i32 * w1 + round) >> (shift + 1);
                        *d = v.clamp(0, max) as u16;
                    }
                }
            } else {
                let (p, (w, o)) = if motion.uses(0) { (p0, entry(0)) } else { (p1, entry(1)) };
                let round = (1 << (shift - 1)) + OFFSET * w;
                for (row, p) in rows.zip(p) {
                    for (d, &a) in row.iter_mut().zip(p) {
                        let v = ((a as i32 * w + round) >> shift) + o;
                        *d = v.clamp(0, max) as u16;
                    }
                }
            }
            continue;
        }
        let sums = if bi {
            [&scratch.predictions[0][..], &scratch.predictions[1]]
        } else {
            [&scratch.predictions[motion.uses(1) as usize][..], &[]]
        };
        let output = simd::Output {
            sums,
            sums_stride: padded,
            width,
            height,
            shift: extra + bi as u32,
            offset: (OFFSET >> extra) as i16,
            max: max as i16,
        };
        let out = &mut plane.data[y * stride + x..];
        if !simd::output(&output, out, stride) {
            safe_output(&output, out, stride);
        }
    }
}

/// Turns the sums of one or two predictions into samples.
///
/// 16 bits are enough: where a sum saturates, the sample does as well.
fn safe_output(output: &simd::Output, out: &mut [u16], stride: usize) {
    let &simd::Output { sums: [p0, p1], sums_stride, width, height, shift, offset, max } = output;
    let round = 1i16 << (shift - 1);
    let sample = |sum: i16| ((sum.saturating_add(round) >> shift) + offset).clamp(0, max) as u16;
    let rows = out.chunks_mut(stride).take(height).map(|row| &mut row[..width]);
    if p1.is_empty() {
        for (row, p) in rows.zip(p0.chunks_exact(sums_stride)) {
            put(row, |at| group(p, at).map(sample));
        }
    } else {
        let sums = p0.chunks_exact(sums_stride).zip(p1.chunks_exact(sums_stride));
        for (row, (p0, p1)) in rows.zip(sums) {
            put(row, |at| {
                let (a, b) = (group(p0, at), group(p1, at));
                std::array::from_fn(|i| sample(a[i].saturating_add(b[i])))
            });
        }
    }
}

/// The group of samples that starts at `at`.
#[inline(always)]
fn group<T: Copy + Default>(row: &[T], at: usize) -> [T; LANES] {
    row[at..at + LANES].try_into().unwrap_or([T::default(); LANES])
}

/// Fills a row with groups, of which the last one may be cut.
#[inline(always)]
fn put(row: &mut [u16], values: impl Fn(usize) -> [u16; LANES]) {
    for (n, out) in row.chunks_mut(LANES).enumerate() {
        let values = values(n * LANES);
        match <&mut [u16; LANES]>::try_from(&mut *out) {
            Ok(out) => *out = values,
            Err(_) => out.copy_from_slice(&values[..out.len()]),
        }
    }
}

/// Interpolates a block whose top left sample is at `x`, `y` before the
/// horizontal and vertical filters apply. The result has 14 bits, minus
/// `OFFSET`. The width is a multiple of `LANES`.
#[allow(clippy::too_many_arguments)]
fn interpolate(
    reference: &RefPicture,
    c: usize,
    (x, y): (isize, isize),
    (width, height): (usize, usize),
    (horizontal, vertical): (usize, usize),
    bit_depth: u32,
    sources: &mut Sources,
    rows: &mut [i16],
    out: &mut [i16],
) {
    let is_luma = c == 0;
    // Samples that the filters need on the left and above.
    let taps = if is_luma { 8 } else { 4 };
    let lead = |fraction: usize| if fraction > 0 { taps / 2 - 1 } else { 0 };
    let extend = |fraction: usize| if fraction > 0 { taps - 1 } else { 0 };
    let (x, y) = (x - lead(horizontal) as isize, y - lead(vertical) as isize);
    let (full_width, full_height) = (width + extend(horizontal), height + extend(vertical));

    let stride = reference.plane_width(c);
    let band_log2 = reference.band_height_log2(c);
    let (last_x, last_y) = (stride as isize - 1, reference.plane_height(c) as isize - 1);
    let bottom = y + full_height as isize - 1;
    let inside = x >= 0 && x + full_width as isize - 1 <= last_x;
    let shift = bit_depth - 8;
    let filters = (is_luma, horizontal, vertical);
    let one_band = inside && y >= 0 && bottom <= last_y && y >> band_log2 == bottom >> band_log2;
    let size = (full_width, full_height);
    // Any band has the same type of samples.
    let index = y.clamp(0, last_y) as usize >> band_log2;
    let Sources { bytes, words } = sources;
    match &reference.band(index).planes[c] {
        Samples::Bytes(band) => {
            let (src, stride) = if one_band {
                (&band[(y as usize - (index << band_log2)) * stride + x as usize..], stride)
            } else {
                (gather_block(reference, c, (x, y), size, bytes), full_width)
            };
            filter(src, stride, width, height, filters, shift, rows, out);
        }
        Samples::Words(band) => {
            let (src, stride) = if one_band {
                (&band[(y as usize - (index << band_log2)) * stride + x as usize..], stride)
            } else {
                (gather_block(reference, c, (x, y), size, words), full_width)
            };
            filter(src, stride, width, height, filters, shift, rows, out);
        }
    }
}

/// Collects a block that reaches into another band or over the edge.
fn gather_block<'a, T: Input>(
    reference: &RefPicture,
    c: usize,
    at: (isize, isize),
    (width, height): (usize, usize),
    out: &'a mut [T],
) -> &'a [T] {
    gather(reference, c, at, width, out.chunks_exact_mut(width).take(height));
    out
}

/// Copies a block of samples from a finished picture. Those over the edge are
/// like the nearest inside.
fn gather<'a, T: Input + 'a>(
    reference: &RefPicture,
    c: usize,
    (x, y): (isize, isize),
    width: usize,
    lines: impl Iterator<Item = &'a mut [T]>,
) {
    let stride = reference.plane_width(c);
    let band_log2 = reference.band_height_log2(c);
    let (last_x, last_y) = (stride as isize - 1, reference.plane_height(c) as isize - 1);
    let inside = x >= 0 && x + width as isize - 1 <= last_x;
    for (line, y) in lines.zip(y..) {
        let y = y.clamp(0, last_y) as usize;
        let start = (y & ((1 << band_log2) - 1)) * stride;
        match &reference.band(y >> band_log2).planes[c] {
            Samples::Bytes(bytes) => gather_row(&bytes[start..][..stride], x, inside, line),
            Samples::Words(words) => gather_row(&words[start..][..stride], x, inside, line),
        }
    }
}

fn gather_row<S: Input, T: Input>(row: &[S], x: isize, inside: bool, line: &mut [T]) {
    if inside {
        for (d, s) in line.iter_mut().zip(&row[x as usize..]) {
            *d = T::from_sample(s.value() as u16);
        }
    } else {
        for (d, x) in line.iter_mut().zip(x..) {
            let nearest = row[x.clamp(0, row.len() as isize - 1) as usize];
            *d = T::from_sample(nearest.value() as u16);
        }
    }
}

/// Applies the filters for the fractions to a block whose samples have 8 bits
/// and `shift` more.
#[allow(clippy::too_many_arguments)]
fn filter<T: Input>(
    src: &[T],
    stride: usize,
    width: usize,
    height: usize,
    (is_luma, horizontal, vertical): (bool, usize, usize),
    shift: u32,
    rows: &mut [i16],
    out: &mut [i16],
) {
    match (horizontal, vertical) {
        (0, 0) => {
            for (line, row) in out.chunks_exact_mut(width).zip(src.chunks(stride)) {
                for (d, v) in line.iter_mut().zip(row) {
                    *d = (v.value() << (6 - shift)) - OFFSET as i16;
                }
            }
        }
        (fraction, 0) => {
            with_filter!(is_luma, fraction, filter_rows(src, stride, out, width, shift, OFFSET))
        }
        (0, fraction) => {
            with_filter!(is_luma, fraction, filter_columns(src, stride, out, width, shift, OFFSET))
        }
        (first, second) => {
            let extra = if is_luma { 7 } else { 3 };
            let rows = &mut rows[..width * (height + extra)];
            with_filter!(is_luma, first, filter_rows(src, stride, rows, width, shift, 0));
            let rows = &*rows;
            with_filter!(is_luma, second, filter_columns(rows, width, out, width, 6, OFFSET));
        }
    }
}

/// Sample types that filters read.
trait Input: Copy + Default {
    fn value(self) -> i16;
    fn from_sample(sample: u16) -> Self;

    /// Like `filter_rows` and `filter_columns`, but with vector instructions.
    /// They return false if the processor has none that fit.
    fn vector_rows(block: &simd::Block<Self>, out: &mut [i16]) -> bool;
    fn vector_columns(block: &simd::Block<Self>, out: &mut [i16]) -> bool;
}

impl Input for u8 {
    #[inline(always)]
    fn from_sample(sample: u16) -> u8 {
        sample as u8
    }

    fn vector_rows(block: &simd::Block<u8>, out: &mut [i16]) -> bool {
        simd::rows_of_bytes(block, out)
    }

    fn vector_columns(block: &simd::Block<u8>, out: &mut [i16]) -> bool {
        simd::columns_of_bytes(block, out)
    }

    #[inline(always)]
    fn value(self) -> i16 {
        self as i16
    }
}

impl Input for u16 {
    #[inline(always)]
    fn from_sample(sample: u16) -> u16 {
        sample
    }

    fn vector_rows(block: &simd::Block<u16>, out: &mut [i16]) -> bool {
        simd::rows_of_words(block, out)
    }

    fn vector_columns(block: &simd::Block<u16>, out: &mut [i16]) -> bool {
        simd::columns_of_words(block, out)
    }

    #[inline(always)]
    fn value(self) -> i16 {
        self as i16
    }
}

impl Input for i16 {
    #[inline(always)]
    fn from_sample(sample: u16) -> i16 {
        sample as i16
    }

    fn vector_rows(_: &simd::Block<i16>, _: &mut [i16]) -> bool {
        false
    }

    fn vector_columns(block: &simd::Block<i16>, out: &mut [i16]) -> bool {
        simd::columns_of_sums(block, out)
    }

    #[inline(always)]
    fn value(self) -> i16 {
        self
    }
}

/// Applies a filter to groups of samples, one for each tap.
#[inline(always)]
fn apply<T: Input, F: Filter>(
    shift: u32,
    offset: i32,
    input: impl Fn(usize) -> [T; LANES],
) -> [i16; LANES] {
    if shift == 0 {
        // Only for 8-bit samples, whose sums fit into 16 bits.
        let mut sum = [0i16; LANES];
        for (k, &f) in F::TAPS.iter().enumerate() {
            let samples = input(k);
            for (s, v) in sum.iter_mut().zip(samples) {
                *s = s.wrapping_add(v.value().wrapping_mul(f));
            }
        }
        return sum.map(|s| s.wrapping_sub(offset as i16));
    }
    let mut sum = [0i32; LANES];
    for (k, &f) in F::TAPS.iter().enumerate() {
        let samples = input(k);
        for (s, v) in sum.iter_mut().zip(samples) {
            *s += v.value() as i32 * f as i32;
        }
    }
    sum.map(|s| ((s >> shift) - offset) as i16)
}

fn filter_rows<T: Input, F: Filter>(
    src: &[T],
    stride: usize,
    out: &mut [i16],
    width: usize,
    shift: u32,
    offset: i32,
) {
    let block = simd::Block { src, stride, width, taps: F::TAPS, shift, offset: offset as i16 };
    if T::vector_rows(&block, out) {
        return;
    }
    safe_rows::<T, F>(src, stride, out, width, shift, offset);
}

fn safe_rows<T: Input, F: Filter>(
    src: &[T],
    stride: usize,
    out: &mut [i16],
    width: usize,
    shift: u32,
    offset: i32,
) {
    for (line, row) in out.chunks_exact_mut(width).zip(src.chunks(stride)) {
        let row = &row[..width + F::TAPS.len() - 1];
        for (n, d) in line.chunks_exact_mut(LANES).enumerate() {
            d.copy_from_slice(&apply::<_, F>(shift, offset, |k| group(row, n * LANES + k)));
        }
    }
}

fn filter_columns<T: Input, F: Filter>(
    src: &[T],
    stride: usize,
    out: &mut [i16],
    width: usize,
    shift: u32,
    offset: i32,
) {
    let block = simd::Block { src, stride, width, taps: F::TAPS, shift, offset: offset as i16 };
    if T::vector_columns(&block, out) {
        return;
    }
    safe_columns::<T, F>(src, stride, out, width, shift, offset);
}

fn safe_columns<T: Input, F: Filter>(
    src: &[T],
    stride: usize,
    out: &mut [i16],
    width: usize,
    shift: u32,
    offset: i32,
) {
    for (y, line) in out.chunks_exact_mut(width).enumerate() {
        let rows: [&[T]; 8] = std::array::from_fn(|i| {
            if i < F::TAPS.len() {
                &src[(y + i) * stride..][..width]
            } else {
                &[]
            }
        });
        for (n, d) in line.chunks_exact_mut(LANES).enumerate() {
            d.copy_from_slice(&apply::<_, F>(shift, offset, |k| group(rows[k], n * LANES)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Applies filters as the specification describes them, without limits on
    /// intermediate values.
    fn expected(src: &[i64], stride: usize, taps: [&[i16]; 2], shift: u32) -> i64 {
        let row = |y: usize| -> i64 {
            let terms = taps[0].iter().enumerate();
            terms.map(|(k, &f)| src[y * stride + k] * f as i64).sum()
        };
        match taps {
            [[], []] => src[0] << (6 - shift),
            [_, []] => row(0) >> shift,
            [[], column] => {
                let terms = column.iter().enumerate();
                terms.map(|(k, &f)| src[k * stride] * f as i64).sum::<i64>() >> shift
            }
            [_, column] => {
                let terms = column.iter().enumerate();
                terms.map(|(k, &f)| (row(k) >> shift) * f as i64).sum::<i64>() >> 6
            }
        }
    }

    fn check<T: Input + TryFrom<i64>>(bit_depth: u32) {
        let mut seed = 1u64;
        let mut random = |n: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) % n
        };
        let max = (1i64 << bit_depth) - 1;
        let shift = bit_depth - 8;
        for (is_luma, h, v) in (0..4)
            .flat_map(|h| (0..4).map(move |v| (true, h, v)))
            .chain((0..8).flat_map(|h| (0..8).map(move |v| (false, h, v))))
        {
            let taps = |f: usize| -> &[i16] {
                match (is_luma, f) {
                    (_, 0) => &[],
                    (true, _) => &LUMA[f],
                    (false, _) => &CHROMA[f],
                }
            };
            for (width, height) in [(8, 3), (16, 9), (24, 4), (64, 2)] {
                let stride = width + 7;
                let extreme = random(2) == 0;
                let mut src: Vec<i64> = (0..stride * (height + 7))
                    .map(|_| {
                        if extreme {
                            max * random(2) as i64
                        } else {
                            random(max as u64 + 1) as i64
                        }
                    })
                    .collect();
                if extreme && !taps(h).is_empty() && !taps(v).is_empty() {
                    // The largest result that is possible.
                    for (y, &a) in taps(v).iter().enumerate() {
                        for (x, &b) in taps(h).iter().enumerate() {
                            src[y * stride + x] = if (a > 0) == (b > 0) { max } else { 0 };
                        }
                    }
                }
                let samples: Vec<T> =
                    src.iter().map(|&s| T::try_from(s).unwrap_or_default()).collect();
                let mut rows = vec![0; width * (height + 7)];
                let mut out = vec![0; width * height];
                let filters = (is_luma, h, v);
                filter(&samples, stride, width, height, filters, shift, &mut rows, &mut out);
                for (i, &o) in out.iter().enumerate() {
                    let at = i / width * stride + i % width;
                    let expected = expected(&src[at..], stride, [taps(h), taps(v)], shift);
                    assert_eq!(o as i64 + OFFSET as i64, expected, "{bit_depth} bits, {filters:?}");
                }
            }
        }
    }

    #[test]
    fn filters_follow_the_specification() {
        check::<u8>(8);
        for bit_depth in 8..=12 {
            check::<u16>(bit_depth);
        }
    }

    fn compare<T: Input + TryFrom<i64>, F: Filter>(max: i64, shift: u32, offset: i32) {
        let mut seed = 7u64;
        let taps = F::TAPS;
        for width in (8..=64).step_by(8) {
            let (stride, height) = (width + 9, 5);
            let src: Vec<T> = (0..stride * (height + 7))
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    T::try_from((seed >> 33) as i64 % (max + 1)).unwrap_or_default()
                })
                .collect();
            let src = &src[..];
            let block = simd::Block { src, stride, width, taps, shift, offset: offset as i16 };
            let mut out = [vec![0; width * height], vec![0; width * height]];
            if T::vector_rows(&block, &mut out[0]) {
                safe_rows::<T, F>(src, stride, &mut out[1], width, shift, offset);
                assert_eq!(out[0], out[1]);
            }
            if T::vector_columns(&block, &mut out[0]) {
                safe_columns::<T, F>(src, stride, &mut out[1], width, shift, offset);
                assert_eq!(out[0], out[1]);
            }
        }
    }

    #[test]
    fn vector_output_matches_safe_output() {
        let mut seed = 3u64;
        let mut random = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 40) as i16
        };
        let sums: [Vec<i16>; 2] = std::array::from_fn(|_| (0..64 * 4).map(|_| random()).collect());
        for (bit_depth, bi) in (8..=12).flat_map(|depth| [(depth, false), (depth, true)]) {
            for width in [2, 4, 6, 8, 12, 16, 24, 32, 48, 64] {
                let extra = 14 - bit_depth;
                let output = simd::Output {
                    sums: [&sums[0], if bi { &sums[1] } else { &[] }],
                    sums_stride: 64,
                    width,
                    height: 4,
                    shift: extra + bi as u32,
                    offset: (OFFSET >> extra) as i16,
                    max: (1 << bit_depth) - 1,
                };
                // The last row ends with the block.
                let mut out = [vec![7; 70 * 3 + width], vec![7; 70 * 3 + width]];
                if simd::output(&output, &mut out[0], 70) {
                    safe_output(&output, &mut out[1], 70);
                    assert_eq!(out[0], out[1], "{bit_depth} bits, width {width}");
                }
            }
        }
    }

    #[test]
    fn vector_code_matches_safe_code() {
        fn all<F: Filter>() {
            compare::<u8, F>(255, 0, OFFSET);
            compare::<u8, F>(255, 0, 0);
            compare::<u16, F>(1023, 2, OFFSET);
            compare::<u16, F>(4095, 4, 0);
            compare::<i16, F>(16383, 6, OFFSET);
        }
        all::<Luma<1>>();
        all::<Luma<2>>();
        all::<Luma<3>>();
        all::<Chroma<1>>();
        all::<Chroma<4>>();
        all::<Chroma<7>>();
    }
}
