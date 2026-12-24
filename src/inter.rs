//! Inter sample prediction: interpolation and weighting (H.265 8.5.3.3).

use crate::motion::{Block, Motion};
use crate::picture::Picture;
use crate::reference::{RefPicture, Samples};
use crate::slice::SliceHeader;
use crate::work::RefLists;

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

/// Buffers for the prediction of one block.
pub(crate) struct Scratch {
    /// Source samples of blocks that reach over the edge of the picture.
    source: Vec<u16>,
    /// Output of the horizontal filter.
    rows: Vec<i16>,
    /// Prediction from each list with 14 bits, padded to whole groups.
    predictions: [Vec<i16>; 2],
}

impl Scratch {
    pub fn new() -> Scratch {
        let extended = (MAX + MARGIN) * (MAX + MARGIN);
        Scratch {
            source: vec![0; extended],
            rows: vec![0; extended],
            predictions: [vec![0; MAX * MAX], vec![0; MAX * MAX]],
        }
    }
}

/// Predicts all components of an inter block.
pub(crate) fn predict(
    pic: &mut Picture,
    refs: &RefLists,
    header: &SliceHeader,
    block: &Block,
    motion: &Motion,
    scratch: &mut Scratch,
) {
    let sps = pic.sps.clone();
    'components: for c in 0..pic.planes.len() {
        let (sx, sy) = if c == 0 { (1, 1) } else { sps.chroma.subsampling() };
        let (width, height) = (block.width / sx, block.height / sy);
        let (x, y) = (block.x / sx, block.y / sy);
        let bit_depth = sps.bit_depth(c);
        let padded = width.next_multiple_of(LANES);
        for l in 0..2 {
            if !motion.uses(l) {
                continue;
            }
            let reference = &*refs[l][motion.ref_idx[l] as usize];
            let (mx, my) = (motion.mv[l].0 as i32, motion.mv[l].1 as i32);
            // Vectors count quarter luma samples, so the unit is finer in
            // subsampled planes. The chroma filters are for eighths.
            let (shift_x, shift_y) = (1 + sx as u32, 1 + sy as u32);
            let at = (x as isize + (mx >> shift_x) as isize, y as isize + (my >> shift_y) as isize);
            let fraction = |v: i32, shift: u32| (v & ((1 << shift) - 1)) as usize;
            let (fx, fy) = (fraction(mx, shift_x), fraction(my, shift_y));
            if (fx, fy) == (0, 0) && header.weights.is_none() && !motion.uses(1 - l) {
                // Nothing to calculate.
                let plane = &mut pic.planes[c];
                let stride = plane.width;
                let rows = plane.data[y * stride + x..].chunks_mut(stride).take(height);
                gather(reference, c, at, width, rows.map(|row| &mut row[..width]));
                continue 'components;
            }
            // Chroma filters are for eighths in any case.
            let scale = |f: usize, shift: u32| if c == 0 { f } else { f << (3 - shift) };
            let fractions = (scale(fx, shift_x), scale(fy, shift_y));
            let size = (padded, height);
            let Scratch { source, rows, predictions } = scratch;
            let out = &mut predictions[l][..padded * height];
            interpolate(reference, c, at, size, fractions, bit_depth, source, rows, out);
        }

        let plane = &mut pic.planes[c];
        let stride = plane.width;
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
                let round = (o0 + o1 + 1) << shift;
                for ((row, p0), p1) in rows.zip(p0).zip(p1) {
                    for ((d, &a), &b) in row.iter_mut().zip(p0).zip(p1) {
                        let v = (a as i32 * w0 + b as i32 * w1 + round) >> (shift + 1);
                        *d = v.clamp(0, max) as u16;
                    }
                }
            } else {
                let (p, (w, o)) = if motion.uses(0) { (p0, entry(0)) } else { (p1, entry(1)) };
                let round = 1 << (shift - 1);
                for (row, p) in rows.zip(p) {
                    for (d, &a) in row.iter_mut().zip(p) {
                        let v = ((a as i32 * w + round) >> shift) + o;
                        *d = v.clamp(0, max) as u16;
                    }
                }
            }
            continue;
        }
        // 16 bits are enough: where a sum saturates, the sample does as well.
        let max = max as i16;
        if bi {
            let round = 1i16 << extra;
            for ((row, p0), p1) in rows.zip(p0).zip(p1) {
                put(row, |at| {
                    let (a, b) = (group(p0, at), group(p1, at));
                    std::array::from_fn(|i| {
                        let sum = a[i].saturating_add(b[i]).saturating_add(round);
                        (sum >> (extra + 1)).clamp(0, max) as u16
                    })
                });
            }
        } else {
            let p = if motion.uses(0) { p0 } else { p1 };
            let round = 1i16 << (extra - 1);
            for (row, p) in rows.zip(p) {
                put(row, |at| {
                    let a = group(p, at);
                    std::array::from_fn(|i| {
                        (a[i].saturating_add(round) >> extra).clamp(0, max) as u16
                    })
                });
            }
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
/// horizontal and vertical filters apply. The result has 14 bits. The width
/// is a multiple of `LANES`.
#[allow(clippy::too_many_arguments)]
fn interpolate(
    reference: &RefPicture,
    c: usize,
    (x, y): (isize, isize),
    (width, height): (usize, usize),
    (horizontal, vertical): (usize, usize),
    bit_depth: u32,
    source: &mut [u16],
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
    if inside && y >= 0 && bottom <= last_y && y >> band_log2 == bottom >> band_log2 {
        let (x, y) = (x as usize, y as usize);
        let start = (y & ((1 << band_log2) - 1)) * stride + x;
        match &reference.band(y >> band_log2).planes[c] {
            Samples::Bytes(bytes) => {
                filter(&bytes[start..], stride, width, height, filters, shift, rows, out)
            }
            Samples::Words(words) => {
                filter(&words[start..], stride, width, height, filters, shift, rows, out)
            }
        }
        return;
    }
    // Blocks that reach into another band or over the edge are collected.
    let lines = source.chunks_exact_mut(full_width).take(full_height);
    gather(reference, c, (x, y), full_width, lines);
    filter(source, full_width, width, height, filters, shift, rows, out);
}

/// Copies a block of samples from a finished picture. Those over the edge are
/// like the nearest inside.
fn gather<'a>(
    reference: &RefPicture,
    c: usize,
    (x, y): (isize, isize),
    width: usize,
    lines: impl Iterator<Item = &'a mut [u16]>,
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

fn gather_row<T: Input>(row: &[T], x: isize, inside: bool, line: &mut [u16]) {
    if inside {
        for (d, v) in line.iter_mut().zip(&row[x as usize..]) {
            *d = v.value() as u16;
        }
    } else {
        for (d, x) in line.iter_mut().zip(x..) {
            *d = row[x.clamp(0, row.len() as isize - 1) as usize].value() as u16;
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
                    *d = v.value() << (6 - shift);
                }
            }
        }
        (fraction, 0) => {
            with_filter!(is_luma, fraction, filter_rows(src, stride, out, width, shift))
        }
        (0, fraction) => {
            with_filter!(is_luma, fraction, filter_columns(src, stride, out, width, shift))
        }
        (first, second) => {
            let extra = if is_luma { 7 } else { 3 };
            let rows = &mut rows[..width * (height + extra)];
            with_filter!(is_luma, first, filter_rows(src, stride, rows, width, shift));
            let rows = &*rows;
            with_filter!(is_luma, second, filter_columns(rows, width, out, width, 6));
        }
    }
}

/// Sample types that filters read.
trait Input: Copy + Default {
    fn value(self) -> i16;
}

impl Input for u8 {
    #[inline(always)]
    fn value(self) -> i16 {
        self as i16
    }
}

impl Input for u16 {
    #[inline(always)]
    fn value(self) -> i16 {
        self as i16
    }
}

impl Input for i16 {
    #[inline(always)]
    fn value(self) -> i16 {
        self
    }
}

/// Applies a filter to groups of samples, one for each tap.
#[inline(always)]
fn apply<T: Input, F: Filter>(shift: u32, input: impl Fn(usize) -> [T; LANES]) -> [i16; LANES] {
    if shift == 0 {
        // Only for 8-bit samples, whose sums fit into 16 bits.
        let mut sum = [0i16; LANES];
        for (k, &f) in F::TAPS.iter().enumerate() {
            let samples = input(k);
            for (s, v) in sum.iter_mut().zip(samples) {
                *s = s.wrapping_add(v.value().wrapping_mul(f));
            }
        }
        return sum;
    }
    let mut sum = [0i32; LANES];
    for (k, &f) in F::TAPS.iter().enumerate() {
        let samples = input(k);
        for (s, v) in sum.iter_mut().zip(samples) {
            *s += v.value() as i32 * f as i32;
        }
    }
    sum.map(|s| (s >> shift) as i16)
}

fn filter_rows<T: Input, F: Filter>(
    src: &[T],
    stride: usize,
    out: &mut [i16],
    width: usize,
    shift: u32,
) {
    for (line, row) in out.chunks_exact_mut(width).zip(src.chunks(stride)) {
        let row = &row[..width + F::TAPS.len() - 1];
        for (n, d) in line.chunks_exact_mut(LANES).enumerate() {
            d.copy_from_slice(&apply::<_, F>(shift, |k| group(row, n * LANES + k)));
        }
    }
}

fn filter_columns<T: Input, F: Filter>(
    src: &[T],
    stride: usize,
    out: &mut [i16],
    width: usize,
    shift: u32,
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
            d.copy_from_slice(&apply::<_, F>(shift, |k| group(rows[k], n * LANES)));
        }
    }
}
