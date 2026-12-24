//! Inter sample prediction: interpolation and weighting (H.265 8.5.3.3).

use crate::motion::{Block, Motion};
use crate::picture::Picture;
use crate::slice::SliceHeader;
use crate::Plane;
use std::sync::Arc;

const LUMA: [[i32; 8]; 4] = [
    [0, 0, 0, 64, 0, 0, 0, 0],
    [-1, 4, -10, 58, 17, -5, 1, 0],
    [-1, 4, -11, 40, 40, -11, 4, -1],
    [0, 1, -5, 17, 58, -10, 4, -1],
];

const CHROMA: [[i32; 4]; 8] = [
    [0, 64, 0, 0],
    [-2, 58, 10, -2],
    [-4, 54, 16, -2],
    [-6, 46, 28, -4],
    [-4, 36, 36, -4],
    [-4, 28, 46, -6],
    [-2, 16, 54, -4],
    [-2, 10, 58, -2],
];

const MAX: usize = 64;
/// Rows and columns that the longest filter needs besides the block itself.
const MARGIN: usize = 7;

/// Buffers for the prediction of one block.
pub(crate) struct Scratch {
    /// Source samples of blocks that reach over the edge of the picture.
    source: Vec<u16>,
    /// Output of the horizontal filter.
    rows: Vec<i16>,
    /// Prediction from each list with 14 bits, without padding.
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
    refs: &[Vec<Arc<Picture>>; 2],
    header: &SliceHeader,
    block: &Block,
    motion: &Motion,
    scratch: &mut Scratch,
) {
    let sps = pic.sps.clone();
    for c in 0..pic.planes.len() {
        let (sx, sy) = if c == 0 { (1, 1) } else { sps.chroma.subsampling() };
        let (width, height) = (block.width / sx, block.height / sy);
        let (x, y) = (block.x / sx, block.y / sy);
        let bit_depth = sps.bit_depth(c);
        for l in 0..2 {
            if !motion.uses(l) {
                continue;
            }
            let plane = &refs[l][motion.ref_idx[l] as usize].planes[c];
            let (mx, my) = (motion.mv[l].0 as i32, motion.mv[l].1 as i32);
            let Scratch { source, rows, predictions } = scratch;
            let out = &mut predictions[l][..width * height];
            // Vectors count quarter luma samples, so the unit is finer in
            // subsampled planes. The chroma filters are for eighths.
            let (shift_x, shift_y) = (1 + sx as u32, 1 + sy as u32);
            let at = (x as isize + (mx >> shift_x) as isize, y as isize + (my >> shift_y) as isize);
            let fraction = |v: i32, shift: u32| (v & ((1 << shift) - 1)) as usize;
            let (fx, fy) = (fraction(mx, shift_x), fraction(my, shift_y));
            if c == 0 {
                let filters = [(fx > 0).then_some(&LUMA[fx]), (fy > 0).then_some(&LUMA[fy])];
                interpolate(plane, at, (width, height), filters, bit_depth, source, rows, out);
            } else {
                let (fx, fy) = (fx << (3 - shift_x), fy << (3 - shift_y));
                let filters = [(fx > 0).then_some(&CHROMA[fx]), (fy > 0).then_some(&CHROMA[fy])];
                interpolate(plane, at, (width, height), filters, bit_depth, source, rows, out);
            }
        }

        let plane = &mut pic.planes[c];
        let stride = plane.width;
        let rows = plane.data[y * stride + x..].chunks_mut(stride).take(height);
        let [p0, p1] = &scratch.predictions;
        let (p0, p1) = (p0.chunks_exact(width), p1.chunks_exact(width));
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
        } else if bi {
            let round = 1 << extra;
            for ((row, p0), p1) in rows.zip(p0).zip(p1) {
                for ((d, &a), &b) in row.iter_mut().zip(p0).zip(p1) {
                    let v = (a as i32 + b as i32 + round) >> (extra + 1);
                    *d = v.clamp(0, max) as u16;
                }
            }
        } else {
            let p = if motion.uses(0) { p0 } else { p1 };
            let round = 1 << (extra - 1);
            for (row, p) in rows.zip(p) {
                for (d, &a) in row.iter_mut().zip(p) {
                    *d = ((a as i32 + round) >> extra).clamp(0, max) as u16;
                }
            }
        }
    }
}

/// Interpolates a block whose top left sample is at `x`, `y` before the
/// horizontal and vertical filters apply. The result has 14 bits.
#[allow(clippy::too_many_arguments)]
fn interpolate<const TAPS: usize>(
    plane: &Plane,
    (x, y): (isize, isize),
    (width, height): (usize, usize),
    [horizontal, vertical]: [Option<&[i32; TAPS]>; 2],
    bit_depth: u32,
    source: &mut [u16],
    rows: &mut [i16],
    out: &mut [i16],
) {
    // Samples that the filters need on the left and above.
    let lead = |filter: Option<&[i32; TAPS]>| if filter.is_some() { TAPS / 2 - 1 } else { 0 };
    let extend = |filter: Option<&[i32; TAPS]>| if filter.is_some() { TAPS - 1 } else { 0 };
    let (x, y) = (x - lead(horizontal) as isize, y - lead(vertical) as isize);
    let (full_width, full_height) = (width + extend(horizontal), height + extend(vertical));

    let inside = x >= 0
        && y >= 0
        && x as usize + full_width <= plane.width
        && y as usize + full_height <= plane.height;
    let (src, stride) = if inside {
        (&plane.data[y as usize * plane.width + x as usize..], plane.width)
    } else {
        let (last_x, last_y) = (plane.width as isize - 1, plane.height as isize - 1);
        for (row, line) in source.chunks_exact_mut(full_width).take(full_height).enumerate() {
            let from = (y + row as isize).clamp(0, last_y) as usize * plane.width;
            for (column, d) in line.iter_mut().enumerate() {
                *d = plane.data[from + (x + column as isize).clamp(0, last_x) as usize];
            }
        }
        (&*source, full_width)
    };

    let shift = bit_depth - 8;
    let input = src.chunks(stride);
    match (horizontal, vertical) {
        (None, None) => {
            for (line, row) in out.chunks_exact_mut(width).zip(input) {
                for (d, &v) in line.iter_mut().zip(row) {
                    *d = (v << (14 - bit_depth)) as i16;
                }
            }
        }
        (Some(filter), None) => filter_rows(input, out, width, filter, shift),
        (None, Some(filter)) => filter_columns(src, stride, out, width, filter, shift),
        (Some(first), Some(second)) => {
            let rows = &mut rows[..width * full_height];
            filter_rows(input, rows, width, first, shift);
            filter_columns(rows, width, out, width, second, 6);
        }
    }
}

#[inline]
fn filter_rows<'a, const TAPS: usize>(
    input: impl Iterator<Item = &'a [u16]>,
    out: &mut [i16],
    width: usize,
    filter: &[i32; TAPS],
    shift: u32,
) {
    for (line, row) in out.chunks_exact_mut(width).zip(input) {
        for (d, samples) in line.iter_mut().zip(row.windows(TAPS)) {
            let sum: i32 = samples.iter().zip(filter).map(|(&s, f)| s as i32 * f).sum();
            *d = (sum >> shift) as i16;
        }
    }
}

#[inline]
fn filter_columns<T: Copy + Into<i32>, const TAPS: usize>(
    src: &[T],
    stride: usize,
    out: &mut [i16],
    width: usize,
    filter: &[i32; TAPS],
    shift: u32,
) {
    for (y, line) in out.chunks_exact_mut(width).enumerate() {
        let rows: [&[T]; TAPS] = std::array::from_fn(|i| &src[(y + i) * stride..][..width]);
        for (x, d) in line.iter_mut().enumerate() {
            let sum: i32 = rows.iter().zip(filter).map(|(row, f)| row[x].into() * f).sum();
            *d = (sum >> shift) as i16;
        }
    }
}
