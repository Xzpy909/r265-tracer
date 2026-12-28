//! Prediction of depth maps in 3D-HEVC (H.265 annex I). These consist of
//! areas with little change and sharp edges between them.

use crate::bits::BitReader;
use crate::error::{Error, Result};
use crate::params::index_bits;
use std::sync::{Arc, OnceLock};

/// Depth look-up table (I.7.4.3.3.7): the values that occur in the maps of a
/// layer. Offsets then count in steps between them.
#[derive(Debug)]
pub(crate) struct DepthTable {
    values: Vec<u16>,
    /// Position in `values` for each depth.
    indices: Vec<u16>,
}

impl DepthTable {
    /// pps_3d_extension(): one table for each depth layer, or none.
    pub fn parse(r: &mut BitReader) -> Result<Vec<Option<Arc<DepthTable>>>> {
        if !r.flag()? {
            return Ok(Vec::new());
        }
        let count = r.bits(6)? as usize + 1;
        let depth = r.bits(4)? + 8;
        if depth > 16 {
            return Err(Error::Invalid("bit depth of depth maps"));
        }
        let mut tables: Vec<Option<Arc<DepthTable>>> = Vec::with_capacity(count);
        for _ in 0..count {
            if !r.flag()? {
                tables.push(None);
                continue;
            }
            let predicted = r.flag()?;
            let mut present = vec![false; 1 << depth];
            if !predicted && r.flag()? {
                for present in &mut present {
                    *present = r.flag()?;
                }
            } else {
                if predicted {
                    let first = tables.first().and_then(Option::as_ref);
                    for &value in &first.ok_or(Error::Invalid("depth look-up table"))?.values {
                        present[value as usize] = true;
                    }
                }
                Self::parse_changes(r, depth, &mut present)?;
            }
            tables.push(DepthTable::new(&present).map(Arc::new));
        }
        Ok(tables)
    }

    /// delta_dlt(): values to add or to take away.
    fn parse_changes(r: &mut BitReader, depth: u32, present: &mut [bool]) -> Result<()> {
        let count = r.bits(depth)?;
        if count == 0 {
            return Ok(());
        }
        let most = if count > 1 { r.bits(depth)? } else { 0 };
        let least =
            if count > 2 && most > 0 { r.bits(index_bits(most as usize + 1))? + 1 } else { most };
        let mut value = r.bits(depth)?;
        let extra = most.checked_sub(least).ok_or(Error::Invalid("depth look-up table"))?;
        for i in 0..count {
            if i > 0 {
                value += least + r.bits(index_bits(extra as usize + 1))?;
            }
            let entry = present.get_mut(value as usize);
            let entry = entry.ok_or(Error::Invalid("depth look-up table"))?;
            *entry = !*entry;
        }
        Ok(())
    }

    /// `None` if there are no values.
    fn new(present: &[bool]) -> Option<DepthTable> {
        let values = (0..present.len()).filter(|&depth| present[depth]);
        let values: Vec<u16> = values.map(|depth| depth as u16).collect();
        let last = values.len().checked_sub(1)?;
        let mut above = 0;
        let nearest = |depth: usize| {
            let depth = depth as u16;
            while above <= last && values[above] <= depth {
                above += 1;
            }
            // Below the first value, the search starts with the second one.
            let upper = if above == 0 { 1.min(last) } else { above.min(last) };
            let lower = if above > last { 0 } else { upper.saturating_sub(1) };
            let closer = depth.abs_diff(values[lower]) < depth.abs_diff(values[upper]);
            (if closer { lower } else { upper }) as u16
        };
        let indices = (0..present.len()).map(nearest).collect();
        Some(DepthTable { values, indices })
    }

    /// The value that lies `offset` steps above or below a depth.
    pub fn step(&self, depth: i32, offset: i32) -> i32 {
        let last = self.indices.len() as i32 - 1;
        let index = self.indices[depth.clamp(0, last) as usize] as i32;
        let index = (index + offset).clamp(0, last) as usize;
        self.values.get(index).map_or(0, |&value| value as i32)
    }
}

/// Which of two areas each sample of a block belongs to. A row has one bit
/// for each column, with the first column in the lowest one.
pub(crate) type Pattern = [u32; 32];

/// Patterns with a straight edge for blocks of 4, 8 and 16 samples (I.6.6).
type Wedgelets = [Vec<[u16; 16]>; 3];

fn wedgelets() -> &'static Wedgelets {
    static TABLES: OnceLock<Wedgelets> = OnceLock::new();
    TABLES.get_or_init(|| [2, 3, 4].map(make_wedgelets))
}

fn make_wedgelets(log2: u32) -> Vec<[u16; 16]> {
    let size = 1usize << log2;
    // Edges of small blocks start and end between samples.
    let shift = (log2 < 4) as u32;
    let length = size << shift;
    let mut patterns: Vec<[u16; 16]> = Vec::new();
    let all = (0xffffu32 >> (16 - size)) as u16;
    let insert = |patterns: &mut Vec<[u16; 16]>, pattern: [u16; 16]| {
        let inverse = |other: &[u16; 16]| (0..size).all(|y| other[y] == pattern[y] ^ all);
        let first = if pattern[0] & 1 != 0 { all } else { 0 };
        let uniform = pattern[..size].iter().all(|&row| row == first);
        if !uniform && !patterns.iter().any(|other| *other == pattern || inverse(other)) {
            patterns.push(pattern);
        }
    };
    let mut start = 0;
    for orientation in 0..6 {
        let end = patterns.len();
        if orientation == 0 || orientation == 4 {
            let step_start = if log2 > 3 { 2 } else { 1 };
            let step_end = if orientation == 0 { step_start } else { 1 };
            for from in (0..length).step_by(step_start) {
                for to in (0..length).step_by(step_end) {
                    let to = if orientation == 0 { (0, to) } else { (to, length - 1) };
                    insert(&mut patterns, draw_wedgelet(size, shift, (from, 0), to));
                }
            }
        } else {
            // The previous ones, turned by a right angle.
            for i in start..end {
                let mut turned = [0; 16];
                for (y, row) in turned[..size].iter_mut().enumerate() {
                    for x in 0..size {
                        let set = patterns[i][size - 1 - x] >> y & 1 == 0;
                        *row |= (set as u16) << x;
                    }
                }
                insert(&mut patterns, turned);
            }
        }
        start = end;
    }
    patterns
}

/// Marks a line between two borders and everything on its left (I.6.6.1).
fn draw_wedgelet(size: usize, shift: u32, from: (usize, usize), to: (usize, usize)) -> [u16; 16] {
    let mut pattern = [0u16; 16];
    let (mut a, mut b) = (from, to);
    let steep = from.1.abs_diff(to.1) > from.0.abs_diff(to.0);
    if steep {
        a = (a.1, a.0);
        b = (b.1, b.0);
    }
    if a.0 > b.0 {
        (a, b) = (b, a);
    }
    let (length, rise) = ((b.0 - a.0) as i32, a.1.abs_diff(b.1) as i32);
    let mut error = 0;
    let mut across = a.1;
    for along in a.0..=b.0 {
        let (x, y) = if steep { (across, along) } else { (along, across) };
        pattern[y >> shift] |= 1 << (x >> shift);
        error += 2 * rise;
        if error >= length {
            across = if a.1 < b.1 { across + 1 } else { across.wrapping_sub(1) };
            error -= 2 * length;
        }
    }
    for row in &mut pattern[..=to.1 >> shift] {
        // Up to the first sample of the line, or all if it is not here.
        let below = if *row == 0 { size as u32 } else { row.trailing_zeros() };
        *row |= ((1u32 << below) - 1) as u16;
    }
    pattern
}

/// Number of bits of an index of a wedgelet.
pub(crate) fn wedgelet_bits(log2: u32) -> u32 {
    index_bits(wedgelets()[log2.min(4) as usize - 2].len())
}

pub(crate) fn wedgelet(log2: u32, index: usize) -> Result<Pattern> {
    let patterns = &wedgelets()[log2.min(4) as usize - 2];
    let small = patterns.get(index).ok_or(Error::Invalid("wedgelet"))?;
    let mut pattern = [0; 32];
    if log2 < 5 {
        for (row, &small) in pattern.iter_mut().zip(small) {
            *row = small as u32;
        }
    } else {
        for (y, row) in pattern.iter_mut().enumerate() {
            *row = (0..32).fold(0, |row, x| row | (small[y / 2] as u32 >> (x / 2) & 1) << x);
        }
    }
    Ok(pattern)
}

/// Divides a square block of samples along its edges (I.8.4.4.2.3).
pub(crate) fn contour(samples: &[u16], size: usize) -> Pattern {
    let last = size - 1;
    let corners = [0, last, last * size, last * size + last];
    let threshold = corners.iter().map(|&at| samples[at] as u32).sum::<u32>() >> 2;
    let mut pattern = [0; 32];
    for (row, samples) in pattern.iter_mut().zip(samples.chunks_exact(size)) {
        for (x, &sample) in samples.iter().enumerate() {
            *row |= ((sample as u32 > threshold) as u32) << x;
        }
    }
    pattern
}

/// Predicts a block that consists of two areas (I.8.4.4.2.5). `n` holds the
/// neighbouring samples as for [`intra::predict`](crate::intra::predict).
#[allow(clippy::too_many_arguments)]
pub(crate) fn predict_areas(
    pattern: &Pattern,
    offsets: [i32; 2],
    table: Option<&DepthTable>,
    max: i32,
    n: &[u16],
    size: usize,
    dst: &mut [u16],
    stride: usize,
) {
    let corner = 2 * size;
    let left = |y: usize| n[corner - 1 - y] as i32;
    let above = |x: usize| n[corner + 1 + x] as i32;
    let last = size - 1;
    let area = |x: usize, y: usize| pattern[y] >> x & 1;
    let first = area(0, 0);
    let vertical = first != area(last, 0);
    let horizontal = first != area(0, last);
    let (near, far) = match (vertical, horizontal) {
        (true, true) => ((left(0) + above(0)) >> 1, (left(last) + above(last)) >> 1),
        (false, false) => {
            let down = (left(0) - left(2 * size - 1)).abs();
            let right = (above(0) - above(2 * size - 1)).abs();
            let far = if right > down { above(2 * size - 1) } else { left(2 * size - 1) };
            ((left(0) + above(0)) >> 1, far)
        }
        (false, true) => (above(last >> 1), left(last)),
        (true, false) => (left(last >> 1), above(last)),
    };
    let value = |area: u32| {
        let depth = if area == first { near } else { far };
        let offset = offsets[area as usize];
        let value = table.map_or(depth + offset, |table| table.step(depth, offset));
        value.clamp(0, max) as u16
    };
    let values = [value(0), value(1)];
    for (y, row) in dst.chunks_mut(stride).take(size).enumerate() {
        for (x, d) in row[..size].iter_mut().enumerate() {
            *d = values[area(x, y) as usize];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn number_of_wedgelets() {
        let counts = [0, 1, 2].map(|i: usize| wedgelets()[i].len());
        assert_eq!(counts, [86, 802, 510]);
    }

    #[test]
    fn steps_in_depth_tables() {
        let mut present = [false; 256];
        for depth in [10, 20, 40] {
            present[depth] = true;
        }
        let table = DepthTable::new(&present).unwrap();
        assert_eq!([10, 14, 16, 25, 39, 255].map(|d| table.step(d, 0)), [10, 10, 20, 20, 40, 40]);
        assert_eq!([table.step(20, 1), table.step(20, -5), table.step(20, 9)], [40, 10, 0]);
    }
}
