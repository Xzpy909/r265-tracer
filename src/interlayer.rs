//! Conversion of pictures of a lower layer, so that a layer with another size,
//! sample depth or colour space can refer to them (H.265 H.8.1.4).

use crate::bits::BitReader;
use crate::error::{Error, Result};
use crate::motion::Mv;
use crate::params::Sps;
use crate::reference::{Band, RefPicture, Samples, StoredMotion};
use crate::HashCheck;
use std::sync::Arc;

/// Table H.1. Phases above 8 mirror the others.
const LUMA_FILTER: [[i32; 8]; 16] = [
    [0, 0, 0, 64, 0, 0, 0, 0],
    [0, 1, -3, 63, 4, -2, 1, 0],
    [-1, 2, -5, 62, 8, -3, 1, 0],
    [-1, 3, -8, 60, 13, -4, 1, 0],
    [-1, 4, -10, 58, 17, -5, 1, 0],
    [-1, 4, -11, 52, 26, -8, 3, -1],
    [-1, 3, -9, 47, 31, -10, 4, -1],
    [-1, 4, -11, 45, 34, -10, 4, -1],
    [-1, 4, -11, 40, 40, -11, 4, -1],
    [-1, 4, -10, 34, 45, -11, 4, -1],
    [-1, 4, -10, 31, 47, -9, 3, -1],
    [-1, 3, -8, 26, 52, -11, 4, -1],
    [0, 1, -5, 17, 58, -10, 4, -1],
    [0, 1, -4, 13, 60, -8, 3, -1],
    [0, 1, -3, 8, 62, -5, 2, -1],
    [0, 1, -2, 4, 63, -3, 1, 0],
];

/// Table H.2.
const CHROMA_FILTER: [[i32; 4]; 16] = [
    [0, 64, 0, 0],
    [-2, 62, 4, 0],
    [-2, 58, 10, -2],
    [-4, 56, 14, -2],
    [-4, 54, 16, -2],
    [-6, 52, 20, -2],
    [-6, 46, 28, -4],
    [-4, 42, 30, -4],
    [-4, 36, 36, -4],
    [-4, 30, 42, -4],
    [-4, 28, 46, -6],
    [-2, 20, 52, -6],
    [-2, 16, 54, -4],
    [-2, 14, 56, -4],
    [-2, 10, 58, -2],
    [0, 4, 62, -2],
];

/// Where the picture of a lower layer lies, as a PPS says it.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(crate) struct Location {
    /// nuh_layer_id of the lower layer.
    layer: u8,
    /// Distance of its edges from those of the current picture, in chroma
    /// samples: left, top, right, bottom.
    scaled: [i32; 4],
    /// Parts of the lower picture that are left out, likewise.
    region: [i32; 4],
    /// Horizontal and vertical phase for luma and then chroma.
    phases: Option<[i32; 4]>,
}

/// What a PPS says about references to other layers.
#[derive(Default)]
pub(crate) struct Conversions {
    locations: Vec<Location>,
    colours: Option<Arc<ColourMap>>,
}

impl Conversions {
    /// Reads the end of pps_multilayer_extension() (F.7.3.2.3.4).
    pub fn parse(r: &mut BitReader) -> Result<Conversions> {
        let mut locations = Vec::new();
        let offset = |r: &mut BitReader| match r.se()? {
            v @ -0x4000..=0x3fff => Ok(v),
            _ => Err(Error::Invalid("position of a reference layer")),
        };
        let offsets = |r: &mut BitReader| -> Result<[i32; 4]> {
            if !r.flag()? {
                return Ok([0; 4]);
            }
            Ok([offset(r)?, offset(r)?, offset(r)?, offset(r)?])
        };
        for _ in 0..r.ue_max(62, "number of reference layers")? {
            let layer = r.bits(6)? as u8;
            let (scaled, region) = (offsets(r)?, offsets(r)?);
            let mut phases = None;
            if r.flag()? {
                let mut read = |max, base| Ok(r.ue_max(max, "resampling phase")? as i32 - base);
                phases = Some([read(31, 0)?, read(31, 0)?, read(63, 8)?, read(63, 8)?]);
            }
            locations.push(Location { layer, scaled, region, phases });
        }
        let colours = if r.flag()? { Some(Arc::new(ColourMap::parse(r)?)) } else { None };
        Ok(Conversions { locations, colours })
    }

    /// How to convert pictures of a layer for the current one. `None` if they
    /// can be used as they are.
    pub fn find(&self, layer: u8, from: &RefPicture, to: &Sps) -> Result<Option<Converter>> {
        let location = self.locations.iter().rfind(|l| l.layer == layer).copied();
        let location = location.unwrap_or_default();
        let colours = self.colours.as_ref().filter(|map| map.layers.contains(&layer)).cloned();
        let grid = Grid::new(&location, &from.sps, to)?;
        if grid.is_identity(&from.sps, to) && from.matches(to) && colours.is_none() {
            return Ok(None);
        }
        if let Some(map) = &colours {
            if map.input != [from.sps.bit_depth_luma, from.sps.bit_depth_chroma]
                || from.sps.chroma.planes() < 3
            {
                return Err(Error::Invalid("colour mapping table"));
            }
        }
        Ok(Some(Converter { grid, colours }))
    }
}

/// Position in one direction of one kind of plane.
#[derive(Clone, Copy, Debug)]
struct Axis {
    /// In samples of the current picture.
    offset: i64,
    /// Samples of the lower layer per sample, times 2^16.
    scale: i64,
    add: i64,
    /// In units of 1/16 samples of the lower layer.
    region: i64,
    /// Number of samples in the lower layer.
    limit: usize,
}

impl Axis {
    /// Position in the lower layer in units of 1/16 samples (H.8.1.4.2.4).
    fn position(&self, at: usize) -> i64 {
        (((at as i64 - self.offset) * self.scale + self.add + (1 << 11)) >> 12) + self.region
    }
}

/// How samples of the two pictures correspond.
struct Grid {
    /// Horizontal and vertical, for luma and chroma.
    axes: [[Axis; 2]; 2],
    /// Size of the used part of the lower picture and of what it becomes, in
    /// luma samples, for each direction.
    sizes: [(i64, i64); 2],
}

impl Grid {
    fn new(location: &Location, from: &Sps, to: &Sps) -> Result<Grid> {
        let (from_sub, to_sub) = (from.chroma.subsampling(), to.chroma.subsampling());
        let direction = |d: usize| -> Result<([Axis; 2], (i64, i64))> {
            let (size, target, sub, target_sub) = match d {
                0 => (from.width, to.width, from_sub.0, to_sub.0),
                _ => (from.height, to.height, from_sub.1, to_sub.1),
            };
            let (sub, target_sub) = (sub as i64, target_sub as i64);
            let region = [location.region[d], location.region[d + 2]].map(|v| v as i64 * sub);
            let scaled =
                [location.scaled[d], location.scaled[d + 2]].map(|v| v as i64 * target_sub);
            let used = size as i64 - region[0] - region[1];
            let becomes = target as i64 - scaled[0] - scaled[1];
            // It never gets smaller, but at most twice as large in practice.
            if used < sub || becomes < target_sub {
                return Err(Error::Invalid("position of a reference layer"));
            }
            let phases = match location.phases {
                Some(phases) => [phases[d], phases[d + 2]].map(i64::from),
                None if d == 1 && to.chroma.subsampling().1 != 1 => {
                    [0, (4 * becomes + used / 2) / used - 4]
                }
                None => [0, 0],
            };
            let axis = |c: usize| {
                let (sub, target_sub) = if c == 0 { (1, 1) } else { (sub, target_sub) };
                let (used, becomes) = (used / sub, becomes / target_sub);
                let scale = ((used << 16) + (becomes >> 1)) / becomes;
                Axis {
                    offset: scaled[0] / target_sub,
                    scale,
                    add: -((scale * phases[c] + 8) >> 4),
                    region: (region[0] / sub) << 4,
                    limit: size / sub as usize,
                }
            };
            Ok(([axis(0), axis(1)], (used, becomes)))
        };
        let (x, x_size) = direction(0)?;
        let (y, y_size) = direction(1)?;
        Ok(Grid { axes: [[x[0], y[0]], [x[1], y[1]]], sizes: [x_size, y_size] })
    }

    /// Whether each sample stays where it is.
    fn is_identity(&self, from: &Sps, to: &Sps) -> bool {
        let same = |axis: &Axis| axis.add == 0 && axis.offset * 16 == axis.region;
        (from.width, from.height) == (to.width, to.height)
            && self.sizes.iter().all(|(used, becomes)| used == becomes)
            && self.axes.iter().flatten().all(same)
    }
}

/// Makes pictures of a lower layer fit for reference.
pub(crate) struct Converter {
    grid: Grid,
    colours: Option<Arc<ColourMap>>,
}

impl Converter {
    /// Fills all of `target`. Waits for parts of `source` that are not there.
    pub fn convert(&self, source: &RefPicture, target: &RefPicture) {
        let planes = target.sps.chroma.planes();
        let mut resamplers: Vec<_> =
            (0..planes).map(|c| self.resampler(c, source, target)).collect();
        for index in 0..target.band_count() {
            let mut band = Band::default();
            for (c, resampler) in resamplers.iter_mut().enumerate() {
                let rows = target.band_rows(c, index);
                let bit_depth = target.sps.bit_depth(c);
                let mut samples =
                    Samples::with_capacity(bit_depth, rows.len() * target.plane_width(c));
                for y in rows {
                    samples.push(resampler.row(y));
                }
                band.planes[c] = samples;
            }
            for y in target.band_rows(0, index).step_by(16) {
                let columns = (0..target.sps.width).step_by(16);
                band.motion.extend(columns.map(|x| self.motion(source, x, y)));
            }
            target.publish(index, band);
        }
        target.finish(source.damaged(), HashCheck::None);
    }

    fn resampler<'a>(
        &'a self,
        c: usize,
        source: &'a RefPicture,
        target: &RefPicture,
    ) -> Resampler<'a> {
        let [x, y] = self.grid.axes[c.min(1)];
        let columns = (0..target.plane_width(c)).map(|column| x.position(column));
        let depth = match &self.colours {
            Some(map) => map.output[c.min(1)],
            None => source.sps.bit_depth(c),
        };
        Resampler {
            source: Source { picture: source, colours: self.colours.as_deref() },
            c,
            columns: columns.map(|at| (at >> 4, (at & 15) as usize)).collect(),
            rows: y,
            width: x.limit,
            shift: depth - 8,
            bit_depth: target.sps.bit_depth(c),
            lines: (0..8).map(|_| (usize::MAX, Vec::new())).collect(),
            input: Vec::new(),
            output: Vec::new(),
        }
    }

    /// Motion for the block of 16x16 luma samples at a position (H.8.1.4.3).
    fn motion(&self, source: &RefPicture, x: usize, y: usize) -> StoredMotion {
        let place = |d: usize, at: usize| {
            let Axis { offset, scale, region, limit, .. } = self.grid.axes[0][d];
            let at = (((at as i64 + 8 - offset) * scale + (1 << 15)) >> 16) + region / 16;
            usize::try_from((at + 4) >> 4 << 4).ok().filter(|&at| at < limit)
        };
        let (Some(x), Some(y)) = (place(0, x), place(1, y)) else {
            return StoredMotion::default();
        };
        let component = |d: usize, v: i16| {
            let (used, becomes) = self.grid.sizes[d];
            if used == becomes {
                return v;
            }
            let scale = (((becomes << 8) + (used >> 1)) / used).clamp(-4096, 4095);
            let product = scale * v as i64;
            (product.signum() * ((product.abs() + 127) >> 8)).clamp(-32768, 32767) as i16
        };
        let lists = source.motion(x, y).lists;
        let scaled = |mv: Mv| Mv(component(0, mv.0), component(1, mv.1));
        StoredMotion { lists: lists.map(|list| list.map(|(mv, info)| (scaled(mv), info))) }
    }
}

/// Filters one plane (H.8.1.4.2).
struct Resampler<'a> {
    source: Source<'a>,
    c: usize,
    /// Sample and phase for each column.
    columns: Vec<(i64, usize)>,
    rows: Axis,
    /// Width of the plane in the lower layer.
    width: usize,
    /// Bits that the horizontal filter drops.
    shift: u32,
    bit_depth: u32,
    /// Rows after the horizontal filter with their numbers. Each one has its
    /// place by the lowest bits of the number.
    lines: Vec<(usize, Vec<i32>)>,
    /// A row of the lower layer.
    input: Vec<u16>,
    output: Vec<u16>,
}

impl Resampler<'_> {
    fn row(&mut self, y: usize) -> &[u16] {
        if self.c == 0 {
            self.filter_row(y, &LUMA_FILTER)
        } else {
            self.filter_row(y, &CHROMA_FILTER)
        }
        &self.output
    }

    fn filter_row<const N: usize>(&mut self, y: usize, filters: &[[i32; N]; 16]) {
        let at = self.rows.position(y);
        let filter = &filters[(at & 15) as usize];
        let first = (at >> 4) - (N as i64 / 2 - 1);
        let last = self.rows.limit as i64 - 1;
        let numbers: [usize; N] =
            std::array::from_fn(|n| (first + n as i64).clamp(0, last) as usize);
        for number in numbers {
            self.prepare_line(number, filters);
        }
        let lines = numbers.map(|number| &self.lines[number % 8].1[..]);
        let shift = 20 - self.bit_depth;
        let max = (1 << self.bit_depth) - 1;
        self.output.clear();
        self.output.extend((0..self.columns.len()).map(|x| {
            let sum: i32 = lines.iter().zip(filter).map(|(line, f)| line[x] * f).sum();
            ((sum + (1 << (shift - 1))) >> shift).clamp(0, max) as u16
        }));
    }

    /// Filters a row of the lower layer unless that has been done.
    fn prepare_line<const N: usize>(&mut self, number: usize, filters: &[[i32; N]; 16]) {
        let (current, line) = &mut self.lines[number % 8];
        if *current == number {
            return;
        }
        *current = number;
        self.source.row(self.c, number, self.width, &mut self.input);
        let input = &self.input[..];
        let last = input.len() as i64 - 1;
        line.clear();
        line.extend(self.columns.iter().map(|&(at, phase)| {
            let first = at - (N as i64 / 2 - 1);
            let filter = &filters[phase];
            let sum: i32 = match usize::try_from(first).ok().and_then(|f| input.get(f..f + N)) {
                Some(samples) => samples.iter().zip(filter).map(|(&s, f)| s as i32 * f).sum(),
                None => {
                    let sample = |n: usize| input[(first + n as i64).clamp(0, last) as usize];
                    filter.iter().enumerate().map(|(n, f)| sample(n) as i32 * f).sum()
                }
            };
            sum >> self.shift
        }));
    }
}

/// Table that converts colours (F.7.3.2.3.5).
#[derive(Debug)]
pub(crate) struct ColourMap {
    /// Layers that it is for.
    layers: Vec<u8>,
    /// Bits per sample before and after, for luma and chroma.
    input: [u32; 2],
    output: [u32; 2],
    /// Number of parts of the chroma range as a power of two, and of luma.
    depth: u32,
    luma_depth: u32,
    /// Where Cb and Cr are divided if there are two parts.
    thresholds: [i32; 2],
    /// Coefficients for each part and output component. The order is luma,
    /// Cb, Cr.
    table: Vec<[[i32; 4]; 3]>,
}

impl ColourMap {
    fn parse(r: &mut BitReader) -> Result<ColourMap> {
        const WHAT: &str = "colour mapping table";
        let count = r.ue_max(61, WHAT)? + 1;
        let layers = (0..count).map(|_| Ok(r.bits(6)? as u8)).collect::<Result<_>>()?;
        let depth = r.bits(2)?;
        let luma_depth = depth + r.bits(2)?;
        if depth > 1 || luma_depth > 3 {
            return Err(Error::Invalid(WHAT));
        }
        let mut bits = || Ok(8 + r.ue_max(8, WHAT)?);
        let (input, output) = ([bits()?, bits()?], [bits()?, bits()?]);
        if output[0] > input[0] + 8 || input[0] > output[0] {
            return Err(Error::Invalid(WHAT));
        }
        let quantization = r.bits(2)?;
        let dropped = quantization + r.bits(2)? + 1;
        let low_bits = (10 + input[0] - output[0]).saturating_sub(dropped);
        let mut thresholds = [1 << (input[1] - 1); 2];
        if depth == 1 {
            for threshold in &mut thresholds {
                *threshold = r.se()?.saturating_add(*threshold);
            }
        }
        let mut map = ColourMap {
            layers,
            input,
            output,
            depth,
            luma_depth,
            thresholds,
            table: vec![[[0; 4]; 3]; 1 << (luma_depth + 2 * depth)],
        };
        map.parse_octants(r, 0, [0; 3], low_bits, quantization)?;
        // The coefficients are differences to the part with less luma.
        let chroma_parts = 1 << (2 * depth);
        for i in 0..map.table.len() {
            for c in 0..3 {
                for j in 0..4 {
                    map.table[i][c][j] += match i.checked_sub(chroma_parts) {
                        Some(before) => map.table[before][c][j],
                        None => (j == c) as i32 * 1024,
                    };
                }
            }
        }
        Ok(map)
    }

    fn index(&self, y: usize, cb: usize, cr: usize) -> usize {
        (y << self.depth | cb) << self.depth | cr
    }

    fn parse_octants(
        &mut self,
        r: &mut BitReader,
        depth: u32,
        [y, cb, cr]: [usize; 3],
        low_bits: u32,
        quantization: u32,
    ) -> Result<()> {
        let parts = 1 << (self.luma_depth - self.depth);
        if depth < self.depth && r.flag()? {
            for part in 0..8 {
                let [k, m, n] = [part >> 2, part >> 1 & 1, part & 1];
                let position = [y + parts * k, cb + m, cr + n];
                self.parse_octants(r, depth + 1, position, low_bits, quantization)?;
            }
            return Ok(());
        }
        for i in 0..parts {
            let mut residual = [[0; 4]; 3];
            for j in 0..4 {
                if !r.flag()? {
                    continue;
                }
                for component in &mut residual {
                    let high = r.ue_max(1 << 12, "colour mapping table")?;
                    let value = (high << low_bits | r.bits(low_bits)?) as i32;
                    let negative = value != 0 && r.flag()?;
                    component[j] = if negative { -value } else { value } << quantization;
                }
            }
            let at = self.index(y + (i << (self.depth - depth)), cb, cr);
            self.table[at] = residual;
        }
        Ok(())
    }

    /// Converts a sample. `y`, `cb` and `cr` belong to the same place.
    fn map(&self, c: usize, y: i32, cb: i32, cr: i32) -> u16 {
        let [luma_bits, _] = self.input;
        let part = |v: i32, threshold: i32| (self.depth == 1 && v >= threshold) as usize;
        let [u, v] = self.thresholds;
        let index =
            self.index((y >> (luma_bits - self.luma_depth)) as usize, part(cb, u), part(cr, v));
        let [a, b, d, offset] = self.table[index][c];
        let shift = 10 + luma_bits - self.output[0];
        let sum = (a * y).wrapping_add(b * cb).wrapping_add(d * cr);
        let value = (sum.wrapping_add(1 << (shift - 1)) >> shift).wrapping_add(offset);
        value.clamp(0, (1 << self.output[c.min(1)]) - 1) as u16
    }
}

/// Rows of the lower layer after the conversion of colours.
struct Source<'a> {
    picture: &'a RefPicture,
    colours: Option<&'a ColourMap>,
}

impl Source<'_> {
    fn row(&self, c: usize, y: usize, width: usize, out: &mut Vec<u16>) {
        out.clear();
        let picture = self.picture;
        if c >= picture.sps.chroma.planes() {
            out.resize(width, 1 << (picture.sps.bit_depth(c) - 1));
            return;
        }
        let Some(map) = self.colours else {
            picture.copy_row(c, y, 0..width, out);
            return;
        };
        let (sx, sy) = picture.sps.chroma.subsampling();
        let copy = |c: usize, y: usize| {
            let mut row = Vec::new();
            picture.copy_row(c, y, 0..picture.plane_width(c), &mut row);
            row
        };
        if c > 0 {
            let first = copy(0, y * sy);
            let [cb, cr] = [copy(1, y), copy(2, y)];
            let second = if (sx, sy) == (2, 2) { copy(0, y * sy + 1) } else { first.clone() };
            out.extend((0..width).map(|x| {
                let luma = (first[x * sx] as i32 + second[x * sx] as i32 + 1) >> 1;
                map.map(c, luma, cb[x] as i32, cr[x] as i32)
            }));
            return;
        }
        let luma = copy(0, y);
        // The nearest chroma row counts three times as much as the next one.
        let near = y / sy;
        let last = picture.plane_height(1) - 1;
        let next = if y % 2 == 0 { near.saturating_sub(1) } else { (near + 1).min(last) };
        let next = if sy == 2 { next } else { near };
        let rows = [1, 2].map(|c| {
            let (near, next) = (copy(c, near), copy(c, next));
            let sums = near.iter().zip(&next).map(|(&a, &b)| 3 * a as i32 + b as i32);
            sums.collect::<Vec<_>>()
        });
        let chroma = |row: &[i32], x: usize| {
            let at = x / sx;
            if sx == 2 && x % 2 == 1 {
                (row[at] + row[(at + 1).min(row.len() - 1)] + 4) >> 3
            } else {
                (row[at] + 2) >> 2
            }
        };
        out.extend(
            (0..width)
                .map(|x| map.map(0, luma[x] as i32, chroma(&rows[0], x), chroma(&rows[1], x))),
        );
    }
}
