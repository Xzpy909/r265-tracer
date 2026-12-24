//! Residual coding syntax and scaling (H.265 7.3.8.11, 9.3.4.2.4 to 9.3.4.2.7, 8.6.3).

use crate::cabac::{self, Cabac, Contexts};
use crate::error::{Error, Result};
use crate::intra;
use crate::params::SpsTools;
use crate::transform::{Differences, Precision};

/// Up-right diagonal scan of a square block (6.5.3) as (x, y).
pub(crate) fn diagonal_scan(size: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..2 * size - 1).flat_map(move |d| {
        (0..=d).filter(move |&x| x < size && d - x < size).map(move |x| (x, d - x))
    })
}

const DIAGONAL: u8 = 0;
const HORIZONTAL: u8 = 1;
const VERTICAL: u8 = 2;

/// Coefficient scan for an intra block (7.4.9.11). `full_resolution` is true
/// for luma and for chroma in 4:4:4.
pub(crate) fn scan_index(log2_size: u32, full_resolution: bool, mode: u8) -> u8 {
    if log2_size == 2 || (log2_size == 3 && full_resolution) {
        match mode {
            6..=14 => return VERTICAL,
            22..=30 => return HORIZONTAL,
            _ => {}
        }
    }
    DIAGONAL
}

/// Positions as (x, y) for each scan index of blocks of 1, 2, 4 and 8 units.
static SCANS: [[[(u8, u8); 64]; 4]; 3] = {
    let mut scans = [[[(0u8, 0u8); 64]; 4]; 3];
    let mut log2 = 0;
    while log2 < 4 {
        let size = 1usize << log2;
        let mut i = 0;
        while i < size * size {
            let (major, minor) = ((i / size) as u8, (i % size) as u8);
            scans[HORIZONTAL as usize][log2][i] = (minor, major);
            scans[VERTICAL as usize][log2][i] = (major, minor);
            i += 1;
        }
        let mut n = 0;
        let mut d = 0;
        while d < 2 * size - 1 {
            let mut x = 0;
            while x <= d {
                if x < size && d - x < size {
                    scans[DIAGONAL as usize][log2][n] = (x as u8, (d - x) as u8);
                    n += 1;
                }
                x += 1;
            }
            d += 1;
        }
        log2 += 1;
    }
    scans
};

const SIG_CTX_4X4: [u8; 16] = [0, 1, 4, 5, 2, 3, 4, 5, 6, 6, 8, 8, 7, 7, 8, 8];

/// Context by position in a sub-block, for each pattern of coded neighbours.
const SIG_CTX_PATTERN: [[u8; 16]; 4] = [
    [2, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
    [2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    [2, 1, 0, 0, 2, 1, 0, 0, 2, 1, 0, 0, 2, 1, 0, 0],
    [2; 16],
];

const LEVEL_SCALE: [i64; 6] = [40, 45, 51, 57, 64, 72];

pub(crate) struct ResidualParams<'a> {
    pub log2_size: u32,
    pub is_luma: bool,
    pub scan: u8,
    pub sign_data_hiding: bool,
    /// Largest block whose transform can be skipped, if any can.
    pub transform_skip_log2: Option<u32>,
    /// Prediction mode of an intra block.
    pub intra_mode: Option<u8>,
    pub tools: SpsTools,
    /// cu_transquant_bypass_flag
    pub bypass: bool,
    /// QP including the bit depth offset.
    pub qp: i32,
    pub bit_depth: u32,
    pub precision: Precision,
    pub scaling: Option<&'a [u8]>,
}

pub(crate) struct ResidualInfo {
    pub transform_skip: bool,
    pub differences: Option<Differences>,
    /// Size of the top left area that contains all nonzero coefficients.
    pub columns: usize,
    pub rows: usize,
}

/// Parses one block and stores its scaled coefficients in `coeffs`, which
/// must be zero before the call.
pub(crate) fn decode(
    c: &mut Cabac,
    ctx: &mut Contexts,
    p: &ResidualParams,
    coeffs: &mut [i32],
) -> Result<ResidualInfo> {
    let log2 = p.log2_size;
    let chroma = !p.is_luma as usize;
    let transform_skip = p.transform_skip_log2.is_some_and(|max| log2 <= max)
        && !p.bypass
        && c.bin(&mut ctx[cabac::TRANSFORM_SKIP + chroma]);
    let no_transform = transform_skip || p.bypass;
    let differences = match p.intra_mode {
        _ if !no_transform => None,
        Some(intra::HORIZONTAL) if p.tools.implicit_rdpcm => Some(Differences::Horizontal),
        Some(intra::VERTICAL) if p.tools.implicit_rdpcm => Some(Differences::Vertical),
        None if p.tools.explicit_rdpcm && c.bin(&mut ctx[cabac::EXPLICIT_RDPCM + chroma]) => {
            Some(if c.bin(&mut ctx[cabac::EXPLICIT_RDPCM_DIR + chroma]) {
                Differences::Vertical
            } else {
                Differences::Horizontal
            })
        }
        _ => None,
    };

    let (last_x, last_y) = last_position(c, ctx, p);

    let scans = &SCANS[p.scan as usize];
    let positions = &scans[2];
    let sub_blocks = &scans[log2 as usize - 2];
    let last_sub = position_index(sub_blocks, last_x >> 2, last_y >> 2);
    let last_pos = position_index(positions, last_x & 3, last_y & 3);

    let range = p.precision.coefficient_bits;
    let shift = p.bit_depth + log2 + 10 - range;
    let scale = LEVEL_SCALE[(p.qp % 6) as usize] << (p.qp / 6);
    let round = 1i64 << (shift - 1);
    // Scaling lists only apply to small blocks if there is no transform.
    let scaling = p.scaling.filter(|_| !transform_skip || log2 == 2);
    let statistic = 2 * (1 - chroma) + no_transform as usize;

    let (sig_base, sig_offset) = match (p.is_luma, log2) {
        (true, 3) => (cabac::SIG_COEFF, if p.scan == DIAGONAL { 9 } else { 15 }),
        (true, _) => (cabac::SIG_COEFF, 21),
        (false, 3) => (cabac::SIG_COEFF + 27, 9),
        (false, _) => (cabac::SIG_COEFF + 27, 12),
    };

    let mut coded = [[false; 9]; 9];
    let mut greater1_ctx = 1usize;
    let mut info = ResidualInfo { transform_skip, differences, columns: 0, rows: 0 };

    for i in (0..=last_sub).rev() {
        let (xs, ys) = (sub_blocks[i].0 as usize, sub_blocks[i].1 as usize);
        let (right, below) = (coded[ys][xs + 1], coded[ys + 1][xs]);
        let mut infer_dc = false;
        let sub_coded = if i < last_sub && i > 0 {
            infer_dc = true;
            c.bin(&mut ctx[cabac::CODED_SUB_BLOCK + 2 * chroma + (right | below) as usize])
        } else {
            true
        };
        if !sub_coded {
            continue;
        }
        coded[ys][xs] = true;

        // Significant coefficients, as scan positions in decreasing order.
        let mut significant = [0u8; 16];
        let mut count = 0;
        let first = if i == last_sub {
            significant[0] = last_pos as u8;
            count = 1;
            last_pos
        } else {
            16
        };
        let pattern = &SIG_CTX_PATTERN[right as usize | (below as usize) << 1];
        let sub_offset = sig_offset + if p.is_luma && i > 0 { 3 } else { 0 };
        for n in (0..first).rev() {
            let sig = if n == 0 && infer_dc {
                true
            } else {
                let (x, y) = positions[n];
                let at = (y << 2 | x) as usize;
                let context = if p.tools.transform_skip_context && no_transform {
                    cabac::SIG_COEFF_SKIP + chroma
                } else if log2 == 2 {
                    sig_base + SIG_CTX_4X4[at] as usize
                } else if n == 0 && i == 0 {
                    sig_base
                } else {
                    sig_base + pattern[at] as usize + sub_offset
                };
                c.bin(&mut ctx[context])
            };
            if sig {
                significant[count] = n as u8;
                count += 1;
                infer_dc = false;
            }
        }
        if count == 0 {
            continue;
        }
        let significant = &significant[..count];

        // Levels.
        let mut levels = [1i32; 16];
        let mut ctx_set = if i == 0 || chroma == 1 { 0 } else { 2 };
        if i != last_sub && greater1_ctx == 0 {
            ctx_set += 1;
        }
        greater1_ctx = 1;
        let mut first_greater1 = None;
        for (k, level) in levels[..count.min(8)].iter_mut().enumerate() {
            let inc = ctx_set * 4 + greater1_ctx + 16 * chroma;
            if c.bin(&mut ctx[cabac::GREATER1 + inc]) {
                *level = 2;
                greater1_ctx = 0;
                first_greater1.get_or_insert(k);
            } else if greater1_ctx > 0 && greater1_ctx < 3 {
                greater1_ctx += 1;
            }
        }
        if let Some(k) = first_greater1 {
            levels[k] += c.bin(&mut ctx[cabac::GREATER2 + ctx_set + 4 * chroma]) as i32;
        }

        // Level from which on a coefficient has a remainder.
        let full = |k: usize| match first_greater1 {
            _ if k >= 8 => 1,
            Some(f) if f == k => 3,
            _ => 2,
        };
        if p.tools.bypass_alignment && (0..count).any(|k| levels[k] == full(k)) {
            c.align_bypass();
        }

        let hide_sign = p.sign_data_hiding
            && !p.bypass
            && differences.is_none()
            && significant[0] - significant[count - 1] > 3;
        let sign_count = count - hide_sign as usize;
        let signs = c.bypass_bits(sign_count as u32) << (32 - sign_count as u32);

        let persistent = p.tools.persistent_rice;
        let mut rice = if persistent { ctx.levels[statistic] as u32 / 4 } else { 0 };
        let mut first_remainder = true;
        let mut sum = 0;
        for (k, &n) in significant.iter().enumerate() {
            let mut level = levels[k] as i64;
            if levels[k] == full(k) {
                let remainder = remaining_level(c, rice, p.tools.extended_precision, range)?;
                level += remainder;
                if persistent && first_remainder {
                    adapt(&mut ctx.levels[statistic], remainder);
                }
                first_remainder = false;
                if level > 3 << rice {
                    rice = if persistent { rice + 1 } else { (rice + 1).min(4) };
                }
            }
            sum += level;
            let negative = if k < sign_count { signs << k >> 31 != 0 } else { sum & 1 != 0 };
            if negative {
                level = -level;
            }
            // Streams must not contain levels beyond the range.
            #[cfg(test)]
            if c.generator.is_some() && p.precision.clamp(level) as i64 != level {
                return Err(Error::Invalid("coefficient level"));
            }
            let level = p.precision.clamp(level) as i64;

            let x = xs << 2 | positions[n as usize].0 as usize;
            let y = ys << 2 | positions[n as usize].1 as usize;
            let at = y << log2 | x;
            info.columns = info.columns.max(x + 1);
            info.rows = info.rows.max(y + 1);
            coeffs[at] = if p.bypass {
                level as i32
            } else {
                let factor = scaling.map_or(16, |m| m[at] as i64);
                p.precision.clamp((level * factor * scale + round) >> shift)
            };
        }
    }
    c.check()?;
    Ok(info)
}

/// Updates StatCoeff with the first remainder of a sub-block (9.3.4.2.6).
fn adapt(statistic: &mut u8, remainder: i64) {
    let rice = *statistic / 4;
    if remainder >= 3 << rice {
        *statistic += 1;
    } else if 2 * remainder < 1 << rice && *statistic > 0 {
        *statistic -= 1;
    }
}

fn position_index(scan: &[(u8, u8)], x: usize, y: usize) -> usize {
    scan.iter().position(|&p| p == (x as u8, y as u8)).unwrap_or(0)
}

/// Position of the last significant coefficient.
fn last_position(c: &mut Cabac, ctx: &mut Contexts, p: &ResidualParams) -> (usize, usize) {
    let log2 = p.log2_size;
    let (offset, shift) = if p.is_luma {
        (3 * (log2 - 2) + ((log2 - 1) >> 2), (log2 + 1) >> 2)
    } else {
        (15, log2 - 2)
    };
    let max = 2 * log2 - 1;
    let mut prefix = |base: usize| {
        let mut n = 0;
        while n < max && c.bin(&mut ctx[base + (offset + (n >> shift)) as usize]) {
            n += 1;
        }
        n
    };
    let x_prefix = prefix(cabac::LAST_X_PREFIX);
    let y_prefix = prefix(cabac::LAST_Y_PREFIX);
    let mut position = |prefix: u32| {
        if prefix > 3 {
            let bits = (prefix >> 1) - 1;
            (((2 + (prefix & 1)) << bits) + c.bypass_bits(bits)) as usize
        } else {
            prefix as usize
        }
    };
    let x = position(x_prefix);
    let y = position(y_prefix);
    if p.scan == VERTICAL {
        (y, x)
    } else {
        (x, y)
    }
}

/// coeff_abs_level_remaining (9.3.3.11). With `limited`, codes are at most 32
/// bins long and the longest ones hold `range` bits.
fn remaining_level(c: &mut Cabac, rice: u32, limited: bool, range: u32) -> Result<i64> {
    // Only damaged streams have more bits than a level can have, here and below.
    if rice > 32 {
        return Err(Error::Invalid("coefficient level"));
    }
    let mut prefix = 0;
    while c.bypass() {
        prefix += 1;
        if limited && prefix == 32 - range {
            let bits = prefix - 3;
            return Ok((((1i64 << bits) + 2) << rice) + c.bypass_bits(range) as i64);
        }
        if prefix > 28 {
            return Err(Error::Invalid("coefficient level"));
        }
    }
    if rice + prefix.saturating_sub(3) > 32 {
        return Err(Error::Invalid("coefficient level"));
    }
    Ok(if prefix <= 3 {
        ((prefix as i64) << rice) + c.bypass_bits(rice) as i64
    } else {
        let bits = prefix - 3;
        (((1i64 << bits) + 2) << rice) + c.bypass_bits(bits + rice) as i64
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bins that are all ones make the largest levels, which must not
    /// overflow the adaptation however often they come.
    #[test]
    fn huge_levels_are_refused() {
        for limited in [false, true] {
            let data = [0xff; 4096];
            let mut c = Cabac::new(&data, 0);
            let mut statistic = 0;
            let result = (0..400).try_for_each(|_| {
                let rice = statistic as u32 / 4;
                let level = remaining_level(&mut c, rice, limited, 15)?;
                adapt(&mut statistic, level);
                Ok(())
            });
            assert_eq!(result, Err(Error::Invalid("coefficient level")));
        }
    }
}
