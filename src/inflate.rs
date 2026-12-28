//! Decompression of zlib data (RFC 1950 and 1951).

use crate::error::{Error, Result};

const MAX_BITS: usize = 15;
const WRONG: Error = Error::Invalid("zlib data");

/// Bits of a stream, least significant first.
struct Bits<'a> {
    data: &'a [u8],
    /// Bits that have been taken from `data` but not used.
    value: u32,
    count: u32,
}

impl Bits<'_> {
    /// Reads up to 16 bits.
    fn take(&mut self, n: u32) -> Result<usize> {
        while self.count < n {
            let (&byte, rest) = self.data.split_first().ok_or(Error::Truncated)?;
            self.data = rest;
            self.value |= (byte as u32) << self.count;
            self.count += 8;
        }
        let value = self.value & ((1 << n) - 1);
        self.value >>= n;
        self.count -= n;
        Ok(value as usize)
    }
}

/// A Huffman code in the form of the number of codes of each length and the
/// symbols in the order of their codes.
struct Code {
    counts: [u16; MAX_BITS + 1],
    symbols: Vec<u16>,
}

impl Code {
    fn new(lengths: &[u8]) -> Result<Code> {
        let mut counts = [0; MAX_BITS + 1];
        for &length in lengths {
            counts[length as usize] += 1;
        }
        counts[0] = 0;
        let mut free = 1i32;
        for &count in &counts[1..] {
            free = 2 * free - count as i32;
            if free < 0 {
                return Err(WRONG);
            }
        }
        let mut symbols: Vec<_> = (0..lengths.len()).filter(|&s| lengths[s] != 0).collect();
        symbols.sort_by_key(|&s| lengths[s]);
        Ok(Code { counts, symbols: symbols.into_iter().map(|s| s as u16).collect() })
    }

    fn read(&self, bits: &mut Bits) -> Result<usize> {
        // Code, first code of its length and number of the shorter ones.
        let (mut code, mut first, mut index) = (0, 0, 0);
        for &count in &self.counts[1..] {
            let count = count as usize;
            code |= bits.take(1)?;
            if code < first + count {
                return Ok(self.symbols[index + code - first] as usize);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(WRONG)
    }
}

/// Decompresses `data`, up to `limit` bytes.
pub(crate) fn inflate(data: &[u8], limit: usize) -> Result<Vec<u8>> {
    let &[method, flags, ref body @ ..] = data else { return Err(Error::Truncated) };
    if method & 15 != 8 || flags & 0x20 != 0 || u16::from_be_bytes([method, flags]) % 31 != 0 {
        return Err(WRONG);
    }
    let bits = &mut Bits { data: body, value: 0, count: 0 };
    let mut out = Vec::new();
    loop {
        let last = bits.take(1)? == 1;
        match bits.take(2)? {
            0 => stored(bits, &mut out, limit)?,
            1 => {
                let mut lengths = [8; 288];
                lengths[144..256].fill(9);
                lengths[256..280].fill(7);
                block(bits, &Code::new(&lengths)?, &Code::new(&[5; 30])?, &mut out, limit)?;
            }
            2 => {
                let (literals, distances) = codes(bits)?;
                block(bits, &literals, &distances, &mut out, limit)?;
            }
            _ => return Err(WRONG),
        }
        if last {
            // A checksum follows. Video has better means to detect errors.
            return Ok(out);
        }
    }
}

/// Copies a block without compression.
fn stored(bits: &mut Bits, out: &mut Vec<u8>, limit: usize) -> Result<()> {
    // It starts at a full byte, and at most 7 bits have been read in advance.
    bits.take(bits.count % 8)?;
    let size = bits.take(16)?;
    if bits.take(16)? != size ^ 0xffff {
        return Err(WRONG);
    }
    let data = bits.data.get(..size).ok_or(Error::Truncated)?;
    if out.len() + size > limit {
        return Err(Error::TooLarge);
    }
    out.extend(data);
    bits.data = &bits.data[size..];
    Ok(())
}

/// Reads the codes for a block, which are compressed as well.
fn codes(bits: &mut Bits) -> Result<(Code, Code)> {
    const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
    let literals = bits.take(5)? + 257;
    let total = literals + bits.take(5)? + 1;
    let count = bits.take(4)? + 4;
    let mut lengths = [0; 19];
    for &symbol in &ORDER[..count] {
        lengths[symbol] = bits.take(3)? as u8;
    }
    let code = Code::new(&lengths)?;
    let mut lengths = Vec::with_capacity(total);
    while lengths.len() < total {
        let (value, repeat) = match code.read(bits)? {
            16 => (*lengths.last().ok_or(WRONG)?, 3 + bits.take(2)?),
            17 => (0, 3 + bits.take(3)?),
            18 => (0, 11 + bits.take(7)?),
            length => (length as u8, 1),
        };
        lengths.resize(lengths.len() + repeat, value);
    }
    if lengths.len() > total {
        return Err(WRONG);
    }
    Ok((Code::new(&lengths[..literals])?, Code::new(&lengths[literals..])?))
}

fn block(
    bits: &mut Bits,
    literals: &Code,
    distances: &Code,
    out: &mut Vec<u8>,
    limit: usize,
) -> Result<()> {
    loop {
        let symbol = literals.read(bits)?;
        if out.len() >= limit && symbol != 256 {
            return Err(Error::TooLarge);
        }
        let (base, extra) = match symbol {
            0..=255 => {
                out.push(symbol as u8);
                continue;
            }
            256 => return Ok(()),
            257..=284 => steps(symbol - 257, 4),
            285 => (255, 0),
            _ => return Err(WRONG),
        };
        let length = 3 + base + bits.take(extra)?;
        let symbol = distances.read(bits)?;
        if symbol >= 30 {
            return Err(WRONG);
        }
        let (base, extra) = steps(symbol, 2);
        let distance = 1 + base + bits.take(extra)?;
        if out.len() + length > limit {
            return Err(Error::TooLarge);
        }
        let start = out.len().checked_sub(distance).ok_or(WRONG)?;
        for i in start..start + length {
            out.push(out[i]);
        }
    }
}

/// Smallest value and number of extra bits for a symbol. After two groups of
/// `group` symbols, each group has one more bit than the one before.
fn steps(symbol: usize, group: usize) -> (usize, u32) {
    let extra = (symbol / group).saturating_sub(1);
    (if extra == 0 { symbol } else { (group + symbol % group) << extra }, extra as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinds_of_blocks() {
        // "aaaaaaaaaa", compressed with the fixed codes.
        let fixed = [120, 156, 75, 76, 132, 1, 0, 20, 225, 3, 203];
        assert_eq!(inflate(&fixed, 100), Ok(vec![b'a'; 10]));
        assert_eq!(inflate(&fixed, 9), Err(Error::TooLarge));
        assert_eq!(inflate(&fixed[..4], 100), Err(Error::Truncated));
        let stored = [0x78, 0x01, 1, 2, 0, 0xfd, 0xff, 5, 6, 0, 0, 0, 0];
        assert_eq!(inflate(&stored, 100), Ok(vec![5, 6]));
        assert_eq!(inflate(&[0x78, 0x9d, 0], 100), Err(WRONG));
    }

    #[test]
    fn lengths_and_distances() {
        assert_eq!(
            [0, 7, 8, 11, 12, 27].map(|s| steps(s, 4)).map(|s| s.0 + 3),
            [3, 10, 11, 17, 19, 227]
        );
        assert_eq!([0, 3, 4, 5, 29].map(|s| steps(s, 2)).map(|s| s.0 + 1), [1, 4, 5, 7, 24577]);
    }
}
