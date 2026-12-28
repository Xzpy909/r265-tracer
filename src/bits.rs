//! Reading of NAL units and of the fixed and Exp-Golomb codes in headers.

use crate::error::{Error, Result};

/// Removes the emulation prevention bytes from a NAL unit (H.265 7.3.1.1).
pub(crate) fn unescape(nal: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(nal.len());
    let mut zeros = 0;
    for &b in nal {
        if zeros >= 2 && b == 3 {
            zeros = 0;
            continue;
        }
        zeros = if b == 0 { zeros + 1 } else { 0 };
        out.push(b);
    }
    out
}

/// Whether a NAL unit is the start of a key frame, where decoding can begin.
///
/// Parameter sets may precede the key frame; the decoder needs those as well.
pub fn starts_key_frame(nal: &[u8]) -> bool {
    matches!(nal, [first, _, third, ..] if (16..=21).contains(&(first >> 1)) && third >> 7 == 1)
}

/// Splits an Annex B byte stream into NAL units.
///
/// The units are what [`Decoder::push_nal`](crate::Decoder::push_nal) takes.
pub fn split_annex_b(data: &[u8]) -> Vec<&[u8]> {
    let mut starts = Vec::new();
    let mut i = 0;
    while i + 3 <= data.len() {
        if data[i..i + 3] == [0, 0, 1] {
            starts.push(i);
            i += 3;
        } else {
            i += 1;
        }
    }
    let mut nals = Vec::with_capacity(starts.len());
    for (n, &start) in starts.iter().enumerate() {
        let end = starts.get(n + 1).copied().unwrap_or(data.len());
        let mut nal = &data[start + 3..end];
        while let [rest @ .., 0] = nal {
            nal = rest;
        }
        if !nal.is_empty() {
            nals.push(nal);
        }
    }
    nals
}

pub(crate) struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        BitReader { data, pos: 0 }
    }

    pub fn flag(&mut self) -> Result<bool> {
        let byte = *self.data.get(self.pos >> 3).ok_or(Error::Truncated)?;
        let bit = byte >> (7 - (self.pos & 7)) & 1;
        self.pos += 1;
        Ok(bit != 0)
    }

    /// Reads up to 32 bits, most significant first.
    pub fn bits(&mut self, n: u32) -> Result<u32> {
        debug_assert!(n <= 32);
        let mut v = 0u32;
        for _ in 0..n {
            v = v << 1 | self.flag()? as u32;
        }
        Ok(v)
    }

    pub fn skip(&mut self, n: usize) -> Result<()> {
        let pos = self.pos.checked_add(n).ok_or(Error::Truncated)?;
        if pos > self.data.len() * 8 {
            return Err(Error::Truncated);
        }
        self.pos = pos;
        Ok(())
    }

    /// Goes to the start of the next byte, unless it is at one.
    pub fn align(&mut self) {
        self.pos = self.pos.next_multiple_of(8);
    }

    /// Number of bits before the current position.
    pub fn position(&self) -> usize {
        self.pos
    }

    /// ue(v)
    pub fn ue(&mut self) -> Result<u32> {
        let mut zeros = 0;
        while !self.flag()? {
            zeros += 1;
            if zeros > 31 {
                return Err(Error::Invalid("Exp-Golomb code too long"));
            }
        }
        Ok((1u32 << zeros) - 1 + self.bits(zeros)?)
    }

    /// ue(v) that must not exceed `max`.
    pub fn ue_max(&mut self, max: u32, what: &'static str) -> Result<u32> {
        let v = self.ue()?;
        if v > max {
            return Err(Error::Invalid(what));
        }
        Ok(v)
    }

    /// se(v)
    pub fn se(&mut self) -> Result<i32> {
        let k = self.ue()? as i64;
        Ok(if k & 1 == 1 { (k + 1) / 2 } else { -(k / 2) } as i32)
    }

    /// se(v) that must lie within `min..=max`.
    pub fn se_range(&mut self, min: i32, max: i32, what: &'static str) -> Result<i32> {
        let v = self.se()?;
        if v < min || v > max {
            return Err(Error::Invalid(what));
        }
        Ok(v)
    }

    /// Reads byte_alignment(): a one bit, then zeros up to the byte boundary.
    /// Returns the byte position that follows.
    pub fn byte_alignment(&mut self) -> Result<usize> {
        if !self.flag()? {
            return Err(Error::Invalid("slice header alignment"));
        }
        Ok(self.pos.div_ceil(8))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_golomb() {
        // 1 | 010 | 011 | 00100 | 00101
        let data = [0b1010_0110, 0b0100_0010, 0b1000_0000];
        let mut r = BitReader::new(&data);
        assert_eq!((r.ue(), r.ue(), r.ue(), r.ue(), r.ue()), (Ok(0), Ok(1), Ok(2), Ok(3), Ok(4)));
        let mut r = BitReader::new(&data);
        assert_eq!((r.se(), r.se(), r.se(), r.se(), r.se()), (Ok(0), Ok(1), Ok(-1), Ok(2), Ok(-2)));
        assert_eq!(BitReader::new(&[0; 2]).ue(), Err(Error::Truncated));
        assert!(BitReader::new(&[0; 8]).ue().is_err());
    }

    #[test]
    fn emulation_prevention() {
        assert_eq!(unescape(&[0, 0, 3, 1, 0, 0, 3, 0, 0, 3]), [0, 0, 1, 0, 0, 0, 0]);
        assert_eq!(unescape(&[0, 3, 0, 0, 0, 3]), [0, 3, 0, 0, 0]);
    }

    #[test]
    fn annex_b() {
        let data = [0, 0, 0, 1, 7, 8, 0, 0, 1, 9, 0, 0, 0, 1];
        assert_eq!(split_annex_b(&data), [&[7u8, 8][..], &[9]]);
    }
}
