//! What is needed to read H.265 from files that hold it as a byte stream with
//! start codes (Annex B) and know little about it.

use crate::bits::{split_annex_b, unescape, BitReader};
use crate::container::{Config, Track};
use crate::params::{Pps, Sps};
use std::collections::BTreeMap;

/// Puts the length in front of each NAL unit, in place of the start codes.
pub(crate) fn with_lengths(stream: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(stream.len() + 16);
    for nal in split_annex_b(stream) {
        // A packet is smaller than 4 GB.
        out.extend((nal.len() as u32).to_be_bytes());
        out.extend(nal);
    }
    out
}

/// Type of a NAL unit of the base layer.
fn base_type(nal: &[u8]) -> Option<u8> {
    let &[first, second, ..] = nal else { return None };
    (first & 1 == 0 && second >> 3 == 0).then_some(first >> 1 & 63)
}

/// Whether a NAL unit belongs to a picture where decoding can begin.
pub(crate) fn is_key(nal: &[u8]) -> bool {
    base_type(nal).is_some_and(|kind| (16..=21).contains(&kind))
}

/// Describes the video that starts with these NAL units. `None` if there is
/// no parameter set to tell its size.
pub(crate) fn describe<'a>(nals: impl Iterator<Item = &'a [u8]>) -> Option<Track> {
    let sets: Vec<_> = nals.filter(|nal| matches!(nal[0] >> 1 & 63, 32..=34)).collect();
    let mut sps = sets.iter().filter(|nal| base_type(nal) == Some(33));
    // The set may be one that the decoder does not support, which it will say.
    let (width, height) =
        sps.find_map(|nal| Some(size(&Sps::parse(&unescape(&nal[2..])).ok()?)))?;
    let config = Config::new(sets.iter().map(|nal| nal.to_vec()).collect());
    Some(Track::new(config, width, height))
}

/// Width and height without the parts that are cut off.
fn size(sps: &Sps) -> (u32, u32) {
    let [left, right, top, bottom] = sps.window;
    let (width, height) = (sps.width - left - right, sps.height - top - bottom);
    (width as u32, height as u32)
}

/// The parts of a PPS that a slice header needs up to the POC.
struct SliceStart {
    sps: u32,
    extra_bits: u32,
    output_flag: bool,
}

/// Tells the order in which pictures are shown, for files that leave it out.
#[derive(Default)]
pub(crate) struct Order {
    /// Number of bits of the POC in slice headers and reorder depth, by id.
    sps: BTreeMap<u32, (u32, usize)>,
    pps: BTreeMap<u32, SliceStart>,
    /// POC of the latest picture that others can count from.
    anchor: i32,
}

/// Place of a picture in the order.
#[derive(Clone, Copy, Default)]
pub(crate) struct Place {
    /// Whether all pictures before this one are shown before it.
    pub first: bool,
    pub poc: i32,
    /// How many pictures at most precede another one and are shown after it.
    pub depth: usize,
}

impl Order {
    /// Reads the NAL units of a picture. `None` if they do not make sense.
    pub fn place<'a>(&mut self, nals: impl Iterator<Item = &'a [u8]>) -> Option<Place> {
        for nal in nals {
            let Some(kind) = base_type(nal) else { continue };
            match kind {
                33 => {
                    if let Ok(sps) = Sps::parse(&unescape(&nal[2..])) {
                        let depth = sps.max_num_reorder as usize;
                        self.sps.insert(sps.id, (sps.poc_lsb_bits, depth));
                    }
                }
                34 => {
                    if let Ok(pps) = Pps::parse(&unescape(&nal[2..])) {
                        let start = SliceStart {
                            sps: pps.sps_id,
                            extra_bits: pps.extra_slice_header_bits,
                            output_flag: pps.output_flag_present,
                        };
                        self.pps.insert(pps.id, start);
                    }
                }
                0..=21 => return self.slice(kind, nal),
                _ => {}
            }
        }
        None
    }

    fn slice(&mut self, kind: u8, nal: &[u8]) -> Option<Place> {
        // Everything of interest is at the start.
        let data = unescape(&nal[2..nal.len().min(64)]);
        let r = &mut BitReader::new(&data);
        let first = r.flag().ok()?;
        let key = kind >= 16;
        if key {
            r.skip(1).ok()?;
        }
        let pps = self.pps.get(&r.ue().ok()?).filter(|_| first)?;
        let &(bits, depth) = self.sps.get(&pps.sps)?;
        r.skip(pps.extra_bits as usize).ok()?;
        r.ue().ok()?;
        if pps.output_flag {
            r.skip(1).ok()?;
        }
        let idr = kind == 19 || kind == 20;
        let lsb = if idr { 0 } else { r.bits(bits).ok()? as i32 };
        // 8.3.1. All pictures count from the key frame before them.
        let mut poc = lsb;
        if !key {
            let range = 1i32 << bits;
            let distance = (lsb - self.anchor).rem_euclid(range);
            let ahead = distance < range / 2;
            poc = self.anchor.wrapping_add(if ahead { distance } else { distance - range });
        }
        // Not leading pictures, nor those that no other one refers to.
        let anchor = nal[1] & 7 == 1 && !(6..=9).contains(&kind) && (kind > 14 || kind % 2 == 1);
        if anchor {
            self.anchor = poc;
        }
        Some(Place { first: key, poc, depth })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn start_codes_become_lengths() {
        let stream = [0, 0, 0, 1, 64, 1, 7, 0, 0, 1, 68, 1, 0, 0, 3];
        assert_eq!(with_lengths(&stream), [0, 0, 0, 3, 64, 1, 7, 0, 0, 0, 5, 68, 1, 0, 0, 3]);
        assert!(is_key(&[19 << 1, 1]) && !is_key(&[1 << 1, 1]));
        assert!(!is_key(&[19 << 1, 1 << 3 | 1]));
    }
}
