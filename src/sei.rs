//! Supplemental enhancement information that comes before a picture
//! (H.265 annex D).

use crate::bits::BitReader;
use crate::error::Result;
use crate::params::Vui;
use crate::{ContentLight, Hdr, MasteringDisplay, Scan};

/// The messages in the unescaped payload of an SEI NAL unit: kind and contents.
fn messages(data: &[u8]) -> impl Iterator<Item = (usize, &[u8])> {
    let mut rest = data;
    std::iter::from_fn(move || {
        // They follow each other up to the trailing bits, which take a byte.
        if rest.len() <= 1 {
            return None;
        }
        let mut number = || {
            let extra = rest.iter().take_while(|&&byte| byte == 255).count();
            let last = *rest.get(extra)?;
            rest = &rest[extra + 1..];
            Some(255 * extra + last as usize)
        };
        let (kind, size) = (number()?, number()?);
        let (message, others) = rest.split_at(size.min(rest.len()));
        rest = others;
        Some((kind, message))
    })
}

/// Finds a message and returns a reader at its start.
pub(crate) fn find(data: &[u8], wanted: usize) -> Option<BitReader<'_>> {
    messages(data).find(|(kind, _)| *kind == wanted).map(|(_, message)| BitReader::new(message))
}

/// recovery_point(): POC distance to the first picture that is right.
pub(crate) fn recovery_point(data: &[u8]) -> Result<Option<i32>> {
    let Some(mut r) = find(data, 6) else { return Ok(None) };
    r.se_range(-32768, 32767, "recovery point").map(Some)
}

/// Adds the HDR metadata of an SEI NAL unit to `hdr`.
pub(crate) fn update_hdr(data: &[u8], hdr: &mut Hdr) -> Result<()> {
    if let Some(mut r) = find(data, 137) {
        let mut number = || r.bits(16).map(|v| v as u16);
        let mut point = || Ok((number()?, number()?));
        let [green, blue, red, white_point] = [point()?, point()?, point()?, point()?];
        hdr.mastering_display = Some(MasteringDisplay {
            primaries: [red, green, blue],
            white_point,
            max_luminance: r.bits(32)?,
            min_luminance: r.bits(32)?,
        });
    }
    if let Some(mut r) = find(data, 144) {
        let (max_content, max_average) = (r.bits(16)? as u16, r.bits(16)? as u16);
        hdr.content_light = Some(ContentLight { max_content, max_average });
    }
    if let Some(mut r) = find(data, 147) {
        hdr.preferred_transfer = Some(r.bits(8)? as u8);
    }
    Ok(())
}

/// Replaces what `new` has values for.
pub(crate) fn merge_hdr(hdr: &mut Hdr, new: Hdr) {
    hdr.mastering_display = new.mastering_display.or(hdr.mastering_display);
    hdr.content_light = new.content_light.or(hdr.content_light);
    hdr.preferred_transfer = new.preferred_transfer.or(hdr.preferred_transfer);
}

/// What SEI messages say about a single picture.
#[derive(Clone, Default)]
pub(crate) struct PictureInfo {
    /// First byte of pic_timing(). Its meaning depends on the SPS.
    timing: Option<u8>,
    pub captions: Vec<u8>,
    pub hdr10_plus: Option<Vec<u8>>,
}

impl PictureInfo {
    /// Adds the messages of an SEI NAL unit.
    pub fn update(&mut self, data: &[u8]) {
        for (kind, message) in messages(data) {
            match (kind, message) {
                (1, [first, ..]) => self.timing = Some(*first),
                // User data registered by ITU-T T.35: country, provider and
                // what the provider has defined. This is ATSC A/53.
                (4, [0xb5, 0, 0x31, b'G', b'A', b'9', b'4', 3, flags, _, triples @ ..])
                    if flags & 0x40 != 0 =>
                {
                    let size = 3 * (flags & 31) as usize;
                    self.captions.extend(&triples[..size.min(triples.len() / 3 * 3)]);
                }
                // SMPTE ST 2094-40
                (4, [0xb5, 0, 0x3c, 0, 1, 4, ..]) => self.hdr10_plus = Some(message.to_vec()),
                _ => {}
            }
        }
    }

    /// Interprets pic_struct and source_scan_type (D.3.3).
    pub fn scan(&self, vui: &Vui) -> Scan {
        let timing = self.timing.filter(|_| vui.field_info);
        let Some(timing) = timing else {
            return if vui.fields { Scan::Field } else { Scan::Frame };
        };
        let progressive = timing >> 2 & 3 == 1;
        match (timing >> 4, vui.fields) {
            (1 | 9 | 11, true) => Scan::TopField,
            (2 | 10 | 12, true) => Scan::BottomField,
            (_, true) => Scan::Field,
            (3 | 5, false) if !progressive => Scan::TopFieldFirst,
            (4 | 6, false) if !progressive => Scan::BottomFieldFirst,
            _ => Scan::Frame,
        }
    }
}
