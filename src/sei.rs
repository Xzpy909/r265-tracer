//! Supplemental enhancement information that comes before a picture
//! (H.265 annex D).

use crate::bits::BitReader;
use crate::error::Result;
use crate::{ContentLight, Hdr, MasteringDisplay};

/// Finds a message in the unescaped payload of an SEI NAL unit and returns a
/// reader at its start.
pub(crate) fn find(data: &[u8], wanted: usize) -> Result<Option<BitReader<'_>>> {
    let mut r = BitReader::new(data);
    // Messages follow each other up to the trailing bits, which take a byte.
    while r.bytes_left() > 1 {
        let mut number = || -> Result<usize> {
            let mut value = 0;
            loop {
                let byte = r.bits(8)? as usize;
                value += byte;
                if byte != 255 {
                    return Ok(value);
                }
            }
        };
        let (kind, size) = (number()?, number()?);
        if kind == wanted {
            return Ok(Some(r));
        }
        r.skip(size * 8)?;
    }
    Ok(None)
}

/// recovery_point(): POC distance to the first picture that is right.
pub(crate) fn recovery_point(data: &[u8]) -> Result<Option<i32>> {
    let Some(mut r) = find(data, 6)? else { return Ok(None) };
    r.se_range(-32768, 32767, "recovery point").map(Some)
}

/// Adds the HDR metadata of an SEI NAL unit to `hdr`.
pub(crate) fn update_hdr(data: &[u8], hdr: &mut Hdr) -> Result<()> {
    if let Some(mut r) = find(data, 137)? {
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
    if let Some(mut r) = find(data, 144)? {
        let (max_content, max_average) = (r.bits(16)? as u16, r.bits(16)? as u16);
        hdr.content_light = Some(ContentLight { max_content, max_average });
    }
    if let Some(mut r) = find(data, 147)? {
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
