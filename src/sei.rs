//! Supplemental enhancement information that comes before a picture
//! (H.265 annex D).

use crate::bits::BitReader;
use crate::error::Result;
use crate::layers::LayerInfo;
use crate::params::Vui;
use crate::{AlphaInfo, ContentLight, Eye, Hdr, LayerKind, MasteringDisplay, Scan};
use std::collections::BTreeMap;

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

/// What SEI messages say about the layers of a stream.
#[derive(Default)]
pub(crate) struct LayerMessages {
    /// ViewId for the left and the right eye.
    eyes: Option<(u32, u32)>,
    alpha: BTreeMap<u8, AlphaInfo>,
}

impl LayerMessages {
    /// Adds the messages of an SEI NAL unit that belongs to a layer. Damaged
    /// ones are ignored.
    pub fn update(&mut self, data: &[u8], layer: u8) {
        for (kind, message) in messages(data) {
            let r = &mut BitReader::new(message);
            if kind == 176 {
                if let Ok(eyes) = parse_eyes(r) {
                    self.eyes = Some(eyes);
                }
            } else if kind == 165 {
                match parse_alpha(r) {
                    Ok(Some(info)) => _ = self.alpha.insert(layer, info),
                    _ => _ = self.alpha.remove(&layer),
                }
            }
        }
    }

    /// x265 sends the message with the base layer.
    fn alpha_info(&self, layer: u8) -> Option<AlphaInfo> {
        self.alpha.get(&layer).or(self.alpha.get(&0)).copied()
    }

    pub fn eye(&self, view: u32) -> Option<Eye> {
        let (left, right) = self.eyes?;
        match view {
            _ if left == right => None,
            _ if view == left => Some(Eye::Left),
            _ if view == right => Some(Eye::Right),
            _ => None,
        }
    }

    pub fn kind(&self, layer: &LayerInfo, bit_depth: u32) -> LayerKind {
        match layer.auxiliary {
            0 if layer.depth => LayerKind::Depth,
            0 if layer.dependency == 0 && layer.view_order != 0 => LayerKind::View,
            0 => LayerKind::Enhancement,
            1 => LayerKind::Alpha(self.alpha_info(layer.id).unwrap_or(AlphaInfo {
                premultiplied: None,
                transparent: 0,
                opaque: (1 << bit_depth) - 1,
            })),
            2 => LayerKind::Depth,
            _ => LayerKind::Other,
        }
    }
}

/// Start of three_dimensional_reference_displays_info() (G.14.2.3).
fn parse_eyes(r: &mut BitReader) -> Result<(u32, u32)> {
    r.ue()?;
    if r.flag()? {
        r.ue()?;
    }
    r.ue()?;
    Ok((r.ue()?, r.ue()?))
}

/// alpha_channel_info() (F.14.2.8). `None` ends the effect of an earlier one.
fn parse_alpha(r: &mut BitReader) -> Result<Option<AlphaInfo>> {
    if r.flag()? {
        return Ok(None);
    }
    let premultiplied = match r.bits(3)? {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    };
    let bits = r.bits(3)? + 9;
    let (transparent, opaque) = (r.bits(bits)?, r.bits(bits)?);
    // The message can ask to add one to the samples above the lower value, so
    // that they reach a power of two.
    let step = r.flag()? as u32;
    let sample = |value: u32, other: u32| if value > other { value - step } else { value };
    Ok(Some(AlphaInfo {
        premultiplied,
        transparent: sample(transparent, opaque),
        opaque: sample(opaque, transparent),
    }))
}
