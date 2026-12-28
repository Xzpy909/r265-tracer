//! Matroska and WebM files (RFC 9559).

use crate::container::{pixel_aspect, Config, DolbyVision, Packet, Track};
use crate::error::{Error, Result};
use crate::inflate::inflate;
use crate::source::Source;
use std::collections::VecDeque;
use std::io::{Read, Seek};

const EBML: u32 = 0x1a45_dfa3;
const SEGMENT: u32 = 0x1853_8067;
const SEEK_HEAD: u32 = 0x114d_9b74;
const INFO: u32 = 0x1549_a966;
const TRACKS: u32 = 0x1654_ae6b;
const CUES: u32 = 0x1c53_bb6b;
const CLUSTER: u32 = 0x1f43_b675;
const TIMESTAMP: u32 = 0xe7;
const SIMPLE_BLOCK: u32 = 0xa3;
const BLOCK_GROUP: u32 = 0xa0;
const BLOCK: u32 = 0xa1;
const REFERENCE_BLOCK: u32 = 0xfb;

/// Largest index or header element that is read into memory.
const MAX_ELEMENT: u64 = 1 << 28;

/// Largest coded picture.
const MAX_PICTURE: usize = 1 << 26;

/// How packets are compressed.
#[derive(Debug, PartialEq)]
enum Coding {
    /// These bytes have been removed from the start of each one.
    Prefix(Vec<u8>),
    Zlib,
}

impl Coding {
    fn undo(&self, data: &[u8]) -> Result<Vec<u8>> {
        match self {
            Coding::Prefix(prefix) => Ok([prefix, data].concat()),
            Coding::Zlib => inflate(data, MAX_PICTURE),
        }
    }
}

pub(crate) struct Mkv {
    track: u64,
    /// Nanoseconds per tick (TimestampScale).
    scale: i64,
    coding: Coding,
    /// Nanoseconds from one picture to the next in a block with several.
    step: i64,
    /// Pictures from a block with several that have not been handed out.
    laced: VecDeque<Packet>,
    first_cluster: u64,
    /// Time in nanoseconds of key frames and position of their clusters, in
    /// increasing order. Built when it is needed if the file has none.
    keys: Option<Vec<(i64, u64)>>,
    /// Timestamp and position of the current cluster.
    cluster: (i64, u64),
}

/// Reads the id and the size of an element. The size is `None` if unknown.
fn element_header<R: Read + Seek>(src: &mut Source<R>) -> Result<(u32, Option<u64>)> {
    let [first] = src.array()?;
    let extra = first.leading_zeros();
    if extra > 3 {
        return Err(Error::Invalid("Matroska element"));
    }
    let mut id = first as u32;
    for _ in 0..extra {
        let [byte] = src.array()?;
        id = id << 8 | byte as u32;
    }
    let [first] = src.array()?;
    let extra = first.leading_zeros();
    if extra > 7 {
        return Err(Error::Invalid("Matroska element"));
    }
    let mut size = first as u64 & (0x7f >> extra);
    for _ in 0..extra {
        let [byte] = src.array()?;
        size = size << 8 | byte as u64;
    }
    let unknown = (1 << (7 * (extra + 1))) - 1;
    Ok((id, Some(size).filter(|&s| s != unknown)))
}

/// Reads a number with variable length at the start of `data`, without its
/// length marker.
fn variable_number(data: &mut &[u8]) -> Result<u64> {
    let first = *data.first().ok_or(Error::Truncated)?;
    let extra = first.leading_zeros() as usize;
    if extra > 7 {
        return Err(Error::Invalid("Matroska number"));
    }
    let bytes = data.get(1..=extra).ok_or(Error::Truncated)?;
    let value = bytes.iter().fold(first as u64 & (0x7f >> extra), |v, &b| v << 8 | b as u64);
    *data = &data[1 + extra..];
    Ok(value)
}

/// The elements inside another one, up to the first that is damaged.
fn elements(data: &[u8]) -> impl Iterator<Item = (u32, &[u8])> {
    let mut rest = data;
    std::iter::from_fn(move || {
        let extra = rest.first()?.leading_zeros() as usize;
        let id = rest.get(..=extra).filter(|_| extra <= 3)?;
        let id = id.iter().fold(0, |v, &b| v << 8 | b as u32);
        rest = &rest[1 + extra..];
        let size = usize::try_from(variable_number(&mut rest).ok()?).ok()?;
        let body = rest.get(..size)?;
        rest = &rest[size..];
        Some((id, body))
    })
}

fn uint(data: &[u8]) -> u64 {
    data.iter().fold(0, |v, &b| v << 8 | b as u64)
}

fn float(data: &[u8]) -> Option<f64> {
    match data.len() {
        4 => Some(f32::from_be_bytes(data.try_into().ok()?) as f64),
        8 => Some(f64::from_be_bytes(data.try_into().ok()?)),
        _ => None,
    }
}

/// Whether the first bytes of a file look like this format.
pub(crate) fn detect(start: &[u8; 12]) -> bool {
    start[..4] == EBML.to_be_bytes()
}

pub(crate) fn open<R: Read + Seek>(src: &mut Source<R>) -> Result<(Mkv, Track)> {
    let (_, size) = element_header(src)?;
    src.seek(src.pos().saturating_add(size.ok_or(Error::Invalid("Matroska header"))?))?;
    let (id, _) = element_header(src)?;
    if id != SEGMENT {
        return Err(Error::Invalid("Matroska segment"));
    }
    let segment = src.pos();

    // Everything up to the first cluster, then what is said to be elsewhere.
    let mut found: [(u32, Option<Vec<u8>>); 3] = [(INFO, None), (TRACKS, None), (CUES, None)];
    let mut elsewhere = Vec::new();
    let mut first_cluster = src.len();
    while src.left() > 0 {
        let start = src.pos();
        let Ok((id, size)) = element_header(src) else { break };
        if id == CLUSTER {
            first_cluster = start;
            break;
        }
        let Some(size) = size.filter(|&s| s <= src.left()) else { break };
        let end = src.pos() + size;
        if id == SEEK_HEAD && size <= MAX_ELEMENT {
            elsewhere.extend(seek_head(&src.bytes(size)?));
        } else if let Some((_, slot)) = found.iter_mut().find(|(wanted, _)| *wanted == id) {
            if size <= MAX_ELEMENT {
                *slot = Some(src.bytes(size)?);
            }
        }
        src.seek(end)?;
    }
    for (wanted, slot) in &mut found {
        let Some((_, pos)) = elsewhere.iter().find(|(id, _)| slot.is_none() && id == wanted) else {
            continue;
        };
        src.seek(segment.saturating_add(*pos))?;
        if let Ok((id, Some(size))) = element_header(src) {
            if id == *wanted && size <= MAX_ELEMENT {
                *slot = src.bytes(size).ok();
            }
        }
    }
    let [(_, info), (_, tracks), (_, cues)] = found;

    let mut scale = 1_000_000;
    let mut duration = None;
    for (id, body) in elements(info.as_deref().unwrap_or_default()) {
        match id {
            0x2a_d7b1 => scale = i64::try_from(uint(body)).unwrap_or(0).clamp(1, 1_000_000_000),
            0x4489 => duration = float(body).filter(|d| *d > 0.0),
            _ => {}
        }
    }
    let tracks = tracks.ok_or(Error::Invalid("Matroska file without tracks"))?;
    let VideoTrack { number, coding, step, mut track } = video_track(&tracks)?;
    // Ticks are integers in blocks but not here. The cast saturates.
    track.duration = duration.map(|d| (d * scale as f64) as i64);

    let mut keys: Vec<(i64, u64)> = elements(cues.as_deref().unwrap_or_default())
        .filter_map(|(_, point)| cue_point(point, number))
        .map(|(time, pos)| (time.saturating_mul(scale), segment.saturating_add(pos)))
        .collect();
    keys.sort_unstable();
    src.seek(first_cluster)?;
    let mkv = Mkv {
        track: number,
        scale,
        coding,
        step,
        laced: VecDeque::new(),
        first_cluster,
        keys: Some(keys).filter(|k| !k.is_empty()),
        cluster: (0, first_cluster),
    };
    Ok((mkv, track))
}

/// Ids and positions of other elements in the segment.
fn seek_head(data: &[u8]) -> Vec<(u32, u64)> {
    let entry = |(_, entry)| {
        let mut target = (0, 0);
        for (id, body) in elements(entry) {
            match id {
                0x53ab => target.0 = uint(body) as u32,
                0x53ac => target.1 = uint(body),
                _ => {}
            }
        }
        target
    };
    elements(data).map(entry).collect()
}

/// Time in ticks and cluster position of an entry for the track.
fn cue_point(data: &[u8], track: u64) -> Option<(i64, u64)> {
    let mut time = None;
    let mut position = None;
    for (id, body) in elements(data) {
        match id {
            0xb3 => time = i64::try_from(uint(body)).ok(),
            0xb7 => {
                let find = |wanted| elements(body).find(|(id, _)| *id == wanted).map(|e| uint(e.1));
                if find(0xf7) == Some(track) {
                    position = find(0xf1);
                }
            }
            _ => {}
        }
    }
    Some((time?, position?))
}

struct VideoTrack {
    number: u64,
    coding: Coding,
    /// Nanoseconds per picture, or 0 if unknown.
    step: i64,
    track: Track,
}

/// Finds the H.265 track.
fn video_track(tracks: &[u8]) -> Result<VideoTrack> {
    let mut problem = Error::Unsupported("file without H.265 video");
    let mut best = None;
    for (id, entry) in elements(tracks) {
        if id != 0xae {
            continue;
        }
        let find = |wanted| elements(entry).find(|(id, _)| *id == wanted).map(|e| e.1);
        if find(0x86) != Some(b"V_MPEGH/ISO/HEVC") {
            continue;
        }
        let track = || -> Result<_> {
            let number = find(0xd7).map(uint).ok_or(Error::Invalid("Matroska track"))?;
            let config = find(0x63a2).ok_or(Error::Invalid("Matroska track"))?;
            let (coding, all) = content_encodings(find(0x6d80).unwrap_or_default())?;
            let config = if all { coding.undo(config)? } else { config.to_vec() };
            let step = find(0x23_e383).map_or(0, |v| i64::try_from(uint(v)).unwrap_or(0));
            let video = find(0xe0).unwrap_or_default();
            let size = |wanted| {
                elements(video).find(|(id, _)| *id == wanted).map_or(0, |e| uint(e.1) as u32)
            };
            let projection = elements(video).find(|(id, _)| *id == 0x7670).map_or(&[][..], |e| e.1);
            let (rotation, mirrored) = orientation(projection);
            let track = Track {
                config: Config::parse(&config)?,
                width: size(0xb0),
                height: size(0xba),
                rotation,
                mirrored,
                pixel_aspect: display_aspect(video),
                dolby_vision: dolby_vision(entry),
                duration: None,
                edit: None,
                origin: 0,
            };
            Ok(VideoTrack { number, coding, step, track })
        };
        match track() {
            Ok(track) => {
                // FlagDefault is set unless the file says otherwise.
                if find(0x88).map_or(true, |v| uint(v) != 0) {
                    return Ok(track);
                }
                best.get_or_insert(track);
            }
            Err(error) => problem = error,
        }
    }
    best.ok_or(problem)
}

/// Rotation and whether the picture is mirrored, from the Projection element.
fn orientation(projection: &[u8]) -> (u16, bool) {
    let degrees = |wanted| {
        let value = elements(projection).find(|(id, _)| *id == wanted).and_then(|e| float(e.1));
        // Multiples of 90 degrees, counterclockwise. The cast saturates.
        (value.unwrap_or(0.0) / 90.0).round() as i32
    };
    let (yaw, pitch, roll) = (degrees(0x7673), degrees(0x7674), degrees(0x7675));
    if pitch != 0 || yaw % 2 != 0 {
        // This is about where to look in a spherical video.
        return (0, false);
    }
    ((-(roll % 4)).rem_euclid(4) as u16 * 90, yaw % 4 != 0)
}

/// Shape of the pixels, from the size of the picture and that on the screen.
fn display_aspect(video: &[u8]) -> Option<(u32, u32)> {
    let find = |wanted| elements(video).find(|(id, _)| *id == wanted).map(|e| uint(e.1));
    // DisplayUnit 4 means that the display size is unknown.
    if find(0x54b2) == Some(4) {
        return None;
    }
    let cropped = |size, one, other| {
        let hidden = find(one).unwrap_or(0).checked_add(find(other).unwrap_or(0))?;
        find(size)?.checked_sub(hidden)
    };
    let width = cropped(0xb0, 0x54cc, 0x54dd)?;
    let height = cropped(0xba, 0x54bb, 0x54aa)?;
    pixel_aspect(find(0x54b0)?.checked_mul(height)?, find(0x54ba)?.checked_mul(width)?)
}

/// Looks for a Dolby Vision configuration among the BlockAdditionMappings.
fn dolby_vision(entry: &[u8]) -> Option<DolbyVision> {
    let mut mappings = elements(entry).filter(|(id, _)| *id == 0x41e4);
    mappings.find_map(|(_, mapping)| {
        let find = |wanted| elements(mapping).find(|(id, _)| *id == wanted).map(|e| e.1);
        let kind = u32::try_from(uint(find(0x41e7)?)).ok()?.to_be_bytes();
        let known = [b"dvcC", b"dvvC", b"dvwC"].contains(&&kind);
        DolbyVision::parse(find(0x41ed).filter(|_| known)?)
    })
}

/// Reads ContentEncodings. Also returns whether the compression applies to the
/// decoder configuration as well.
fn content_encodings(data: &[u8]) -> Result<(Coding, bool)> {
    let mut coding = Coding::Prefix(Vec::new());
    let mut scope = 1;
    for (count, (_, encoding)) in elements(data).enumerate() {
        if count > 0 {
            return Err(Error::Unsupported("Matroska track compressed twice"));
        }
        for (id, body) in elements(encoding) {
            match id {
                0x5034 => {
                    let find = |wanted| elements(body).find(|(id, _)| *id == wanted).map(|e| e.1);
                    coding = match find(0x4254).map_or(0, uint) {
                        0 => Coding::Zlib,
                        3 => Coding::Prefix(find(0x4255).unwrap_or_default().to_vec()),
                        _ => return Err(Error::Unsupported("compressed Matroska track")),
                    };
                }
                0x5032 => scope = uint(body),
                0x5035 => return Err(Error::Unsupported("encrypted video")),
                _ => {}
            }
        }
    }
    Ok((coding, scope & 2 != 0))
}

/// Splits the data of a block with several pictures (lacing).
fn split_lace(kind: u8, mut data: &[u8]) -> Result<Vec<&[u8]>> {
    let (&count, rest) = data.split_first().ok_or(Error::Truncated)?;
    data = rest;
    let count = count as usize + 1;
    // Sizes of all but the last one.
    let mut sizes = Vec::with_capacity(count);
    match kind {
        1 => {
            for _ in 1..count {
                let mut size = 0;
                loop {
                    let (&byte, rest) = data.split_first().ok_or(Error::Truncated)?;
                    data = rest;
                    size += byte as usize;
                    if byte != 255 {
                        break;
                    }
                }
                sizes.push(size);
            }
        }
        2 => sizes.resize(count - 1, data.len() / count),
        _ => {
            for _ in 1..count {
                let before = data.len();
                let mut size = variable_number(&mut data)? as i64;
                if let Some(&last) = sizes.last() {
                    // The difference to the size before, around the middle.
                    let bits = 7 * (before - data.len()) as u32 - 1;
                    size = last as i64 + size - ((1 << bits) - 1);
                }
                sizes.push(usize::try_from(size).map_err(|_| Error::Invalid("Matroska lace"))?);
            }
        }
    }
    let mut out = Vec::with_capacity(count);
    for size in sizes {
        let picture = data.get(..size).ok_or(Error::Truncated)?;
        data = &data[size..];
        out.push(picture);
    }
    out.push(data);
    Ok(out)
}

/// A block of the track without its data.
struct BlockHeader {
    /// Time relative to the cluster, in ticks.
    time: i16,
    key: bool,
    /// Kind of lacing, or 0 for a single picture.
    lacing: u8,
}

impl Mkv {
    /// Reads the start of a block, which `data` is moved behind. `None` if it
    /// belongs to another track.
    fn block_header(&self, data: &mut &[u8]) -> Result<Option<BlockHeader>> {
        if variable_number(data)? != self.track {
            return Ok(None);
        }
        let [a, b, flags, rest @ ..] = *data else { return Err(Error::Truncated) };
        *data = rest;
        Ok(Some(BlockHeader {
            time: i16::from_be_bytes([*a, *b]),
            key: flags & 0x80 != 0,
            lacing: flags >> 1 & 3,
        }))
    }

    fn time(&self, header: &BlockHeader) -> i64 {
        self.cluster.0.saturating_add(header.time as i64).saturating_mul(self.scale)
    }

    fn packet(&mut self, mut data: &[u8], group_key: Option<bool>) -> Result<Option<Packet>> {
        let Some(header) = self.block_header(&mut data)? else { return Ok(None) };
        let (time, key) = (self.time(&header), group_key.unwrap_or(header.key));
        if header.lacing == 0 {
            return Ok(Some(Packet::new(self.coding.undo(data)?, time, key)));
        }
        for (n, data) in split_lace(header.lacing, data)?.into_iter().enumerate() {
            let time = time.saturating_add(self.step.saturating_mul(n as i64));
            self.laced.push_back(Packet::new(self.coding.undo(data)?, time, key && n == 0));
        }
        Ok(self.laced.pop_front())
    }

    pub fn next_packet<R: Read + Seek>(&mut self, src: &mut Source<R>) -> Result<Option<Packet>> {
        if let Some(packet) = self.laced.pop_front() {
            return Ok(Some(packet));
        }
        while src.left() > 0 {
            let start = src.pos();
            match self.element(src, false) {
                Ok(None) => {}
                Err(Error::Invalid(_) | Error::Truncated) => {
                    // Go on with the next cluster, if there is one.
                    src.seek(start + 1)?;
                    find_cluster(src)?;
                    let error = Error::Invalid("Matroska element");
                    return Err(if src.left() > 0 { error } else { Error::Truncated });
                }
                result => return result,
            }
        }
        Ok(None)
    }

    /// Reads one element, or enters it if it is a cluster or a segment.
    /// With `scan`, it only looks for key frames and returns them without data.
    fn element<R: Read + Seek>(
        &mut self,
        src: &mut Source<R>,
        scan: bool,
    ) -> Result<Option<Packet>> {
        let start = src.pos();
        let (id, size) = element_header(src)?;
        match id {
            SEGMENT => return Ok(None),
            CLUSTER => {
                self.cluster = (0, start);
                return Ok(None);
            }
            _ => {}
        }
        let size = size.ok_or(Error::Invalid("Matroska element"))?;
        if size > src.left() {
            return Err(Error::Truncated);
        }
        let end = src.pos() + size;
        let mut packet = None;
        match id {
            TIMESTAMP if size <= 8 => {
                self.cluster.0 = uint(&src.bytes(size)?).try_into().unwrap_or(i64::MAX);
            }
            SIMPLE_BLOCK if scan => {
                // The header takes at most 11 bytes.
                let data = src.bytes(size.min(11))?;
                if let Some(header) = self.block_header(&mut &data[..])? {
                    packet = Some(Packet::new(Vec::new(), self.time(&header), header.key));
                }
            }
            SIMPLE_BLOCK => packet = self.packet(&src.bytes(size)?, None)?,
            BLOCK_GROUP => {
                let data = src.bytes(size)?;
                let block = elements(&data).find(|(id, _)| *id == BLOCK);
                let (_, block) = block.ok_or(Error::Invalid("Matroska block"))?;
                let key = !elements(&data).any(|(id, _)| id == REFERENCE_BLOCK);
                packet = self.packet(block, Some(key))?;
            }
            _ => {}
        }
        src.seek(end)?;
        Ok(packet)
    }

    /// Goes to the cluster of the last key frame at or before `time`, or else
    /// to the first cluster. Returns when that key frame is shown.
    pub fn seek<R: Read + Seek>(&mut self, src: &mut Source<R>, time: i64) -> Result<Option<i64>> {
        self.laced.clear();
        loop {
            let from_file = self.keys.is_some();
            if !from_file {
                self.find_keys(src)?;
            }
            let keys = self.keys.as_deref().unwrap_or_default();
            let count = keys.partition_point(|key| key.0 <= time);
            let key = count.checked_sub(1).map(|last| keys[last]);
            let target = key.map_or(self.first_cluster, |key| key.1);
            src.seek(target)?;
            let valid = matches!(element_header(src), Ok((CLUSTER, _)));
            src.seek(target)?;
            if valid || !from_file {
                return Ok(key.map(|key| key.0));
            }
            // The index of the file is wrong.
            self.keys = None;
        }
    }

    fn find_keys<R: Read + Seek>(&mut self, src: &mut Source<R>) -> Result<()> {
        let mut keys = Vec::new();
        src.seek(self.first_cluster)?;
        while src.left() > 0 {
            let start = src.pos();
            match self.element(src, true) {
                Ok(Some(packet)) if packet.key => keys.push((packet.timestamp, self.cluster.1)),
                Ok(_) => {}
                Err(error @ Error::Io(_)) => return Err(error),
                Err(_) => {
                    src.seek(start + 1)?;
                    find_cluster(src)?;
                }
            }
        }
        keys.sort_unstable();
        self.keys = Some(keys);
        Ok(())
    }
}

/// Moves on to the next cluster or to the end of the file.
fn find_cluster<R: Read + Seek>(src: &mut Source<R>) -> Result<()> {
    let id = CLUSTER.to_be_bytes();
    while src.left() >= 4 {
        let start = src.pos();
        let data = src.bytes(src.left().min(1 << 16))?;
        if let Some(found) = data.windows(4).position(|w| w == id) {
            return src.seek(start + found as u64);
        }
        // The id may lie across the end of this part.
        src.seek(start + data.len() as u64 - 3)?;
    }
    src.seek(src.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn removed_prefixes_are_put_back() {
        // ContentEncoding, ContentCompression, header removal, the bytes 7 and 8.
        let strip =
            [0x62, 0x40, 0x8c, 0x50, 0x34, 0x89, 0x42, 0x54, 0x81, 3, 0x42, 0x55, 0x82, 7, 8];
        assert_eq!(content_encodings(&strip), Ok((Coding::Prefix(vec![7, 8]), false)));
        let mut other = [0x62, 0x40, 0x87, 0x50, 0x34, 0x84, 0x42, 0x54, 0x81, 0];
        assert_eq!(content_encodings(&other), Ok((Coding::Zlib, false)));
        other[9] = 2;
        assert!(matches!(content_encodings(&other), Err(Error::Unsupported(_))));
    }

    #[test]
    fn blocks_in_groups_and_out() {
        let mut mkv = Mkv {
            track: 1,
            scale: 1000,
            coding: Coding::Prefix(vec![9]),
            step: 1000,
            laced: VecDeque::new(),
            first_cluster: 0,
            keys: None,
            cluster: (100, 0),
        };
        let expected = |key| Ok(Some(Packet::new(vec![9, 5, 6], 98_000, key)));
        assert_eq!(mkv.packet(&[0x81, 0xff, 0xfe, 0x80, 5, 6], None), expected(true));
        assert_eq!(mkv.packet(&[0x81, 0xff, 0xfe, 0x80, 5, 6], Some(false)), expected(false));
        assert_eq!(mkv.packet(&[0x82, 0xff, 0xfe, 0x80, 5, 6], None), Ok(None));
        // Two pictures in one block.
        let first = Ok(Some(Packet::new(vec![9, 5], 98_000, true)));
        assert_eq!(mkv.packet(&[0x81, 0xff, 0xfe, 0x84, 1, 5, 6], None), first);
        assert_eq!(mkv.laced, [Packet::new(vec![9, 6], 99_000, false)]);
    }

    #[test]
    fn laces() {
        let expected = Ok(vec![&[1; 2][..], &[2; 1], &[3; 3]]);
        assert_eq!(split_lace(1, &[2, 2, 1, 1, 1, 2, 3, 3, 3]), expected);
        // The second size is 1 less than the first.
        assert_eq!(split_lace(3, &[2, 0x82, 0xbe, 1, 1, 2, 3, 3, 3]), expected);
        assert_eq!(split_lace(2, &[1, 5, 6]), Ok(vec![&[5][..], &[6]]));
        assert_eq!(split_lace(1, &[1, 9, 5]), Err(Error::Truncated));
    }
}
