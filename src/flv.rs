//! Flash video files (FLV), with H.265 as in the enhanced RTMP specification
//! or with the older codec number 12.

use crate::annexb;
use crate::container::{Config, Packet, Track};
use crate::error::{Error, Result};
use crate::source::Source;
use std::io::{Read, Seek};

const VIDEO: u8 = 9;
const TAG_HEADER: u64 = 11;

pub(crate) struct Flv {
    first: u64,
    /// Time in the file that counts as zero, in milliseconds.
    origin: i64,
    /// Time in milliseconds and position of the key frames. Built when it is
    /// needed.
    keys: Option<Vec<(i64, u64)>>,
}

/// A tag without its contents.
struct Tag {
    /// Whether it holds video that is not encrypted.
    video: bool,
    size: u64,
    /// In milliseconds.
    time: i64,
}

/// Contents of a video tag.
#[derive(Debug, PartialEq)]
enum Video<'a> {
    Config(&'a [u8]),
    Picture {
        key: bool,
        /// Milliseconds from decoding to showing the picture.
        delay: i32,
        data: &'a [u8],
    },
    /// End of the stream, metadata and such.
    Other,
    OtherCodec,
}

impl<'a> Video<'a> {
    fn parse(data: &'a [u8]) -> Option<Video<'a>> {
        let (&first, mut rest) = data.split_first()?;
        let mut kind = first & 15;
        if first & 0x80 == 0 {
            if kind != 12 {
                return Some(Video::OtherCodec);
            }
            (kind, rest) = rest.split_first().map(|(&kind, rest)| (kind, rest))?;
            if kind != 1 {
                // The delay is there but has no meaning.
                rest = rest.get(3..)?;
            }
        } else {
            // Additions that do not matter here (ModEx).
            while kind == 7 {
                let mut size = *rest.first()? as usize + 1;
                rest = &rest[1..];
                if size == 256 {
                    size = u16::from_be_bytes([*rest.first()?, *rest.get(1)?]) as usize + 1;
                    rest = &rest[2..];
                }
                kind = rest.get(size)? & 15;
                rest = &rest[size + 1..];
            }
            // A command, or several tracks.
            if first >> 4 & 7 == 5 || kind == 6 {
                return Some(Video::Other);
            }
            let (codec, more) = (rest.get(..4)?, &rest[4..]);
            if codec != b"hvc1" {
                return Some(Video::OtherCodec);
            }
            rest = more;
        }
        let mut delay = 0;
        match kind {
            0 => return Some(Video::Config(rest)),
            1 => {
                let value = rest.get(..3)?;
                // Sign extension from 24 bits.
                delay = i32::from_be_bytes([value[0], value[1], value[2], 0]) >> 8;
                rest = &rest[3..];
            }
            3 if first & 0x80 != 0 => {}
            _ => return Some(Video::Other),
        }
        Some(Video::Picture { key: first >> 4 & 7 == 1, delay, data: rest })
    }
}

/// Whether the first bytes of a file look like this format.
pub(crate) fn detect(start: &[u8; 12]) -> bool {
    start.starts_with(b"FLV\x01")
}

/// Reads the header of a tag. `None` at the end.
fn next_tag<R: Read + Seek>(src: &mut Source<R>) -> Result<Option<Tag>> {
    if src.left() < TAG_HEADER {
        src.seek(src.len())?;
        return Ok(None);
    }
    let tag: [u8; TAG_HEADER as usize] = src.array()?;
    let size = u32::from_be_bytes([0, tag[1], tag[2], tag[3]]) as u64;
    let time = i32::from_be_bytes([tag[7], tag[4], tag[5], tag[6]]) as i64;
    Ok(Some(Tag { video: tag[0] & 0x3f == VIDEO, size, time }))
}

/// Goes behind a tag and the 4 bytes with its size that follow.
fn skip<R: Read + Seek>(src: &mut Source<R>, start: u64, tag: &Tag) -> Result<()> {
    src.seek(start + TAG_HEADER + tag.size + 4)
}

pub(crate) fn open<R: Read + Seek>(src: &mut Source<R>) -> Result<(Flv, Track)> {
    src.seek(5)?;
    let header = u32::from_be_bytes(src.array()?);
    src.seek(header as u64 + 4)?;
    loop {
        let start = src.pos();
        let Some(tag) = next_tag(src)? else { break };
        if tag.video {
            let data = src.bytes(tag.size)?;
            match Video::parse(&data) {
                Some(Video::Config(data)) => {
                    let config = Config::parse(data)?;
                    let sets = config.parameter_sets.iter().map(|set| &set[..]);
                    let size = annexb::describe(sets).map_or((0, 0), |t| (t.width, t.height));
                    skip(src, start, &tag)?;
                    let first = src.pos();
                    let (decoded, origin) = first_time(src)?.unwrap_or((0, 0));
                    let mut track = Track::new(config, size.0, size.1);
                    track.duration = duration(src, first, decoded)?;
                    track.origin = origin * 1_000_000;
                    src.seek(first)?;
                    return Ok((Flv { first, origin, keys: None }, track));
                }
                Some(Video::OtherCodec) => break,
                _ => {}
            }
        }
        skip(src, start, &tag)?;
    }
    Err(Error::Unsupported("file without H.265 video"))
}

/// When the next picture is decoded and when it is shown.
fn first_time<R: Read + Seek>(src: &mut Source<R>) -> Result<Option<(i64, i64)>> {
    loop {
        let start = src.pos();
        let Some(tag) = next_tag(src)? else { return Ok(None) };
        if tag.video {
            let data = src.bytes(tag.size.min(64).min(src.left()))?;
            if let Some(Video::Picture { delay, .. }) = Video::parse(&data) {
                return Ok(Some((tag.time, tag.time + delay as i64)));
            }
        }
        skip(src, start, &tag)?;
    }
}

/// Length of the video, from the last pictures, which are found backwards.
fn duration<R: Read + Seek>(src: &mut Source<R>, first: u64, start: i64) -> Result<Option<i64>> {
    let mut end = src.len();
    let mut last = None;
    // Other tags are few and small.
    for _ in 0..1000 {
        if end < first + 4 + TAG_HEADER {
            break;
        }
        src.seek(end - 4)?;
        let size = u32::from_be_bytes(src.array()?) as u64;
        let Some(at) = (end - 4).checked_sub(size).filter(|&at| at >= first) else { break };
        src.seek(at)?;
        let Some(tag) = next_tag(src)?.filter(|tag| tag.size + TAG_HEADER == size) else { break };
        if tag.video && tag.size > 5 {
            match last {
                None => last = Some(tag.time),
                // The last picture is shown for as long as the one before.
                Some(last) => return Ok(Some((2 * last - tag.time - start) * 1_000_000)),
            }
        }
        end = at;
    }
    Ok(None)
}

impl Flv {
    pub fn next_packet<R: Read + Seek>(&mut self, src: &mut Source<R>) -> Result<Option<Packet>> {
        // Parameter sets that have changed, for the picture after them.
        let mut sets = Vec::new();
        loop {
            let start = src.pos();
            let Some(tag) = next_tag(src)? else { return Ok(None) };
            if !tag.video {
                skip(src, start, &tag)?;
                continue;
            }
            let data = src.bytes(tag.size.min(src.left()))?;
            skip(src, start, &tag)?;
            match Video::parse(&data) {
                Some(Video::Config(data)) => {
                    if let Ok(config) = Config::parse(data) {
                        sets = config.packed_sets();
                    }
                }
                Some(Video::Picture { key, delay, data }) => {
                    let time = (tag.time + delay as i64 - self.origin) * 1_000_000;
                    sets.extend(data);
                    return Ok(Some(Packet::new(sets, time, key)));
                }
                _ => {}
            }
        }
    }

    /// Goes to the last key frame at or before `time`, or else the first one.
    pub fn seek<R: Read + Seek>(&mut self, src: &mut Source<R>, time: i64) -> Result<()> {
        if self.keys.is_none() {
            self.keys = Some(self.find_keys(src)?);
        }
        let keys = self.keys.as_deref().unwrap_or_default();
        let count = keys.partition_point(|key| key.0 * 1_000_000 <= time);
        let key = count.checked_sub(1).map(|last| keys[last]);
        src.seek(key.map_or(self.first, |key| key.1))
    }

    fn find_keys<R: Read + Seek>(&self, src: &mut Source<R>) -> Result<Vec<(i64, u64)>> {
        let mut keys = Vec::new();
        src.seek(self.first)?;
        loop {
            let start = src.pos();
            let Some(tag) = next_tag(src)? else { break };
            if tag.video {
                let data = src.bytes(tag.size.min(64).min(src.left()))?;
                if let Some(Video::Picture { key: true, delay, .. }) = Video::parse(&data) {
                    keys.push((tag.time + delay as i64 - self.origin, start));
                }
            }
            skip(src, start, &tag)?;
        }
        keys.sort_unstable();
        Ok(keys)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_tags() {
        let picture = |key, delay| Some(Video::Picture { key, delay, data: &[7] });
        assert_eq!(Video::parse(&[0x1c, 1, 0, 0, 40, 7]), picture(true, 40));
        assert_eq!(Video::parse(&[0x2c, 1, 0xff, 0xff, 0xff, 7]), picture(false, -1));
        assert_eq!(Video::parse(&[0x1c, 0, 0, 0, 0, 7]), Some(Video::Config(&[7])));
        assert_eq!(Video::parse(b"\x90hvc1\x07"), Some(Video::Config(&[7])));
        assert_eq!(Video::parse(b"\x91hvc1\0\0\x28\x07"), picture(true, 40));
        assert_eq!(Video::parse(b"\xa3hvc1\x07"), picture(false, 0));
        // One addition of 3 bytes.
        assert_eq!(Video::parse(b"\xa7\x02abc\x03hvc1\x07"), picture(false, 0));
        assert_eq!(Video::parse(b"\x94hvc1\x07"), Some(Video::Other));
        assert_eq!(Video::parse(b"\x90avc1\x07"), Some(Video::OtherCodec));
        assert_eq!(Video::parse(&[0x17, 1, 0, 0, 40, 7]), Some(Video::OtherCodec));
        assert_eq!(Video::parse(b"\xa1hvc1"), None);
    }
}
