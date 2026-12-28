//! What the container formats have in common.

use crate::error::{Error, Result};
use crate::source::Source;
use crate::{avi, flv, mkv, mp4, ts};
use std::io::{Read, Seek};

/// Decoder configuration of a track (hvcC, ISO/IEC 14496-15).
pub(crate) struct Config {
    pub parameter_sets: Vec<Vec<u8>>,
    /// Bytes of the length in front of each NAL unit.
    pub length_size: usize,
}

impl Config {
    /// For packets from [`with_lengths`](crate::annexb::with_lengths).
    pub fn new(parameter_sets: Vec<Vec<u8>>) -> Config {
        Config { parameter_sets, length_size: 4 }
    }

    pub fn parse(data: &[u8]) -> Result<Config> {
        let [_, flags, rest @ ..] = data.get(20..).ok_or(Error::Truncated)? else {
            return Err(Error::Truncated);
        };
        let parameter_sets = Self::parse_arrays(rest)?;
        Ok(Config { parameter_sets, length_size: (flags & 3) as usize + 1 })
    }

    /// The sets in the form that packets have.
    pub fn packed_sets(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for set in &self.parameter_sets {
            // A size that does not fit leads to an error in the decoder.
            out.extend(&(set.len() as u32).to_be_bytes()[4 - self.length_size..]);
            out.extend(set);
        }
        out
    }

    /// Adds the sets for higher layers from a record of its own (lhvC).
    pub fn add_layers(&mut self, data: &[u8]) -> Result<()> {
        let arrays = data.get(5..).ok_or(Error::Truncated)?;
        self.parameter_sets.extend(Self::parse_arrays(arrays)?);
        Ok(())
    }

    fn parse_arrays(data: &[u8]) -> Result<Vec<Vec<u8>>> {
        let (arrays, mut rest) = data.split_first().ok_or(Error::Truncated)?;
        let mut take = |n: usize| -> Result<&[u8]> {
            let head = rest.get(..n).ok_or(Error::Truncated)?;
            rest = &rest[n..];
            Ok(head)
        };
        let number = |b: &[u8]| b.iter().fold(0, |v, &b| v << 8 | b as usize);
        let mut parameter_sets = Vec::new();
        for _ in 0..*arrays {
            let count = number(&take(3)?[1..]);
            for _ in 0..count {
                let size = number(take(2)?);
                parameter_sets.push(take(size)?.to_vec());
            }
        }
        Ok(parameter_sets)
    }
}

/// Kind of Dolby Vision that a file declares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct DolbyVision {
    /// Profile. 5 has colours of its own (IPTPQc2), which look wrong when they
    /// are taken for YCbCr. 7 and 8 can be shown without Dolby Vision.
    pub profile: u8,
    /// Level, which limits the size and the frame rate.
    pub level: u8,
    /// How to show the video without Dolby Vision: 1 is HDR10, 2 is SDR, 4 is
    /// HLG, 6 is HDR10 from a Blu-ray disc, and 0 means that it is impossible.
    pub compatibility: u8,
    /// Whether there is a second layer. The decoder leaves it out.
    pub enhancement_layer: bool,
}

impl DolbyVision {
    /// Reads a configuration record (dvcC, dvvC).
    pub fn parse(data: &[u8]) -> Option<DolbyVision> {
        let &[_, _, a, b, c, ..] = data else { return None };
        Some(DolbyVision {
            profile: a >> 1,
            level: (a & 1) << 5 | b >> 3,
            compatibility: c >> 4,
            enhancement_layer: b & 2 != 0,
        })
    }
}

/// Reduces the size of a pixel. `None` if it makes no sense.
pub(crate) fn pixel_aspect(width: u64, height: u64) -> Option<(u32, u32)> {
    let (mut a, mut b) = (width, height);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    let reduce = |v: u64| u32::try_from(v.checked_div(a)?).ok().filter(|&v| v != 0);
    Some((reduce(width)?, reduce(height)?))
}

/// Pictures between the parts of a video that is cut into several have times
/// before this one, as their real ones may exist twice.
pub(crate) const FIRST_SHOWN: i64 = i64::MIN / 2;

/// Part of a track that is to be shown, in nanoseconds of the presentation.
#[derive(Clone, Copy)]
pub(crate) struct Edit {
    pub start: i64,
    pub end: Option<i64>,
}

/// Properties of the video track in a file.
pub(crate) struct Track {
    pub config: Config,
    pub width: u32,
    pub height: u32,
    pub rotation: u16,
    pub mirrored: bool,
    pub pixel_aspect: Option<(u32, u32)>,
    pub dolby_vision: Option<DolbyVision>,
    pub duration: Option<i64>,
    pub edit: Option<Edit>,
    /// Time in the file that counts as zero, in nanoseconds.
    pub origin: i64,
}

impl Track {
    pub fn new(config: Config, width: u32, height: u32) -> Track {
        Track {
            config,
            width,
            height,
            rotation: 0,
            mirrored: false,
            pixel_aspect: None,
            dolby_vision: None,
            duration: None,
            edit: None,
            origin: 0,
        }
    }
}

/// One coded picture from a file.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Packet {
    /// NAL units, each one behind its length.
    data: Vec<u8>,
    length_size: usize,
    /// When to show the picture, in nanoseconds.
    pub timestamp: i64,
    /// Whether the picture is a key frame, according to the file.
    pub key: bool,
    /// Whether the packet does not follow on the previous one, as some MP4
    /// files consist of several parts of a video. Call
    /// [`Decoder::flush`](crate::Decoder::flush) before it.
    pub restart: bool,
}

impl Packet {
    pub(crate) fn new(data: Vec<u8>, timestamp: i64, key: bool) -> Packet {
        Packet { data, length_size: 4, timestamp, key, restart: false }
    }

    pub(crate) fn with_length_size(self, length_size: usize) -> Packet {
        Packet { length_size, ..self }
    }

    pub(crate) fn into_data(self) -> Vec<u8> {
        self.data
    }

    pub(crate) fn restarting(self, restart: bool) -> Packet {
        Packet { restart, ..self }
    }

    /// The NAL units, as [`Decoder::push_nal`](crate::Decoder::push_nal) takes
    /// them. If the packet is damaged, the last one may be incomplete.
    pub fn nals(&self) -> impl Iterator<Item = &[u8]> {
        let mut rest = &self.data[..];
        std::iter::from_fn(move || loop {
            let length = rest.get(..self.length_size)?;
            let length = length.iter().fold(0, |v, &b| v << 8 | b as usize);
            rest = &rest[self.length_size..];
            let nal = &rest[..length.min(rest.len())];
            rest = &rest[nal.len()..];
            if !nal.is_empty() {
                return Some(nal);
            }
        })
    }
}

enum Format {
    Avi(avi::Avi),
    Flv(flv::Flv),
    Mp4(mp4::Mp4),
    Mkv(mkv::Mkv),
    Ts(ts::Ts),
}

/// Reads the H.265 track of a file without decoding it: MP4, MOV, MKV, WebM,
/// MPEG-TS (also M2TS), AVI or FLV.
///
/// [`Video`](crate::Video) combines this with a decoder. If a file has several
/// H.265 tracks, the first one that is enabled counts.
pub struct Container<R> {
    src: Source<R>,
    format: Format,
    track: Track,
    /// Packet that has been read in advance.
    pending: Option<Packet>,
}

impl<R: Read + Seek> Container<R> {
    /// Opens a file. The format is recognized by its contents; if it is none
    /// of those above, the error is [`Error::UnknownFormat`].
    pub fn open(reader: R) -> Result<Container<R>> {
        let mut src = Source::new(reader)?;
        let start = src.array()?;
        src.seek(0)?;
        let (format, track) = if mkv::detect(&start) {
            let (mkv, track) = mkv::open(&mut src)?;
            (Format::Mkv(mkv), track)
        } else if mp4::detect(&start) {
            let (mp4, track) = mp4::open(&mut src, None)?;
            (Format::Mp4(mp4), track)
        } else if avi::detect(&start) {
            let (avi, track) = avi::open(&mut src)?;
            (Format::Avi(avi), track)
        } else if flv::detect(&start) {
            let (flv, track) = flv::open(&mut src)?;
            (Format::Flv(flv), track)
        } else {
            let start = src.bytes(src.left().min(1024))?;
            let layout = ts::detect(&start).ok_or(Error::UnknownFormat)?;
            let (ts, track) = ts::open(&mut src, layout)?;
            (Format::Ts(ts), track)
        };
        Ok(Container { src, format, track, pending: None })
    }

    /// Opens a segment of a video that is split into several files for
    /// streaming (HLS or DASH). `start` is the file that comes before the
    /// first segment, often called `init.mp4`.
    ///
    /// Timestamps count from the start of the video. Segments in MPEG-TS
    /// (`.ts`) need no such file: they work with [`Container::open`].
    pub fn open_segment(start: &[u8], segment: R) -> Result<Container<R>> {
        let mut src = Source::new(segment)?;
        let (mp4, track) = mp4::open(&mut src, Some(start))?;
        Ok(Container { src, format: Format::Mp4(mp4), track, pending: None })
    }

    /// Width of the picture as the file states it, in pixels before rotation.
    pub fn width(&self) -> u32 {
        self.track.width
    }

    /// Height of the picture as the file states it, in pixels before rotation.
    pub fn height(&self) -> u32 {
        self.track.height
    }

    /// Clockwise rotation that a player should apply: 0, 90, 180 or 270 degrees.
    pub fn rotation(&self) -> u16 {
        self.track.rotation
    }

    /// Whether a player should swap left and right, before the rotation.
    pub fn mirrored(&self) -> bool {
        self.track.mirrored
    }

    /// Width and height of a pixel relative to each other, before rotation,
    /// if the file has them. Otherwise see
    /// [`Frame::pixel_aspect`](crate::Frame::pixel_aspect).
    pub fn pixel_aspect(&self) -> Option<(u32, u32)> {
        self.track.pixel_aspect
    }

    /// Kind of Dolby Vision, if the file says that the video has it.
    pub fn dolby_vision(&self) -> Option<DolbyVision> {
        self.track.dolby_vision
    }

    /// Length of the video in nanoseconds, if known.
    pub fn duration(&self) -> Option<i64> {
        self.track.duration
    }

    /// Time in the file that timestamps count from, in nanoseconds. Recordings
    /// (MPEG-TS and FLV) can start at any time, but here they start at about 0.
    /// This is for finding the audio that belongs to a picture.
    pub fn origin(&self) -> i64 {
        self.track.origin
    }

    /// Parameter sets, which a decoder needs before the first packet and
    /// again after a jump.
    pub fn parameter_sets(&self) -> impl Iterator<Item = &[u8]> {
        self.track.config.parameter_sets.iter().map(|set| &set[..])
    }

    /// Whether a picture belongs to the part of the track that is to be shown.
    /// Pictures of trimmed videos may be there only because others refer to
    /// them.
    pub fn is_shown(&self, timestamp: i64) -> bool {
        match self.track.edit {
            Some(edit) => timestamp >= edit.start && edit.end.map_or(true, |end| timestamp < end),
            None => timestamp >= FIRST_SHOWN,
        }
    }

    /// Returns the next packet in decoding order, or `None` at the end.
    ///
    /// After an error other than [`Error::Io`], the next call goes on behind
    /// the damaged part.
    pub fn next_packet(&mut self) -> Result<Option<Packet>> {
        if let Some(packet) = self.pending.take() {
            return Ok(Some(packet));
        }
        let packet = match &mut self.format {
            Format::Mp4(mp4) => mp4.next_packet(&mut self.src)?,
            Format::Mkv(mkv) => mkv.next_packet(&mut self.src)?,
            Format::Avi(avi) => avi.next_packet(&mut self.src)?,
            Format::Flv(flv) => flv.next_packet(&mut self.src)?,
            Format::Ts(ts) => ts.next_packet(&mut self.src)?,
        };
        let length_size = self.track.config.length_size;
        Ok(packet.map(|packet| Packet { length_size, ..packet }))
    }

    /// Goes to the last key frame at or before `time` in nanoseconds, or to
    /// the first one if there is none. The next packet is that key frame.
    ///
    /// The decoder needs a [`reset`](crate::Decoder::reset) then.
    pub fn seek(&mut self, time: i64) -> Result<()> {
        let mut key_time = self.seek_near(time)?;
        loop {
            match self.next_packet() {
                Ok(Some(packet)) if packet.key => {
                    // The cluster may hold earlier key frames as well.
                    if key_time.is_some_and(|key_time| packet.timestamp < key_time) {
                        continue;
                    }
                    if key_time.is_some() && packet.timestamp > time {
                        // The index is inexact, so any key frame will do.
                        self.seek_near(time)?;
                        key_time = None;
                        continue;
                    }
                    self.pending = Some(packet);
                    return Ok(());
                }
                Ok(Some(_)) => {}
                Ok(None) => return Ok(()),
                Err(error @ Error::Io(_)) => return Err(error),
                Err(_) => {}
            }
        }
    }

    /// Goes to a position from which on the key frame for `time` follows.
    /// Returns the time of the key frame if others may precede it.
    fn seek_near(&mut self, time: i64) -> Result<Option<i64>> {
        self.pending = None;
        match &mut self.format {
            Format::Mp4(mp4) => {
                mp4.seek(time);
                Ok(None)
            }
            Format::Mkv(mkv) => mkv.seek(&mut self.src, time),
            Format::Avi(avi) => avi.seek(&mut self.src, time).map(|()| None),
            Format::Flv(flv) => flv.seek(&mut self.src, time).map(|()| None),
            Format::Ts(ts) => ts.seek(&mut self.src, time).map(|()| None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dolby_vision_record() {
        // Profile 7 with two layers, level 6, compatible with Blu-ray.
        let kind = DolbyVision::parse(&[1, 0, 7 << 1, 6 << 3 | 7, 6 << 4]).unwrap();
        assert_eq!((kind.profile, kind.level), (7, 6));
        assert_eq!((kind.compatibility, kind.enhancement_layer), (6, true));
        assert_eq!(DolbyVision::parse(&[1, 0, 10]), None);
    }

    #[test]
    fn shape_of_pixels() {
        assert_eq!(pixel_aspect(1920 * 480, 1080 * 720), Some((32, 27)));
        assert_eq!(pixel_aspect(5, 5), Some((1, 1)));
        assert_eq!(pixel_aspect(0, 5), None);
        assert_eq!(pixel_aspect(5, 0), None);
        assert_eq!(pixel_aspect(0, 0), None);
        assert_eq!(pixel_aspect(u64::MAX, 2), None);
    }
}
