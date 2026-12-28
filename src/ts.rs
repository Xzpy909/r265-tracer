//! MPEG-2 transport streams (ISO/IEC 13818-1), as in TV recordings, segments
//! for streaming and files from Blu-ray discs (M2TS).

use crate::annexb;
use crate::container::{DolbyVision, Packet, Track};
use crate::error::{Error, Result};
use crate::source::Source;
use std::collections::BTreeMap;
use std::io::{Read, Seek};

const SYNC: u8 = 0x47;
/// How far to look for the tables and for the first key frame.
const MAX_SEARCH: u64 = 1 << 26;
/// Largest coded picture.
const MAX_PICTURE: usize = 1 << 26;
/// Packets in a row that have to look right to recognize the format.
const PROBE: usize = 5;
/// Pictures behind the first key frame that may be shown before it.
const MAX_LEADING: usize = 16;

/// How transport packets of 188 bytes are laid out in the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Layout {
    /// Position of the first packet.
    start: u64,
    /// Distance between packets. M2TS files have 4 bytes in front of each one,
    /// and some recordings have 16 bytes of error correction behind it.
    size: u64,
}

/// A piece of a stream from one transport packet.
struct Piece {
    pid: u16,
    /// Whether a new table or picture starts here.
    start: bool,
    scrambled: bool,
    counter: u8,
    data: Vec<u8>,
}

/// A coded picture.
struct Picture {
    /// Where its first packet is.
    pos: u64,
    /// In units of 1/90000 seconds, without the upper bits.
    time: u64,
    /// NAL units with their lengths.
    data: Vec<u8>,
    key: bool,
}

/// Start of a picture whose end has not been read.
struct Partial {
    pos: u64,
    time: u64,
    data: Vec<u8>,
}

pub(crate) struct Ts {
    layout: Layout,
    pid: u16,
    /// Time that counts as zero.
    origin: u64,
    partial: Option<Partial>,
    counter: Option<u8>,
}

/// Looks for the pattern of transport packets at the start of a file.
pub(crate) fn detect(start: &[u8]) -> Option<Layout> {
    [188, 192, 204].into_iter().find_map(|size| {
        let last = start.len().checked_sub((PROBE - 1) * size)?;
        let fits = |&at: &usize| (0..PROBE).all(|n| start[at + n * size] == SYNC);
        let at = (0..last.min(size)).find(fits)?;
        Some(Layout { start: at as u64, size: size as u64 })
    })
}

/// Reads the next transport packet with data. `None` at the end.
fn next_piece<R: Read + Seek>(src: &mut Source<R>, layout: Layout) -> Result<Option<Piece>> {
    while src.left() >= 188 {
        let at = src.pos();
        let packet: [u8; 188] = src.array()?;
        if packet[0] != SYNC {
            // Bytes are missing or there is something else in between.
            find_sync(src, at + 1, layout)?;
            continue;
        }
        src.seek(at + layout.size)?;
        let pid = (packet[1] as u16 & 0x1f) << 8 | packet[2] as u16;
        // An adaptation field may precede the data or replace it.
        let start = if packet[3] & 0x20 != 0 { 5 + packet[4] as usize } else { 4 };
        if packet[3] & 0x10 == 0 || start >= packet.len() {
            continue;
        }
        return Ok(Some(Piece {
            pid,
            start: packet[1] & 0x40 != 0,
            scrambled: packet[3] & 0xc0 != 0,
            counter: packet[3] & 15,
            data: packet[start..].to_vec(),
        }));
    }
    src.seek(src.len())?;
    Ok(None)
}

/// Goes to the next transport packet at or after `pos`.
fn find_sync<R: Read + Seek>(src: &mut Source<R>, pos: u64, layout: Layout) -> Result<()> {
    src.seek(pos)?;
    let size = layout.size as usize;
    while src.left() >= 188 {
        let start = src.pos();
        let data = src.bytes(src.left().min(1 << 14))?;
        // Three in a row, unless the file ends before.
        let fits = |&at: &usize| {
            (0..3).all(|n| data.get(at + n * size).map_or(src.left() == 0, |&b| b == SYNC))
        };
        if let Some(at) = (0..data.len()).find(fits) {
            return src.seek(start + at as u64);
        }
        src.seek(start + (data.len() as u64).saturating_sub(2 * layout.size).max(1))?;
    }
    src.seek(src.len())
}

/// Collects tables (sections) that are spread over several packets.
#[derive(Default)]
struct Sections(BTreeMap<u16, Vec<u8>>);

impl Sections {
    /// Returns the table once it is complete, without its checksum.
    fn add(&mut self, piece: &Piece) -> Option<Vec<u8>> {
        let mut data = &piece.data[..];
        if piece.start {
            // The rest of the table before comes first.
            data = data.get(1 + data[0] as usize..)?;
            self.0.insert(piece.pid, Vec::new());
        }
        let section = self.0.get_mut(&piece.pid)?;
        section.extend(data);
        let &[_, a, b, ..] = &section[..] else { return None };
        let size = 3 + ((a as usize & 15) << 8 | b as usize);
        if section.len() < size {
            return None;
        }
        let mut section = self.0.remove(&piece.pid)?;
        section.truncate(size.checked_sub(4)?);
        Some(section)
    }
}

/// Finds the H.265 stream in a program map table. Returns its PID and the kind
/// of Dolby Vision.
fn find_stream(section: &[u8]) -> Option<(u16, Option<DolbyVision>)> {
    let length = |b: &[u8]| (b[0] as usize & 15) << 8 | b[1] as usize;
    let mut rest = section.get(12 + length(section.get(10..12)?)..)?;
    while let [kind, a, b, c, d, more @ ..] = rest {
        let pid = (*a as u16 & 0x1f) << 8 | *b as u16;
        let descriptors = more.get(..length(&[*c, *d]))?;
        rest = &more[descriptors.len()..];
        let find = |wanted: u8| {
            let mut data = descriptors;
            std::iter::from_fn(move || {
                let [tag, size, more @ ..] = data else { return None };
                let body = more.get(..*size as usize)?;
                data = &more[body.len()..];
                Some((*tag, body))
            })
            .filter(move |(tag, _)| *tag == wanted)
            .map(|(_, body)| body)
        };
        let registered = |name: &[u8]| find(5).any(|body| body.starts_with(name));
        if *kind == 0x24 || *kind == 6 && registered(b"HEVC") {
            let dolby_vision = find(0xb0).next().filter(|_| registered(b"DOVI"));
            return Some((pid, dolby_vision.and_then(DolbyVision::parse)));
        }
    }
    None
}

pub(crate) fn open<R: Read + Seek>(src: &mut Source<R>, layout: Layout) -> Result<(Ts, Track)> {
    src.seek(layout.start)?;
    let mut sections = Sections::default();
    let mut maps = Vec::new();
    let mut found = None;
    while src.pos() < MAX_SEARCH && found.is_none() {
        let Some(piece) = next_piece(src, layout)? else { break };
        if piece.pid == 0 {
            let Some(section) = sections.add(&piece) else { continue };
            // Number of each program and the PID of its map. The program 0 is
            // something else.
            let programs = section.get(8..).unwrap_or_default().chunks_exact(4);
            let programs = programs.filter(|p| p[..2] != [0, 0]);
            maps.extend(programs.map(|p| (p[2] as u16 & 0x1f) << 8 | p[3] as u16));
        } else if maps.contains(&piece.pid) {
            found = sections.add(&piece).and_then(|section| find_stream(&section));
        }
    }
    let (pid, dolby_vision) = found.ok_or(Error::Unsupported("file without H.265 video"))?;

    let mut ts = Ts { layout, pid, origin: 0, partial: None, counter: None };
    ts.go(src, layout.start)?;
    // Recordings can start anywhere, so what precedes the first key frame is
    // of no use.
    let mut first = None;
    while src.pos() < MAX_SEARCH && first.is_none() {
        let Some(picture) = ts.next_picture(src)? else { break };
        if picture.key {
            let packet = Packet::new(picture.data, 0, true);
            first = annexb::describe(packet.nals()).map(|track| (track, picture.pos, picture.time));
        }
    }
    let (mut track, start, time) = first.ok_or(Error::Invalid("video without a key frame"))?;
    track.dolby_vision = dolby_vision;
    ts.origin = time;
    let mut earliest = 0;
    for _ in 0..MAX_LEADING {
        let Some(picture) = ts.next_picture(src)?.filter(|p| !p.key) else { break };
        earliest = earliest.min(ts.ticks(picture.time));
    }
    ts.origin = time.wrapping_add_signed(earliest);
    ts.layout.start = start;
    track.duration = ts.duration(src)?;
    track.origin = (ts.origin % (1 << 33)) as i64 * 100_000 / 9;
    ts.go(src, start)?;
    Ok((ts, track))
}

impl Ts {
    /// Time since the origin, in units of 1/90000 seconds. The counter in the
    /// file starts again after 26.5 hours.
    fn ticks(&self, time: u64) -> i64 {
        const RANGE: u64 = 1 << 33;
        const BEFORE: u64 = 1 << 30;
        let distance = time.wrapping_sub(self.origin).wrapping_add(BEFORE) % RANGE;
        distance as i64 - BEFORE as i64
    }

    fn nanoseconds(&self, time: u64) -> i64 {
        self.ticks(time) * 100_000 / 9
    }

    fn go<R: Read + Seek>(&mut self, src: &mut Source<R>, pos: u64) -> Result<()> {
        self.partial = None;
        self.counter = None;
        src.seek(pos)
    }

    /// Length of the video, from the last pictures in the file.
    fn duration<R: Read + Seek>(&mut self, src: &mut Source<R>) -> Result<Option<i64>> {
        let mut length = 1 << 20;
        loop {
            let start = self.align(src.len().saturating_sub(length));
            self.go(src, start)?;
            let mut times = Vec::new();
            while let Some(picture) = self.next_picture(src)? {
                times.push(self.ticks(picture.time));
            }
            times.sort_unstable();
            times.dedup();
            // The last picture is shown for as long as the one before.
            if let [.., before, last] = times[..] {
                return Ok(Some((2 * last - before) * 100_000 / 9));
            }
            if start == self.layout.start || length >= MAX_SEARCH {
                return Ok(None);
            }
            length *= 4;
        }
    }

    /// Start of the transport packet at a position, if no bytes are missing.
    fn align(&self, pos: u64) -> u64 {
        let Layout { start, size } = self.layout;
        start + pos.saturating_sub(start) / size * size
    }

    /// Returns the next picture with a time of its own, and with it all data
    /// that has none. `None` at the end.
    fn next_picture<R: Read + Seek>(&mut self, src: &mut Source<R>) -> Result<Option<Picture>> {
        loop {
            let pos = src.pos();
            let Some(piece) = next_piece(src, self.layout)? else {
                return Ok(self.partial.take().map(Picture::from));
            };
            if piece.pid != self.pid {
                continue;
            }
            if piece.scrambled {
                return Err(Error::Unsupported("encrypted video"));
            }
            // A packet may be sent twice.
            if self.counter.replace(piece.counter) == Some(piece.counter) && !piece.start {
                continue;
            }
            let mut data = &piece.data[..];
            if piece.start {
                let Some((time, body)) = packet_header(data) else {
                    // The data that follows is of unknown kind.
                    match self.partial.take() {
                        Some(partial) => return Ok(Some(partial.into())),
                        None => continue,
                    }
                };
                data = body;
                if let Some(time) = time {
                    let partial = Partial { pos, time, data: data.to_vec() };
                    match self.partial.replace(partial) {
                        Some(partial) => return Ok(Some(partial.into())),
                        None => continue,
                    }
                }
            }
            if let Some(partial) = &mut self.partial {
                if partial.data.len() > MAX_PICTURE {
                    self.partial = None;
                    return Err(Error::Invalid("size of a coded picture"));
                }
                partial.data.extend(data);
            }
        }
    }

    pub fn next_packet<R: Read + Seek>(&mut self, src: &mut Source<R>) -> Result<Option<Packet>> {
        let picture = self.next_picture(src)?;
        Ok(picture.map(|p| Packet::new(p.data, self.nanoseconds(p.time), p.key)))
    }

    /// Goes to the last key frame at or before `time`, or else the first one.
    pub fn seek<R: Read + Seek>(&mut self, src: &mut Source<R>, time: i64) -> Result<()> {
        // All pictures before that key frame are shown before `time`, so it
        // is not behind the first picture that is shown later.
        let (mut low, mut high) = (self.layout.start, src.len());
        while high - low > 1 << 16 {
            let middle = self.align(low + (high - low) / 2);
            self.go(src, middle)?;
            match self.next_start(src)? {
                Some((_, found)) if self.nanoseconds(found) <= time => low = middle,
                _ => high = middle,
            }
        }
        // The picture that starts behind `high` may still be the one.
        let mut end = high;
        let mut length = 1 << 20;
        loop {
            let start = self.align(end.saturating_sub(length));
            self.go(src, start)?;
            let mut last = None;
            while let Some(picture) = self.next_picture(src)? {
                if picture.key && self.nanoseconds(picture.time) <= time {
                    last = Some(picture.pos);
                }
                if picture.pos > end {
                    break;
                }
            }
            if last.is_some() || start == self.layout.start {
                return self.go(src, last.unwrap_or(self.layout.start));
            }
            // A picture may lie across the start.
            end = start;
            length *= 2;
        }
    }

    /// Finds the next picture without reading all of it. Returns its position
    /// and its time.
    fn next_start<R: Read + Seek>(&mut self, src: &mut Source<R>) -> Result<Option<(u64, u64)>> {
        loop {
            let pos = src.pos();
            let Some(piece) = next_piece(src, self.layout)? else { return Ok(None) };
            if piece.pid == self.pid && piece.start {
                if let Some((Some(time), _)) = packet_header(&piece.data) {
                    return Ok(Some((pos, time)));
                }
            }
        }
    }
}

impl From<Partial> for Picture {
    fn from(partial: Partial) -> Picture {
        let packet = Packet::new(annexb::with_lengths(&partial.data), 0, false);
        let key = packet.nals().any(annexb::is_key);
        Picture { pos: partial.pos, time: partial.time, data: packet.into_data(), key }
    }
}

/// Reads the header of a PES packet. Returns the presentation time, if there
/// is one, and the data behind the header.
fn packet_header(data: &[u8]) -> Option<(Option<u64>, &[u8])> {
    let &[0, 0, 1, _, _, _, _, flags, size, ref rest @ ..] = data else { return None };
    let body = rest.get(size as usize..)?;
    let time = match rest {
        &[a, b, c, d, e, ..] if flags & 0x80 != 0 && size >= 5 => {
            let [a, b, c, d, e] = [a, b, c, d, e].map(u64::from);
            Some((a >> 1 & 7) << 30 | b << 22 | (c >> 1) << 15 | d << 7 | e >> 1)
        }
        _ => None,
    };
    Some((time, body))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts() {
        let mut data = vec![0; 2000];
        for n in 0..6 {
            data[4 + n * 192] = SYNC;
        }
        assert_eq!(detect(&data), Some(Layout { start: 4, size: 192 }));
        data[4 + 192] = 0;
        // The rest is enough.
        assert_eq!(detect(&data), None);
        assert_eq!(detect(&data[..20]), None);
    }

    #[test]
    fn header_with_time() {
        // 2^32 + 1 in units of 1/90000 seconds.
        let data = [0, 0, 1, 0xe0, 0, 0, 0x80, 0x80, 5, 0x29, 0, 1, 0, 3, 7];
        assert_eq!(packet_header(&data), Some((Some((1 << 32) + 1), &[7][..])));
        assert_eq!(packet_header(&data[..12]), None);
    }

    #[test]
    fn times_start_again() {
        let layout = Layout { start: 0, size: 188 };
        let origin = (1 << 33) - 9;
        let ts = Ts { layout, pid: 0, origin, partial: None, counter: None };
        assert_eq!(ts.nanoseconds(9), 200_000);
        assert_eq!(ts.nanoseconds(origin - 9), -100_000);
    }

    #[test]
    fn streams_in_a_program() {
        // Audio, then H.265 as private data with a registration descriptor.
        let mut section = vec![2, 0, 0, 0, 1, 0xc1, 0, 0, 0xe1, 0, 0xf0, 0];
        section.extend([0x0f, 0xe1, 1, 0xf0, 0]);
        assert!(find_stream(&section).is_none());
        section.extend([6, 0xe1, 2, 0xf0, 6, 5, 4, b'H', b'E', b'V', b'C']);
        assert_eq!(find_stream(&section), Some((0x102, None)));
    }
}
