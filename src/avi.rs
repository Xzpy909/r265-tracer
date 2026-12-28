//! AVI files, also those above 2 GB (OpenDML). The format predates H.265 and
//! has no times: it lists pictures in decoding order at a constant rate.

use crate::annexb::{self, Order, Place};
use crate::container::{Config, Packet, Track};
use crate::error::{Error, Result};
use crate::source::Source;
use std::collections::VecDeque;
use std::io::{Read, Seek};

/// Largest header or index that is read into memory.
const MAX_LIST: u64 = 1 << 28;
const NAMES: [&[u8; 4]; 5] = [b"HEVC", b"H265", b"HEV1", b"HVC1", b"X265"];

/// A coded picture in the file.
struct Chunk {
    offset: u64,
    size: u32,
    /// Whether the index lists it as a key frame, which can be wrong.
    key: bool,
    /// Its place in the video if pictures were not reordered. Empty chunks,
    /// which repeat the picture before, take a place as well.
    slot: u32,
}

/// Chunks of the video track.
#[derive(Default)]
struct Chunks {
    list: Vec<Chunk>,
    slots: u32,
}

impl Chunks {
    fn add(&mut self, offset: u64, size: u32, key: bool) {
        if size > 0 {
            self.list.push(Chunk { offset, size, key, slot: self.slots });
        }
        self.slots = self.slots.saturating_add(1);
    }
}

pub(crate) struct Avi {
    chunks: Chunks,
    /// Duration of a slot in seconds, as a fraction.
    scale: u32,
    rate: u32,
    /// Whether NAL units have lengths instead of start codes.
    length_size: Option<usize>,
    next: usize,
    order: Order,
    /// Pictures whose time is not known until later ones have been read.
    queue: VecDeque<Waiting>,
    /// Number of pictures whose time is known.
    placed: usize,
}

struct Waiting {
    packet: Packet,
    place: Place,
    placed: bool,
}

fn le32(data: &[u8], at: usize) -> u32 {
    data.get(at..at + 4).map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn le64(data: &[u8], at: usize) -> u64 {
    le32(data, at) as u64 | (le32(data, at + 4) as u64) << 32
}

/// Whether the first bytes of a file look like this format.
pub(crate) fn detect(start: &[u8; 12]) -> bool {
    start.starts_with(b"RIFF") && start.ends_with(b"AVI ")
}

/// The chunks inside a list, up to the first that is damaged.
fn chunks(mut data: &[u8]) -> impl Iterator<Item = (&[u8], &[u8])> {
    std::iter::from_fn(move || {
        let (id, size) = (data.get(..4)?, data.get(4..8)?);
        let size = le32(size, 0) as usize;
        let body = data.get(8..size.checked_add(8)?)?;
        // They are padded to an even size.
        data = data.get(8 + size + size % 2..).unwrap_or_default();
        Some((id, body))
    })
}

/// The video track as the header describes it.
struct Header {
    track: Track,
    length_size: Option<usize>,
    /// How the names of its chunks start.
    id: [u8; 3],
    scale: u32,
    rate: u32,
    /// Position and size of the parts of the index.
    index: Vec<(u64, u64)>,
}

impl Header {
    /// Reads the list `hdrl`.
    fn parse(data: &[u8]) -> Result<Header> {
        let lists = chunks(data)
            .filter_map(|(id, body)| body.strip_prefix(b"strl").filter(|_| id == b"LIST"));
        for (number, list) in lists.enumerate() {
            let find = |wanted: &[u8]| chunks(list).find(|(id, _)| *id == wanted).map(|c| c.1);
            let (Some(header), Some(format)) = (find(b"strh"), find(b"strf")) else { continue };
            let known = |data: &[u8], at: usize| {
                let name = data.get(at..at + 4).unwrap_or_default().to_ascii_uppercase();
                NAMES.iter().any(|known| name == known[..])
            };
            if !header.starts_with(b"vids") || !known(format, 16) && !known(header, 4) {
                continue;
            }
            let (scale, rate) = (le32(header, 20), le32(header, 24));
            if scale == 0 || rate == 0 {
                return Err(Error::Invalid("AVI frame rate"));
            }
            // The configuration may follow the BITMAPINFOHEADER.
            let extra = format.get(40..).unwrap_or_default();
            let record = Some(extra).filter(|extra| extra.first() == Some(&1));
            let config = match record {
                Some(record) => Config::parse(record)?,
                None => Config::new(Vec::new()),
            };
            let length_size = record.map(|_| config.length_size);
            let height = (le32(format, 8) as i32).unsigned_abs();
            return Ok(Header {
                track: Track::new(config, le32(format, 4), height),
                length_size,
                id: [b'0' + (number / 10 % 10) as u8, b'0' + (number % 10) as u8, b'd'],
                scale,
                rate,
                index: find(b"indx").map(index_parts).unwrap_or_default(),
            });
        }
        Err(Error::Unsupported("file without H.265 video"))
    }
}

/// Reads the list of index parts in a header (OpenDML).
fn index_parts(data: &[u8]) -> Vec<(u64, u64)> {
    if data.get(3) != Some(&0) {
        return Vec::new();
    }
    let entries = data.get(24..).unwrap_or_default().chunks_exact(16);
    let entries = entries.take(le32(data, 4) as usize);
    entries.map(|entry| (le64(entry, 0), le32(entry, 8) as u64)).collect()
}

/// Reads parts of an index (OpenDML). `None` if one of them is missing.
fn read_index<R: Read + Seek>(src: &mut Source<R>, parts: &[(u64, u64)]) -> Option<Chunks> {
    let mut out = Chunks::default();
    for &(pos, size) in parts {
        src.seek(pos).ok()?;
        let data = src.bytes(Some(size).filter(|&s| (8..MAX_LIST).contains(&s))?).ok()?;
        let data = &data[8..];
        // Type 1 lists chunks. Fields of interlaced video take more space.
        if data.get(3) != Some(&1) || data[0] < 2 {
            return None;
        }
        let base = le64(data, 12);
        let entries = data.get(24..)?.chunks_exact(4 * data[0] as usize);
        for entry in entries.take(le32(data, 4) as usize) {
            let size = le32(entry, 4);
            let offset = base.saturating_add(le32(entry, 0) as u64);
            out.add(offset, size & 0x7fff_ffff, size >> 31 == 0);
        }
    }
    Some(out).filter(|chunks| !chunks.list.is_empty())
}

/// Reads the index at the end (idx1). `movi` is where the list with the data
/// has its name.
fn read_old_index<R: Read + Seek>(
    src: &mut Source<R>,
    data: &[u8],
    movi: u64,
    id: &[u8; 3],
) -> Option<Chunks> {
    let mut entries = data.chunks_exact(16).filter(|entry| entry.starts_with(id)).peekable();
    // Positions count from the list or from the start of the file.
    let first = entries.peek()?;
    let base = [movi, 0].into_iter().find(|base| {
        src.seek(base + le32(first, 8) as u64).is_ok()
            && src.array::<4>().is_ok_and(|name| name == first[..4])
    })?;
    let mut out = Chunks::default();
    for entry in entries {
        out.add(base + 8 + le32(entry, 8) as u64, le32(entry, 12), entry[4] & 0x10 != 0);
    }
    Some(out)
}

/// Goes through the data between two positions, as the index is missing.
fn scan<R: Read + Seek>(
    src: &mut Source<R>,
    (start, end): (u64, u64),
    id: &[u8; 3],
    out: &mut Chunks,
) -> Result<()> {
    src.seek(start)?;
    while src.pos() + 8 <= end.min(src.len()) {
        let header: [u8; 8] = src.array()?;
        let size = le32(&header, 4);
        if header.starts_with(b"LIST") {
            // Chunks may be grouped (`rec `).
            src.seek(src.pos() + 4)?;
            continue;
        }
        if header.starts_with(id) {
            // Which ones are key frames will turn out.
            out.add(src.pos(), size, true);
        }
        src.seek(src.pos() + size as u64 + size as u64 % 2)?;
    }
    Ok(())
}

pub(crate) fn open<R: Read + Seek>(src: &mut Source<R>) -> Result<(Avi, Track)> {
    src.seek(0)?;
    let mut header = None;
    let mut movi = Vec::new();
    let mut old_index = Vec::new();
    while src.left() >= 8 {
        let head: [u8; 8] = src.array()?;
        let start = src.pos();
        // What is missing at the end does not matter.
        let size = (le32(&head, 4) as u64).min(src.left());
        let mut next = start + size + size % 2;
        match &head[..4] {
            b"RIFF" => next = start + 4,
            b"LIST" if size >= 4 => match &src.array::<4>()? {
                b"hdrl" if header.is_none() && size < MAX_LIST => {
                    header = Some(Header::parse(&src.bytes(size - 4)?)?);
                }
                b"movi" => {
                    // Recordings that broke off have no size.
                    let end = if size == 4 { src.len() } else { start + size };
                    next = end + end % 2;
                    movi.push((start + 4, end));
                }
                _ => {}
            },
            b"idx1" if old_index.is_empty() && size < MAX_LIST => old_index = src.bytes(size)?,
            _ => {}
        }
        src.seek(next)?;
    }
    let mut header = header.ok_or(Error::Invalid("AVI file without a header"))?;
    let mut chunks = read_index(src, &header.index);
    if let (None, &[(start, _)]) = (&chunks, &movi[..]) {
        chunks = read_old_index(src, &old_index, start - 4, &header.id);
    }
    let chunks = match chunks {
        Some(chunks) => chunks,
        None => {
            let mut chunks = Chunks::default();
            for part in movi {
                scan(src, part, &header.id, &mut chunks)?;
            }
            chunks
        }
    };

    let mut avi = Avi {
        chunks,
        scale: header.scale,
        rate: header.rate,
        length_size: header.length_size,
        next: 0,
        order: Order::default(),
        queue: VecDeque::new(),
        placed: 0,
    };
    let sets = &header.track.config.parameter_sets;
    avi.order.place(sets.iter().map(|set| &set[..]));
    header.track.duration = Some(avi.time(avi.chunks.slots));
    Ok((avi, header.track))
}

impl Avi {
    /// Time of a slot in nanoseconds.
    fn time(&self, slot: u32) -> i64 {
        let time = slot as u128 * self.scale as u128 * 1_000_000_000 / self.rate as u128;
        i64::try_from(time).unwrap_or(i64::MAX)
    }

    fn read_chunk<R: Read + Seek>(&self, src: &mut Source<R>, index: usize) -> Result<Packet> {
        let chunk = &self.chunks.list[index];
        src.seek(chunk.offset)?;
        let data = src.bytes(chunk.size as u64)?;
        let mut packet = match self.length_size {
            Some(size) => Packet::new(data, 0, false).with_length_size(size),
            None => Packet::new(annexb::with_lengths(&data), 0, false),
        };
        let key = packet.nals().any(annexb::is_key);
        packet.key = key;
        Ok(packet)
    }

    /// Gives a time to the pictures that are shown next, until `left` of them
    /// are without one.
    fn place(&mut self, left: usize) {
        let waiting = self.queue.iter().filter(|w| !w.placed).count();
        for _ in left..waiting {
            let next = self.queue.iter_mut().filter(|w| !w.placed);
            let Some(next) = next.min_by_key(|w| w.place.poc) else { return };
            next.placed = true;
            let slot = self.chunks.list.get(self.placed).map_or(0, |chunk| chunk.slot);
            self.placed += 1;
            next.packet.timestamp = slot as i64;
        }
    }

    pub fn next_packet<R: Read + Seek>(&mut self, src: &mut Source<R>) -> Result<Option<Packet>> {
        while self.queue.front().map_or(true, |w| !w.placed) {
            if self.next >= self.chunks.list.len() {
                if self.queue.is_empty() {
                    return Ok(None);
                }
                self.place(0);
                break;
            }
            self.next += 1;
            let packet = match self.read_chunk(src, self.next - 1) {
                Ok(packet) => packet,
                Err(error) => {
                    // A picture is missing, but the others keep their times.
                    self.place(0);
                    self.placed = self.next;
                    return Err(error);
                }
            };
            let last = self.queue.back().map_or(Place::default(), |w| w.place);
            let unknown = Place { first: false, poc: last.poc.saturating_add(1), ..last };
            let place = self.order.place(packet.nals()).unwrap_or(unknown);
            if place.first {
                self.place(0);
            }
            self.queue.push_back(Waiting { packet, place, placed: false });
            self.place(place.depth);
        }
        let Some(Waiting { mut packet, .. }) = self.queue.pop_front() else { return Ok(None) };
        packet.timestamp = self.time(packet.timestamp as u32);
        Ok(Some(packet))
    }

    fn go(&mut self, index: usize) {
        self.queue.clear();
        self.next = index;
        self.placed = index;
    }

    /// Goes to the last key frame at or before `time`, or else the first one.
    pub fn seek<R: Read + Seek>(&mut self, src: &mut Source<R>, time: i64) -> Result<()> {
        // No picture is shown earlier than its place in decoding order.
        let mut end = self.chunks.list.partition_point(|chunk| self.time(chunk.slot) <= time);
        while let Some(index) = self.chunks.list[..end].iter().rposition(|chunk| chunk.key) {
            self.go(index);
            match self.next_packet(src) {
                Ok(Some(packet)) if packet.key && packet.timestamp <= time => {
                    self.go(index);
                    return Ok(());
                }
                Err(error @ Error::Io(_)) => return Err(error),
                _ => end = index,
            }
        }
        self.go(0);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_in_parts() {
        // One part with two chunks at 100 and 120, the second no key frame.
        let mut part = b"ix00\x28\0\0\0\x02\0\0\x01\x02\0\0\x0000dc".to_vec();
        part.extend([96, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        part.extend([4, 0, 0, 0, 9, 0, 0, 0, 24, 0, 0, 0, 7, 0, 0, 0x80]);
        let mut parts = vec![4, 0, 0, 0, 1, 0, 0, 0];
        parts.extend([0; 16]);
        parts.extend([0, 0, 0, 0, 0, 0, 0, 0, 48, 0, 0, 0, 2, 0, 0, 0]);
        let parts = index_parts(&parts);
        assert_eq!(parts, [(0, 48)]);
        let mut src = Source::new(std::io::Cursor::new(part)).unwrap();
        let chunks = read_index(&mut src, &parts).unwrap();
        let list: Vec<_> = chunks.list.iter().map(|c| (c.offset, c.size, c.key, c.slot)).collect();
        assert_eq!(list, [(100, 9, true, 0), (120, 7, false, 1)]);
    }
}
