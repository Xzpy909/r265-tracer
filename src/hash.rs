//! Picture hashes that streams can carry in SEI messages (H.265 D.3.19).

use crate::bits::BitReader;
use crate::error::Result;
use crate::picture::Picture;
use crate::Plane;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Hash {
    Md5([u8; 16]),
    Crc(u16),
    Checksum(u32),
}

/// Hashes of the planes of a picture.
pub(crate) struct PictureHash([Hash; 3]);

/// Finds an SEI message in the unescaped payload of an SEI NAL unit and
/// returns a reader at its start.
pub(crate) fn find_sei(data: &[u8], wanted: usize) -> Result<Option<BitReader<'_>>> {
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

/// Looks for a hash in the unescaped payload of an SEI NAL unit.
pub(crate) fn parse_sei(data: &[u8], planes: usize) -> Result<Option<PictureHash>> {
    let Some(mut r) = find_sei(data, 132)? else { return Ok(None) };
    let method = r.bits(8)?;
    let mut hashes = [Hash::Checksum(0); 3];
    for hash in &mut hashes[..planes] {
        *hash = match method {
            0 => {
                let mut md5 = [0; 16];
                for byte in &mut md5 {
                    *byte = r.bits(8)? as u8;
                }
                Hash::Md5(md5)
            }
            1 => Hash::Crc(r.bits(16)? as u16),
            2 => Hash::Checksum(r.bits(32)?),
            _ => return Ok(None),
        };
    }
    Ok(Some(PictureHash(hashes)))
}

impl PictureHash {
    pub fn matches(&self, picture: &Picture) -> bool {
        picture.planes.iter().enumerate().zip(&self.0).all(|((c, plane), hash)| {
            let wide = picture.sps.bit_depth(c) > 8;
            match hash {
                Hash::Md5(expected) => plane_md5(plane, wide) == *expected,
                Hash::Crc(expected) => crc(plane, wide) == *expected,
                Hash::Checksum(expected) => checksum(plane, wide) == *expected,
            }
        })
    }
}

fn plane_md5(plane: &Plane, wide: bool) -> [u8; 16] {
    let mut md5 = Md5::new();
    let mut bytes = Vec::new();
    for row in plane.data.chunks(plane.width) {
        bytes.clear();
        if wide {
            bytes.extend(row.iter().flat_map(|v| v.to_le_bytes()));
        } else {
            bytes.extend(row.iter().map(|&v| v as u8));
        }
        md5.update(&bytes);
    }
    md5.finish()
}

fn crc(plane: &Plane, wide: bool) -> u16 {
    let mut crc = 0xffffu32;
    let mut push = |byte: u32, bits: u32| {
        for i in (0..bits).rev() {
            let top = crc >> 15 & 1;
            crc = (crc << 1 | (byte >> i & 1)) & 0xffff;
            crc ^= top * 0x1021;
        }
    };
    for &v in &plane.data {
        push(v as u32 & 255, 8);
        if wide {
            push(v as u32 >> 8, 8);
        }
    }
    push(0, 16);
    crc as u16
}

fn checksum(plane: &Plane, wide: bool) -> u32 {
    let mut sum = 0u32;
    for (y, row) in plane.data.chunks(plane.width).enumerate() {
        for (x, &v) in row.iter().enumerate() {
            let mask = ((x & 255) ^ (y & 255) ^ (x >> 8) ^ (y >> 8)) as u32;
            sum = sum.wrapping_add(v as u32 & 255 ^ mask);
            if wide {
                sum = sum.wrapping_add(v as u32 >> 8 ^ mask);
            }
        }
    }
    sum
}

/// MD5 (RFC 1321).
struct Md5 {
    state: [u32; 4],
    block: [u8; 64],
    used: usize,
    length: u64,
}

const SHIFTS: [[u32; 4]; 4] = [[7, 12, 17, 22], [5, 9, 14, 20], [4, 11, 16, 23], [6, 10, 15, 21]];

#[rustfmt::skip]
const SINES: [u32; 64] = [
    0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
    0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
    0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
    0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
    0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
    0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
    0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
    0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
];

impl Md5 {
    fn new() -> Md5 {
        let state = [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476];
        Md5 { state, block: [0; 64], used: 0, length: 0 }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.length += data.len() as u64;
        while !data.is_empty() {
            let n = data.len().min(64 - self.used);
            self.block[self.used..self.used + n].copy_from_slice(&data[..n]);
            self.used += n;
            data = &data[n..];
            if self.used == 64 {
                self.compress();
                self.used = 0;
            }
        }
    }

    fn compress(&mut self) {
        let word = |i: usize| {
            let b = &self.block[4 * i..];
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        };
        let words: [u32; 16] = std::array::from_fn(word);
        let [mut a, mut b, mut c, mut d] = self.state;
        for i in 0..64 {
            let (f, k) = match i / 16 {
                0 => (b & c | !b & d, i),
                1 => (d & b | !d & c, 5 * i + 1),
                2 => (b ^ c ^ d, 3 * i + 5),
                _ => (c ^ (b | !d), 7 * i),
            };
            let sum = a.wrapping_add(f).wrapping_add(SINES[i]).wrapping_add(words[k % 16]);
            (a, d, c) = (d, c, b);
            b = b.wrapping_add(sum.rotate_left(SHIFTS[i / 16][i % 4]));
        }
        for (s, v) in self.state.iter_mut().zip([a, b, c, d]) {
            *s = s.wrapping_add(v);
        }
    }

    fn finish(mut self) -> [u8; 16] {
        let bits = self.length * 8;
        self.update(&[0x80]);
        while self.used != 56 {
            self.update(&[0]);
        }
        self.update(&bits.to_le_bytes());
        let mut out = [0; 16];
        for (d, s) in out.chunks_exact_mut(4).zip(self.state) {
            d.copy_from_slice(&s.to_le_bytes());
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn md5() {
        let digest = |data: &[u8]| {
            let mut md5 = Md5::new();
            md5.update(data);
            md5.finish().iter().map(|b| format!("{b:02x}")).collect::<String>()
        };
        assert_eq!(digest(b""), "d41d8cd98f00b204e9800998ecf8427e");
        assert_eq!(digest(b"abc"), "900150983cd24fb0d6963f7d28e17f72");
        assert_eq!(digest(&[b'a'; 64]), "014842d480b571495a4a0363793f7367");
    }
}
