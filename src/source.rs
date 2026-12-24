//! Buffered reading at any position of a file.

use crate::error::{Error, Result};
use std::io::{BufReader, ErrorKind, Read, Seek, SeekFrom};

pub(crate) struct Source<R> {
    reader: BufReader<R>,
    pos: u64,
    len: u64,
}

fn convert(error: std::io::Error) -> Error {
    match error.kind() {
        ErrorKind::UnexpectedEof => Error::Truncated,
        kind => Error::Io(kind),
    }
}

impl<R: Read + Seek> Source<R> {
    pub fn new(mut reader: R) -> Result<Self> {
        let len = reader.seek(SeekFrom::End(0)).map_err(convert)?;
        reader.rewind().map_err(convert)?;
        Ok(Source { reader: BufReader::with_capacity(1 << 16, reader), pos: 0, len })
    }

    pub fn pos(&self) -> u64 {
        self.pos
    }

    pub fn len(&self) -> u64 {
        self.len
    }

    /// Number of bytes behind the current position.
    pub fn left(&self) -> u64 {
        self.len.saturating_sub(self.pos)
    }

    /// Goes to a position, at most to the end of the file.
    pub fn seek(&mut self, pos: u64) -> Result<()> {
        let pos = pos.min(self.len);
        let result = match i64::try_from(pos as i128 - self.pos as i128) {
            Ok(offset) => self.reader.seek_relative(offset),
            Err(_) => self.reader.seek(SeekFrom::Start(pos)).map(|_| ()),
        };
        result.map_err(convert)?;
        self.pos = pos;
        Ok(())
    }

    pub fn read(&mut self, out: &mut [u8]) -> Result<()> {
        if out.len() as u64 > self.left() {
            return Err(Error::Truncated);
        }
        let start = self.pos;
        if let Err(error) = self.reader.read_exact(out) {
            // How far the reader got is unknown.
            let _ = self.reader.seek(SeekFrom::Start(start));
            return Err(convert(error));
        }
        self.pos += out.len() as u64;
        Ok(())
    }

    pub fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut out = [0; N];
        self.read(&mut out)?;
        Ok(out)
    }

    /// Reads `size` bytes. Memory is only allocated if the file has them.
    pub fn bytes(&mut self, size: u64) -> Result<Vec<u8>> {
        if size > self.left() {
            return Err(Error::Truncated);
        }
        let mut out = vec![0; usize::try_from(size).map_err(|_| Error::TooLarge)?];
        self.read(&mut out)?;
        Ok(out)
    }
}
