use std::fmt;

/// Result type used throughout the crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Why a stream could not be decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The data ends before it should.
    Truncated,
    /// The data breaks the rules of the format. The text says where.
    Invalid(&'static str),
    /// The stream is (or may be) valid, but uses a feature this decoder lacks.
    Unsupported(&'static str),
    /// The file is none of those that [`Container`](crate::Container) reads. It
    /// may still be a raw stream, for [`split_annex_b`](crate::split_annex_b).
    UnknownFormat,
    /// A picture is larger than [`Options::max_pixels`](crate::Options::max_pixels),
    /// or the index of a file is larger than any real one.
    TooLarge,
    /// A file could not be read.
    Io(std::io::ErrorKind),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Truncated => f.write_str("unexpected end of data"),
            Error::Invalid(what) => write!(f, "invalid data: {what}"),
            Error::Unsupported(what) => write!(f, "unsupported feature: {what}"),
            Error::UnknownFormat => f.write_str("unknown file format"),
            Error::TooLarge => f.write_str("picture or file index is too large"),
            Error::Io(kind) => write!(f, "cannot read the file: {kind}"),
        }
    }
}

impl std::error::Error for Error {}
