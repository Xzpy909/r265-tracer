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
    /// A picture is larger than [`Options::max_pixels`](crate::Options::max_pixels).
    TooLarge,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Truncated => f.write_str("unexpected end of data"),
            Error::Invalid(what) => write!(f, "invalid data: {what}"),
            Error::Unsupported(what) => write!(f, "unsupported feature: {what}"),
            Error::TooLarge => f.write_str("picture exceeds the pixel limit"),
        }
    }
}

impl std::error::Error for Error {}
