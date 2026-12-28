//! H.265 (HEVC) video decoder in pure Rust without dependencies.
//!
//! `unsafe` is only used for vector instructions, in one module. Without the
//! default feature `simd`, there is none.
//!
//! ```no_run
//! let stream = std::fs::read("video.hevc").unwrap();
//! let mut decoder = r265_tracer::Decoder::new(r265_tracer::Options::default());
//! for nal in r265_tracer::split_annex_b(&stream) {
//!     if let Err(error) = decoder.push_nal(nal) {
//!         eprintln!("{error}");
//!     }
//!     while let Some(frame) = decoder.next_frame() {
//!         println!("{} x {}, POC {}", frame.width, frame.height, frame.poc);
//!     }
//! }
//! decoder.flush();
//! while let Some(frame) = decoder.next_frame() {
//!     println!("{} x {}, POC {}", frame.width, frame.height, frame.poc);
//! }
//! ```
//!
//! The decoder takes NAL units in decoding order and returns pictures in
//! output order. [`Video`] reads files: MP4, MOV, MKV, WebM, MPEG-TS, AVI and
//! FLV.

#![cfg_attr(not(feature = "simd"), forbid(unsafe_code))]

mod annexb;
mod avi;
mod bits;
mod cabac;
mod container;
mod ctu;
mod deblock;
mod decoder;
mod depth;
mod error;
mod flv;
mod hash;
mod inflate;
mod inter;
mod interlayer;
mod intra;
mod layers;
mod mkv;
mod motion;
mod mp4;
mod params;
mod picture;
mod poc;
mod reference;
mod residual;
mod sao;
mod sei;
mod simd;
mod slice;
mod source;
#[cfg(test)]
mod stress;
mod transform;
mod ts;
mod video;
mod views;
mod work;

pub use bits::{split_annex_b, starts_key_frame};
pub use container::{Container, DolbyVision, Packet};
pub use decoder::Decoder;
pub use error::{Error, Result};
pub use video::Video;

/// Settings for a [`Decoder`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Options {
    /// Largest number of pixels in a picture, by default 2^26 (67 megapixels).
    ///
    /// The size stands in the stream header, so a tiny damaged stream can ask
    /// for a lot of memory. The decoder may keep 17 pictures.
    pub max_pixels: usize,
    /// Compare pictures with the hashes in the stream, if it has any. The
    /// result is in [`Frame::hash`]. Off by default because it takes time.
    pub verify_hashes: bool,
    /// Decode all layers of the stream, not only the base layer: transparency,
    /// the second view of stereo video and so on. They are in
    /// [`Frame::layers`]. Off by default because it takes time, and streams
    /// with several layers are also meant to be shown without them.
    pub layers: bool,
    /// Start at any picture instead of waiting for a key frame or a recovery
    /// point. The first pictures then look wrong and are marked as damaged.
    /// Off by default.
    pub start_anywhere: bool,
    /// Number of threads that decode, each a different picture. 1 is the
    /// default and means that the decoder works in the thread that calls it.
    /// 0 stands for one thread per processor core, but at most 8.
    ///
    /// With several threads, pictures come out of [`Decoder::next_frame`]
    /// later, by up to two more pictures than there are threads, and [`Decoder::push_nal`] does not report
    /// errors in the contents of slices: they only lead to
    /// [`Frame::damaged`]. The frames themselves are the same.
    pub threads: usize,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            max_pixels: 1 << 26,
            verify_hashes: false,
            layers: false,
            start_anywhere: false,
            threads: 1,
        }
    }
}

/// How the chroma planes relate to the luma plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChromaFormat {
    /// No chroma planes.
    Monochrome,
    /// Half width and half height.
    Yuv420,
    /// Half width.
    Yuv422,
    /// Full size.
    Yuv444,
}

impl ChromaFormat {
    /// Number of planes including luma.
    pub fn planes(self) -> usize {
        match self {
            ChromaFormat::Monochrome => 1,
            _ => 3,
        }
    }

    /// Horizontal and vertical chroma subsampling factors.
    pub fn subsampling(self) -> (usize, usize) {
        match self {
            ChromaFormat::Yuv420 => (2, 2),
            ChromaFormat::Yuv422 => (2, 1),
            ChromaFormat::Monochrome | ChromaFormat::Yuv444 => (1, 1),
        }
    }
}

/// Colour description by the code points of ITU-T H.273 (CICP).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColorInfo {
    /// Colour primaries: 1 is BT.709, 9 is BT.2020, 2 is unspecified.
    pub primaries: u16,
    /// Transfer characteristics: 1 is BT.709, 16 is PQ, 18 is HLG.
    pub transfer: u16,
    /// Matrix coefficients: 1 is BT.709, 5 and 6 are BT.601, 9 is BT.2020.
    pub matrix: u16,
    /// Whether samples use the full value range.
    pub full_range: bool,
}

impl ColorInfo {
    pub(crate) const UNSPECIFIED: ColorInfo =
        ColorInfo { primaries: 2, transfer: 2, matrix: 2, full_range: false };
}

/// Colour volume of the display on which a video was mastered (SMPTE ST 2086).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MasteringDisplay {
    /// CIE 1931 x and y of the red, green and blue primary, in units of 0.00002.
    pub primaries: [(u16, u16); 3],
    /// x and y of the white point, in units of 0.00002.
    pub white_point: (u16, u16),
    /// Highest luminance in units of 0.0001 cd/m².
    pub max_luminance: u32,
    /// Lowest luminance in units of 0.0001 cd/m².
    pub min_luminance: u32,
}

/// Light levels of the content, in cd/m². 0 means unknown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContentLight {
    /// Brightest pixel of the video (MaxCLL).
    pub max_content: u16,
    /// Highest average of a frame (MaxFALL).
    pub max_average: u16,
}

/// HDR metadata from SEI messages.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Hdr {
    /// Display on which the video was mastered.
    pub mastering_display: Option<MasteringDisplay>,
    /// Light levels of the content.
    pub content_light: Option<ContentLight>,
    /// Transfer characteristics that a display should prefer to those in
    /// [`ColorInfo::transfer`]. Broadcasts mark HLG in this way, with 18.
    pub preferred_transfer: Option<u8>,
}

/// One plane of samples, stored without padding between rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plane {
    /// Samples per row.
    pub width: usize,
    /// Number of rows.
    pub height: usize,
    /// The samples, row by row.
    pub data: Vec<u16>,
}

impl Plane {
    pub(crate) fn new(width: usize, height: usize) -> Plane {
        Plane { width, height, data: vec![0; width * height] }
    }
}

/// Result of comparing a picture with its hash in the stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HashCheck {
    /// The stream has no hash, or [`Options::verify_hashes`] is off.
    None,
    /// The picture is what the encoder intended.
    Match,
    /// The picture differs.
    Mismatch,
}

/// How a picture relates to the frames of interlaced video.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Scan {
    /// A whole frame. The stream does not say that it is interlaced.
    Frame,
    /// A whole frame whose odd rows are shown first, counted from 1.
    TopFieldFirst,
    /// A whole frame whose even rows are shown first.
    BottomFieldFirst,
    /// Only the odd rows of a frame, so half of its height.
    TopField,
    /// Only the even rows of a frame.
    BottomField,
    /// The odd or the even rows of a frame; the stream does not say which.
    Field,
}

/// A decoded picture, cropped to its conformance window.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Frame {
    /// Width of the luma plane.
    pub width: usize,
    /// Height of the luma plane.
    pub height: usize,
    /// Layout of the chroma planes.
    pub chroma: ChromaFormat,
    /// Bits per luma sample.
    pub bit_depth_luma: u32,
    /// Bits per chroma sample.
    pub bit_depth_chroma: u32,
    /// Y, then Cb and Cr unless the picture is monochrome.
    pub planes: Vec<Plane>,
    /// Picture order count: the position in output order, counted from the
    /// last key frame that restarts it.
    pub poc: i32,
    /// What [`Decoder::set_timestamp`] had set when the picture started.
    pub timestamp: Option<i64>,
    /// Whether this is a key frame, where decoding can start.
    pub key: bool,
    /// Parts of the picture, or of the pictures it was predicted from, were
    /// missing or damaged.
    pub damaged: bool,
    /// Comparison with the hash in the stream.
    pub hash: HashCheck,
    /// Colour description from the stream, if it has one.
    pub color: Option<ColorInfo>,
    /// HDR metadata, which apply from the key frame they come with up to the
    /// next one that starts anew.
    pub hdr: Hdr,
    /// HDR10+ metadata for this picture: the message of SMPTE ST 2094-40 as it
    /// stands in the stream, from the country code on.
    pub hdr10_plus: Option<Vec<u8>>,
    /// Dolby Vision metadata for this picture: the whole NAL unit (type 62) as
    /// it stands in the stream. [`Container::dolby_vision`] tells the profile.
    pub dolby_vision: Option<Vec<u8>>,
    /// Closed captions that come with this picture (CTA-708 and CTA-608), as
    /// groups of three bytes: `cc_data_pkt` in CTA-708. Captions are meant to
    /// be read in the order of presentation.
    pub captions: Vec<u8>,
    /// Position of 4:2:0 chroma samples (`chroma_sample_loc_type`, 0 to 5).
    pub chroma_location: u8,
    /// Width and height of a pixel relative to each other, if the stream has
    /// them. A player should give precedence to [`Container::pixel_aspect`].
    pub pixel_aspect: Option<(u32, u32)>,
    /// Whether the picture is a frame or a field.
    pub scan: Scan,
    /// Eye that the picture is for, if this is stereo video and the stream
    /// says so.
    pub eye: Option<Eye>,
    /// Number of the layer that the picture belongs to (`nuh_layer_id`). The
    /// main picture is that of the base layer, 0. Only if there is none for
    /// this time and [`Options::layers`] is on, another layer takes its place:
    /// scalable streams can change to another size that way.
    pub layer: u8,
    /// Pictures of other layers for the same time, if [`Options::layers`] is
    /// on. The layers of these frames are empty.
    pub layers: Vec<Layer>,
}

/// One of the two eyes in stereo video.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(missing_docs)]
pub enum Eye {
    Left,
    Right,
}

/// A picture that belongs to a [`Frame`], from another layer of the stream.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Layer {
    /// Number of the layer in the stream (`nuh_layer_id`), from 1 on.
    pub id: u8,
    /// What the picture is for.
    pub kind: LayerKind,
    /// Number of the camera position (`ViewId`), if there are several.
    pub view: u32,
    /// The picture. Its size and format can differ from the main picture.
    pub frame: Frame,
}

/// What the pictures of a layer are for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum LayerKind {
    /// Transparency, in the luma plane.
    Alpha(AlphaInfo),
    /// The same scene from another position, such as for the other eye.
    View,
    /// Distance from the camera, in the luma plane.
    Depth,
    /// A better version of the main picture.
    Enhancement,
    /// Something that H.265 does not define.
    Other,
}

/// How to use the samples of an alpha layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct AlphaInfo {
    /// Whether the main picture has already been multiplied by the alpha
    /// values, so that it is black where it is transparent.
    pub premultiplied: Option<bool>,
    /// Sample value that means transparent, normally 0.
    pub transparent: u32,
    /// Sample value that means opaque, normally the highest one.
    pub opaque: u32,
}
