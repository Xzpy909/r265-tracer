//! Sequence and picture parameter sets (H.265 7.3.2).

use crate::bits::BitReader;
use crate::depth::DepthTable;
use crate::error::{Error, Result};
use crate::interlayer::Conversions;
use crate::layers::{LayerInfo, RepFormat, Vps};
use crate::{ChromaFormat, ColorInfo};
use std::sync::Arc;

/// Scaling factors, one byte per coefficient in raster order.
pub(crate) struct ScalingList {
    /// Indexed by log2(size) - 2, then matrixId.
    factors: [[Vec<u8>; 6]; 4],
}

impl ScalingList {
    pub fn factors(&self, log2_size: u32, matrix_id: usize) -> &[u8] {
        &self.factors[log2_size as usize - 2][matrix_id]
    }
}

#[rustfmt::skip]
const DEFAULT_INTRA_8X8: [u8; 64] = [
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 16, 17, 16, 17, 18,
    17, 18, 18, 17, 18, 21, 19, 20, 21, 20, 19, 21, 24, 22, 22, 24,
    24, 22, 22, 24, 25, 25, 27, 30, 27, 25, 25, 29, 31, 35, 35, 31,
    29, 36, 41, 44, 41, 36, 47, 54, 54, 47, 65, 70, 65, 88, 88, 115,
];

#[rustfmt::skip]
const DEFAULT_INTER_8X8: [u8; 64] = [
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 17, 17, 17, 17, 18,
    18, 18, 18, 18, 18, 20, 20, 20, 20, 20, 20, 20, 24, 24, 24, 24,
    24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 28, 28, 28, 28, 28,
    28, 33, 33, 33, 33, 33, 41, 41, 41, 41, 54, 54, 54, 71, 71, 91,
];

/// Coefficient lists as transmitted, in up-right diagonal scan order.
#[derive(Clone, Copy)]
struct RawList {
    coef: [u8; 64],
    dc: u8,
}

fn default_list(size_id: usize, matrix_id: usize) -> RawList {
    let coef = match (size_id, matrix_id) {
        (0, _) => [16; 64],
        (_, 0..=2) => DEFAULT_INTRA_8X8,
        _ => DEFAULT_INTER_8X8,
    };
    RawList { coef, dc: 16 }
}

type RawLists = [[RawList; 6]; 4];

fn default_lists() -> RawLists {
    std::array::from_fn(|size| std::array::from_fn(|matrix| default_list(size, matrix)))
}

/// scaling_list_data() (7.3.4)
fn parse_scaling_lists(r: &mut BitReader) -> Result<RawLists> {
    let mut lists = default_lists();
    for (size_id, lists) in lists.iter_mut().enumerate() {
        let step = if size_id == 3 { 3 } else { 1 };
        for matrix_id in (0..6).step_by(step) {
            if !r.flag()? {
                // Copy from an earlier list, or take the default one.
                let delta = r.ue_max(matrix_id as u32, "scaling list reference")? as usize * step;
                if delta > matrix_id {
                    return Err(Error::Invalid("scaling list reference"));
                }
                if delta == 0 {
                    lists[matrix_id] = default_list(size_id, matrix_id);
                } else {
                    lists[matrix_id] = lists[matrix_id - delta];
                }
            } else {
                let mut next = 8i32;
                let mut list = RawList { coef: [0; 64], dc: 16 };
                if size_id > 1 {
                    next += r.se_range(-7, 247, "scaling list DC")?;
                    list.dc = next as u8;
                }
                let count = if size_id == 0 { 16 } else { 64 };
                for c in &mut list.coef[..count] {
                    let delta = r.se_range(-128, 127, "scaling list delta")?;
                    next = (next + delta + 256) % 256;
                    if next == 0 {
                        return Err(Error::Invalid("scaling list coefficient"));
                    }
                    *c = next as u8;
                }
                lists[matrix_id] = list;
            }
        }
    }
    // 32x32 chroma lists (4:4:4 only) are derived from the 16x16 ones (7.4.5).
    for matrix_id in [1, 2, 4, 5] {
        lists[3][matrix_id] = lists[2][matrix_id];
    }
    Ok(lists)
}

fn expand_scaling_lists(lists: &RawLists) -> ScalingList {
    let expand = |size_id: usize, matrix_id: usize| {
        let list = &lists[size_id][matrix_id];
        let size = 4usize << size_id;
        let list_log2 = if size_id == 0 { 2 } else { 3 };
        let ratio = size >> list_log2;
        let mut out = vec![0u8; size * size];
        for (n, (x, y)) in crate::residual::diagonal_scan(1 << list_log2).enumerate() {
            for row in 0..ratio {
                let start = (y * ratio + row) * size + x * ratio;
                out[start..start + ratio].fill(list.coef[n]);
            }
        }
        if size_id > 1 {
            out[0] = list.dc;
        }
        out
    };
    ScalingList {
        factors: std::array::from_fn(|size| std::array::from_fn(|matrix| expand(size, matrix))),
    }
}

/// Length of a fixed-length code for values below `count`.
pub(crate) fn index_bits(count: usize) -> u32 {
    count.next_power_of_two().trailing_zeros()
}

/// Largest supported number of bits per sample.
const MAX_BIT_DEPTH: u32 = 12;

#[derive(Clone, Copy)]
pub(crate) struct Pcm {
    pub bits_luma: u32,
    pub bits_chroma: u32,
    pub min_log2: u32,
    pub max_log2: u32,
    pub loop_filter_disabled: bool,
}

/// A picture in a short-term reference picture set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ShortTermRef {
    /// Picture order count relative to the current picture.
    pub delta_poc: i32,
    /// Whether the current picture itself refers to it, not only later ones.
    pub used: bool,
}

/// Short-term reference picture set.
#[derive(Clone, Default, Debug, PartialEq, Eq)]
pub(crate) struct RefPicSet {
    /// Pictures before the current one in output order, nearest first.
    pub before: Vec<ShortTermRef>,
    /// Pictures after the current one in output order, nearest first.
    pub after: Vec<ShortTermRef>,
}

/// Candidate for a long-term reference picture in the SPS.
#[derive(Clone, Copy)]
pub(crate) struct LongTermCandidate {
    pub poc_lsb: u32,
    pub used: bool,
}

/// Coding tools of 3D-HEVC (I.7.4.3.2.3), for either textures or depth maps.
/// In a slice header, only those that the slice can really use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ViewTools {
    /// Merge candidates from another view and from the disparity
    /// (iv_di_mc_enabled_flag).
    pub inter_view_merge: bool,
    /// Disparities are scaled by the distance of the views.
    pub scaled_disparity: bool,
    /// Size of the parts of a block that take motion from another view.
    pub motion_block_log2: u32,
    pub residual_prediction: bool,
    /// Disparity vectors are made more exact with the depth map.
    pub depth_refinement: bool,
    pub view_synthesis: bool,
    /// Blocks can be divided along edges of the depth map (DBBP).
    pub depth_partitions: bool,
    /// Depth maps can take over the motion of the texture.
    pub texture_merge: bool,
    pub texture_block_log2: u32,
    pub contours: bool,
    /// Wedgelets, and blocks with nothing but an offset.
    pub wedges: bool,
    /// Coding units follow those of the texture.
    pub texture_partitions: bool,
    pub inter_dc_only: bool,
    pub skip_intra: bool,
}

impl ViewTools {
    /// sps_3d_extension(): the tools for textures and for depth maps.
    fn parse(r: &mut BitReader, ctb_log2: u32) -> Result<[ViewTools; 2]> {
        let size = |r: &mut BitReader| Ok(r.ue_max(ctb_log2 - 3, "size of motion blocks")? + 3);
        let texture = ViewTools {
            inter_view_merge: r.flag()?,
            scaled_disparity: r.flag()?,
            motion_block_log2: size(r)?,
            residual_prediction: r.flag()?,
            depth_refinement: r.flag()?,
            view_synthesis: r.flag()?,
            depth_partitions: r.flag()?,
            ..ViewTools::default()
        };
        let depth = ViewTools {
            inter_view_merge: r.flag()?,
            scaled_disparity: r.flag()?,
            motion_block_log2: ctb_log2,
            texture_merge: r.flag()?,
            texture_block_log2: size(r)?,
            contours: r.flag()?,
            wedges: r.flag()?,
            texture_partitions: r.flag()?,
            inter_dc_only: r.flag()?,
            skip_intra: r.flag()?,
            ..ViewTools::default()
        };
        Ok([texture, depth])
    }
}

/// Coding tools of the range extensions that an SPS turns on (7.4.3.2.2).
#[derive(Clone, Copy, Default)]
pub(crate) struct SpsTools {
    pub transform_skip_rotation: bool,
    pub transform_skip_context: bool,
    pub implicit_rdpcm: bool,
    pub explicit_rdpcm: bool,
    pub extended_precision: bool,
    pub intra_smoothing_disabled: bool,
    pub high_precision_offsets: bool,
    pub persistent_rice: bool,
    pub bypass_alignment: bool,
}

impl SpsTools {
    fn parse(r: &mut BitReader) -> Result<SpsTools> {
        Ok(SpsTools {
            transform_skip_rotation: r.flag()?,
            transform_skip_context: r.flag()?,
            implicit_rdpcm: r.flag()?,
            explicit_rdpcm: r.flag()?,
            extended_precision: r.flag()?,
            intra_smoothing_disabled: r.flag()?,
            high_precision_offsets: r.flag()?,
            persistent_rice: r.flag()?,
            bypass_alignment: r.flag()?,
        })
    }
}

pub(crate) struct Sps {
    pub id: u32,
    pub max_sub_layers: u32,
    pub chroma: ChromaFormat,
    pub width: usize,
    pub height: usize,
    /// Conformance window as offsets from the left, right, top and bottom, in luma samples.
    pub window: [usize; 4],
    pub bit_depth_luma: u32,
    pub bit_depth_chroma: u32,
    pub poc_lsb_bits: u32,
    /// Limits of the decoded picture buffer for the highest sub-layer.
    pub max_dec_pic_buffering: u32,
    pub max_num_reorder: u32,
    pub max_latency: Option<u32>,
    pub min_cb_log2: u32,
    pub ctb_log2: u32,
    pub min_tb_log2: u32,
    pub max_tb_log2: u32,
    pub max_transform_depth_inter: u32,
    pub max_transform_depth_intra: u32,
    pub amp: bool,
    pub scaling: Option<Arc<ScalingList>>,
    /// The scaling lists are those of this other layer.
    pub scaling_layer: Option<u8>,
    pub sao: bool,
    pub pcm: Option<Pcm>,
    pub short_term_ref_sets: Vec<RefPicSet>,
    /// Long-term reference picture candidates if those are enabled.
    pub long_term_refs: Option<Vec<LongTermCandidate>>,
    pub temporal_mvp: bool,
    pub strong_intra_smoothing: bool,
    pub vui: Vui,
    pub tools: SpsTools,
    /// For textures and for depth maps, in 3D-HEVC.
    pub view_tools: Option<[ViewTools; 2]>,
}

/// Video usability information: how to show the pictures.
#[derive(Default)]
pub(crate) struct Vui {
    pub pixel_aspect: Option<(u32, u32)>,
    pub color: Option<ColorInfo>,
    /// chroma_sample_loc_type_top_field
    pub chroma_loc: u8,
    /// Each picture is a field.
    pub fields: bool,
    /// Picture timing SEI messages tell how fields make up the pictures.
    pub field_info: bool,
}

impl Sps {
    pub fn width_in_ctbs(&self) -> usize {
        self.width.div_ceil(1 << self.ctb_log2)
    }

    pub fn height_in_ctbs(&self) -> usize {
        self.height.div_ceil(1 << self.ctb_log2)
    }

    pub fn bit_depth(&self, c: usize) -> u32 {
        if c == 0 {
            self.bit_depth_luma
        } else {
            self.bit_depth_chroma
        }
    }

    /// Bits of a coefficient of component `c` without its sign.
    pub fn coefficient_bits(&self, c: usize) -> u32 {
        if self.tools.extended_precision {
            (self.bit_depth(c) + 6).max(15)
        } else {
            15
        }
    }

    /// Reads the id of a set that is not supported otherwise.
    pub fn peek_id(data: &[u8]) -> Result<u32> {
        Ok(Self::parse_start(&mut BitReader::new(data))?.1)
    }

    /// Reads the fields up to the id. Returns the sub-layer count and the id.
    fn parse_start(r: &mut BitReader) -> Result<(u32, u32)> {
        r.skip(4)?;
        let max_sub_layers = r.bits(3)? + 1;
        if max_sub_layers > 7 {
            return Err(Error::Invalid("sub-layer count"));
        }
        r.skip(1)?;
        parse_profile(r, true, max_sub_layers)?;
        Ok((max_sub_layers, r.ue_max(15, "SPS id")?))
    }

    /// Whether a set of a higher layer has the short form, which leaves much
    /// to the VPS (MultiLayerExtSpsFlag).
    fn is_short(data: &[u8]) -> bool {
        data.first().is_some_and(|byte| byte >> 1 & 7 == 7)
    }

    /// Like [`Sps::peek_id`] for a set of a higher layer.
    pub fn peek_layer_id(data: &[u8]) -> Result<u32> {
        if Self::is_short(data) {
            let r = &mut BitReader::new(data);
            r.skip(7)?;
            return r.ue_max(15, "SPS id");
        }
        Self::peek_id(data)
    }

    /// `data` is the unescaped NAL unit without its two header bytes.
    pub fn parse(data: &[u8]) -> Result<Sps> {
        Self::parse_layer(data, 0, None)
    }

    /// Reads a set for a layer. `nal_layer` is the layer that the NAL unit
    /// belongs to, which can be a lower one.
    pub fn parse_layer(
        data: &[u8],
        nal_layer: u8,
        layer: Option<(&Vps, &LayerInfo)>,
    ) -> Result<Sps> {
        let r = &mut BitReader::new(data);
        let short = nal_layer != 0 && Self::is_short(data);
        let (max_sub_layers, id) = if short {
            r.skip(7)?;
            (7, r.ue_max(15, "SPS id")?)
        } else {
            Self::parse_start(r)?
        };
        let higher = layer.is_some();
        // Layers that depend on others take the format from the VPS.
        let layer = layer.filter(|(_, layer)| short || !layer.references.is_empty());
        let mut format = layer.map(|(_, layer)| layer.rep_format);
        if short && r.flag()? {
            format = Some(r.bits(8)? as usize);
        }
        let own = if short { None } else { Some(parse_format(r)?) };
        let RepFormat { width, height, chroma, bit_depth_luma, bit_depth_chroma, window } =
            match (layer, format) {
                (Some((vps, _)), Some(index)) => vps.rep_formats.get(index).copied(),
                _ => own,
            }
            .ok_or(Error::Invalid("picture format"))?;
        if bit_depth_luma.max(bit_depth_chroma) > MAX_BIT_DEPTH {
            return Err(Error::Unsupported("more than 12 bits per sample"));
        }
        let poc_lsb_bits = r.ue_max(12, "POC length")? + 4;
        let mut max_dec_pic_buffering = 1;
        let mut max_num_reorder = 0;
        let mut max_latency = None;
        let limits = match short {
            true => 0,
            false if r.flag()? => max_sub_layers,
            false => 1,
        };
        for _ in 0..limits {
            max_dec_pic_buffering = r.ue_max(15, "picture buffer size")? + 1;
            max_num_reorder = r.ue_max(15, "reorder depth")?;
            // Too small a buffer is an error of the encoder, but a harmless one.
            max_dec_pic_buffering = max_dec_pic_buffering.max(max_num_reorder + 1);
            max_latency = r.ue()?.checked_sub(1).map(|n| n.saturating_add(max_num_reorder));
        }
        let min_cb_log2 = r.ue_max(3, "coding block size")? + 3;
        let ctb_log2 = min_cb_log2 + r.ue_max(3, "coding tree block size")?;
        let min_tb_log2 = r.ue_max(3, "transform block size")? + 2;
        let max_tb_log2 = min_tb_log2 + r.ue_max(3, "transform block size")?;
        if !(4..=6).contains(&ctb_log2) {
            return Err(Error::Invalid("coding tree block size"));
        }
        if min_tb_log2 >= min_cb_log2 || max_tb_log2 > ctb_log2.min(5) {
            return Err(Error::Invalid("transform block size"));
        }
        let min_cb = 1usize << min_cb_log2;
        if width == 0 || height == 0 || width % min_cb != 0 || height % min_cb != 0 {
            return Err(Error::Invalid("picture size"));
        }
        let max_depth = ctb_log2 - min_tb_log2;
        let max_transform_depth_inter = r.ue_max(max_depth, "transform hierarchy depth")?;
        let max_transform_depth_intra = r.ue_max(max_depth, "transform hierarchy depth")?;
        let mut scaling = None;
        let mut scaling_layer = None;
        if r.flag()? {
            if short && r.flag()? {
                scaling_layer = Some(r.bits(6)? as u8);
            } else {
                let lists = if r.flag()? { parse_scaling_lists(r)? } else { default_lists() };
                scaling = Some(Arc::new(expand_scaling_lists(&lists)));
            }
        }
        let amp = r.flag()?;
        let sao = r.flag()?;
        let pcm = if r.flag()? {
            let bits_luma = r.bits(4)? + 1;
            let bits_chroma = r.bits(4)? + 1;
            let min_log2 = r.ue_max(2, "PCM block size")? + 3;
            let max_log2 = min_log2 + r.ue_max(2, "PCM block size")?;
            if bits_luma > bit_depth_luma || bits_chroma > bit_depth_chroma {
                return Err(Error::Invalid("PCM bit depth"));
            }
            if min_log2 < min_cb_log2 || max_log2 > ctb_log2.min(5) {
                return Err(Error::Invalid("PCM block size"));
            }
            let loop_filter_disabled = r.flag()?;
            Some(Pcm { bits_luma, bits_chroma, min_log2, max_log2, loop_filter_disabled })
        } else {
            None
        };
        let mut short_term_ref_sets = Vec::new();
        for idx in 0..r.ue_max(64, "reference picture set count")? {
            let set = parse_ref_pic_set(r, idx, &short_term_ref_sets, false)?;
            short_term_ref_sets.push(set);
        }
        let mut long_term_refs = None;
        if r.flag()? {
            let count = r.ue_max(32, "long-term reference count")?;
            let candidate = |_| -> Result<_> {
                Ok(LongTermCandidate { poc_lsb: r.bits(poc_lsb_bits)?, used: r.flag()? })
            };
            long_term_refs = Some((0..count).map(candidate).collect::<Result<_>>()?);
        }
        let temporal_mvp = r.flag()?;
        let strong_intra_smoothing = r.flag()?;
        let vui = if r.flag()? { parse_vui(r, max_sub_layers)? } else { Vui::default() };
        let mut tools = SpsTools::default();
        let mut view_tools = None;
        if r.flag()? {
            let range_extension = r.flag()?;
            let other_extensions = r.bits(7)?;
            if range_extension {
                tools = SpsTools::parse(r)?;
            }
            // Bit 4 is the screen content extension; it changes the CU syntax.
            // No profile has it in higher layers, where the bit is reserved.
            if !higher && other_extensions & 0b001_0000 != 0 {
                return Err(Error::Unsupported("screen content coding"));
            }
            if higher {
                if other_extensions & 0b100_0000 != 0 {
                    // How far vectors between views can point up and down.
                    r.skip(1)?;
                }
                if other_extensions & 0b010_0000 != 0 {
                    view_tools = Some(ViewTools::parse(r, ctb_log2)?);
                }
            }
        }
        Ok(Sps {
            id,
            max_sub_layers,
            chroma,
            width,
            height,
            window,
            bit_depth_luma,
            bit_depth_chroma,
            poc_lsb_bits,
            max_dec_pic_buffering,
            max_num_reorder,
            max_latency,
            min_cb_log2,
            ctb_log2,
            min_tb_log2,
            max_tb_log2,
            max_transform_depth_inter,
            max_transform_depth_intra,
            amp,
            scaling,
            scaling_layer,
            sao,
            pcm,
            short_term_ref_sets,
            long_term_refs,
            temporal_mvp,
            strong_intra_smoothing,
            vui,
            tools,
            view_tools,
        })
    }
}

/// Reads the size and the sample format of the pictures in an SPS.
fn parse_format(r: &mut BitReader) -> Result<RepFormat> {
    let chroma = match r.ue()? {
        0 => ChromaFormat::Monochrome,
        1 => ChromaFormat::Yuv420,
        2 => ChromaFormat::Yuv422,
        3 if r.flag()? => return Err(Error::Unsupported("separate colour planes")),
        3 => ChromaFormat::Yuv444,
        _ => return Err(Error::Invalid("chroma format")),
    };
    let width = r.ue_max(1 << 16, "picture width")? as usize;
    let height = r.ue_max(1 << 16, "picture height")? as usize;
    let window = if r.flag()? { parse_window(r, chroma, width, height)? } else { [0; 4] };
    let bit_depth_luma = r.ue_max(8, "luma bit depth")? + 8;
    let bit_depth_chroma = r.ue_max(8, "chroma bit depth")? + 8;
    Ok(RepFormat { width, height, chroma, bit_depth_luma, bit_depth_chroma, window })
}

/// Reads a conformance window, in luma samples.
pub(crate) fn parse_window(
    r: &mut BitReader,
    chroma: ChromaFormat,
    width: usize,
    height: usize,
) -> Result<[usize; 4]> {
    let mut window = [0; 4];
    let (sx, sy) = chroma.subsampling();
    for (offset, unit) in window.iter_mut().zip([sx, sx, sy, sy]) {
        *offset = r.ue_max(1 << 16, "conformance window")? as usize * unit;
    }
    if window[0] + window[1] >= width || window[2] + window[3] >= height {
        return Err(Error::Invalid("conformance window"));
    }
    Ok(window)
}

/// profile_tier_level(profile_present, max_sub_layers - 1). Returns true for
/// the profile of 3D-HEVC, the only one that makes a difference.
pub(crate) fn parse_profile(
    r: &mut BitReader,
    profile_present: bool,
    max_sub_layers: u32,
) -> Result<bool> {
    let mut views_with_depth = false;
    if profile_present {
        let profile = r.bits(8)? & 31;
        let compatible = r.bits(32)?;
        views_with_depth = profile == 8 || compatible >> (31 - 8) & 1 != 0;
        r.skip(48)?;
    }
    r.skip(8)?;
    let mut present = [(false, false); 8];
    let count = max_sub_layers as usize - 1;
    for p in &mut present[..count] {
        *p = (r.flag()?, r.flag()?);
    }
    if count > 0 {
        r.skip(2 * (8 - count))?;
    }
    for &(profile, level) in &present[..count] {
        r.skip(if profile { 88 } else { 0 } + if level { 8 } else { 0 })?;
    }
    Ok(views_with_depth)
}

/// st_ref_pic_set() (7.3.7). `sets` are the sets of the SPS that precede `idx`.
pub(crate) fn parse_ref_pic_set(
    r: &mut BitReader,
    idx: u32,
    sets: &[RefPicSet],
    in_slice: bool,
) -> Result<RefPicSet> {
    if idx != 0 && r.flag()? {
        let delta = if in_slice { r.ue_max(idx - 1, "reference picture set")? + 1 } else { 1 };
        let negative = r.flag()?;
        let shift = r.ue_max(0x7fff, "reference picture set")? as i32 + 1;
        let shift = if negative { -shift } else { shift };
        // The pictures of the other set and the picture it belongs to, all
        // moved by `shift`, as far as the flags select them.
        let other = &sets[(idx - delta) as usize];
        let own = ShortTermRef { delta_poc: 0, used: false };
        let mut set = RefPicSet::default();
        for picture in other.before.iter().chain(&other.after).chain([&own]) {
            let used = r.flag()?;
            if used || r.flag()? {
                let delta_poc = picture.delta_poc + shift;
                match delta_poc.signum() {
                    -1 => set.before.push(ShortTermRef { delta_poc, used }),
                    1 => set.after.push(ShortTermRef { delta_poc, used }),
                    _ => {}
                }
            }
        }
        set.before.sort_by_key(|p| -p.delta_poc);
        set.after.sort_by_key(|p| p.delta_poc);
        if set.before.len() + set.after.len() > 16 {
            return Err(Error::Invalid("reference picture set"));
        }
        return Ok(set);
    }
    let negative = r.ue_max(16, "reference picture set")?;
    let positive = r.ue_max(16, "reference picture set")?;
    if negative + positive > 16 {
        return Err(Error::Invalid("reference picture set"));
    }
    let mut list = |count: u32, sign: i32| -> Result<Vec<ShortTermRef>> {
        let mut distance = 0;
        let picture = |_| {
            distance += r.ue_max(0x7fff, "reference picture set")? as i32 + 1;
            Ok(ShortTermRef { delta_poc: sign * distance, used: r.flag()? })
        };
        (0..count).map(picture).collect()
    };
    Ok(RefPicSet { before: list(negative, -1)?, after: list(positive, 1)? })
}

/// Pixel aspect ratios by aspect_ratio_idc, from 1 on (table E.1).
#[rustfmt::skip]
const PIXEL_ASPECTS: [(u32, u32); 16] = [
    (1, 1), (12, 11), (10, 11), (16, 11), (40, 33), (24, 11), (20, 11), (32, 11),
    (80, 33), (18, 11), (15, 11), (64, 33), (160, 99), (4, 3), (3, 2), (2, 1),
];

/// vui_parameters() (E.2.1)
fn parse_vui(r: &mut BitReader, max_sub_layers: u32) -> Result<Vui> {
    let mut vui = Vui::default();
    if r.flag()? {
        vui.pixel_aspect = match r.bits(8)? {
            0 => None,
            255 => Some((r.bits(16)?, r.bits(16)?)).filter(|&(x, y)| x != 0 && y != 0),
            index => PIXEL_ASPECTS.get(index as usize - 1).copied(),
        };
    }
    if r.flag()? {
        r.skip(1)?;
    }
    if r.flag()? {
        r.skip(3)?;
        let mut info = ColorInfo { full_range: r.flag()?, ..ColorInfo::UNSPECIFIED };
        if r.flag()? {
            info.primaries = r.bits(8)? as u16;
            info.transfer = r.bits(8)? as u16;
            info.matrix = r.bits(8)? as u16;
        }
        vui.color = Some(info);
    }
    if r.flag()? {
        vui.chroma_loc = r.ue_max(5, "chroma sample location")? as u8;
        r.ue_max(5, "chroma sample location")?;
    }
    r.skip(1)?;
    vui.fields = r.flag()?;
    vui.field_info = r.flag()?;
    if r.flag()? {
        for _ in 0..4 {
            r.ue()?;
        }
    }
    if r.flag()? {
        r.skip(64)?;
        if r.flag()? {
            r.ue()?;
        }
        if r.flag()? {
            skip_hrd(r, true, &mut HrdFlags::default(), max_sub_layers)?;
        }
    }
    if r.flag()? {
        r.skip(3)?;
        for _ in 0..5 {
            r.ue()?;
        }
    }
    Ok(vui)
}

/// Parts of hrd_parameters() that several of them can share.
#[derive(Clone, Copy, Default)]
pub(crate) struct HrdFlags {
    nal: bool,
    vcl: bool,
    sub_pic: bool,
}

/// hrd_parameters(common, max_sub_layers - 1) (E.2.2). Without `common`, the
/// flags of the previous one apply.
pub(crate) fn skip_hrd(
    r: &mut BitReader,
    common: bool,
    flags: &mut HrdFlags,
    max_sub_layers: u32,
) -> Result<()> {
    if common {
        *flags = HrdFlags { nal: r.flag()?, vcl: r.flag()?, sub_pic: false };
        if flags.nal || flags.vcl {
            flags.sub_pic = r.flag()?;
            if flags.sub_pic {
                r.skip(19)?;
            }
            r.skip(8)?;
            if flags.sub_pic {
                r.skip(4)?;
            }
            r.skip(15)?;
        }
    }
    let HrdFlags { nal, vcl, sub_pic } = *flags;
    for _ in 0..max_sub_layers {
        let fixed_general = r.flag()?;
        let fixed_in_cvs = fixed_general || r.flag()?;
        let mut low_delay = false;
        if fixed_in_cvs {
            r.ue()?;
        } else {
            low_delay = r.flag()?;
        }
        let cpb_count = if low_delay { 1 } else { r.ue_max(31, "HRD CPB count")? + 1 };
        for _ in 0..(nal as u32 + vcl as u32) * cpb_count {
            for _ in 0..if sub_pic { 4 } else { 2 } {
                r.ue()?;
            }
            r.skip(1)?;
        }
    }
    Ok(())
}

pub(crate) enum TileSpacing {
    Uniform,
    /// Sizes in CTBs of all but the last column and row.
    Explicit(Vec<usize>, Vec<usize>),
}

pub(crate) struct Tiles {
    columns: usize,
    rows: usize,
    spacing: TileSpacing,
}

/// QP offsets for chroma that coding units can choose from.
pub(crate) struct ChromaQpOffsets {
    /// diff_cu_chroma_qp_offset_depth
    pub depth: u32,
    /// Offsets for Cb and Cr.
    pub list: Vec<[i32; 2]>,
}

/// Coding tools of the range extensions that a PPS turns on (7.4.3.3.2).
pub(crate) struct PpsTools {
    /// Largest blocks whose transform can be skipped.
    pub transform_skip_log2: u32,
    pub cross_component: bool,
    pub chroma_qp_offsets: Option<ChromaQpOffsets>,
    /// Shift of the SAO offsets for luma and for chroma.
    pub sao_shift: [u32; 2],
}

impl PpsTools {
    fn parse(r: &mut BitReader, transform_skip: bool) -> Result<PpsTools> {
        let mut transform_skip_log2 = 2;
        if transform_skip {
            transform_skip_log2 += r.ue_max(3, "transform skip size")?;
        }
        let cross_component = r.flag()?;
        let chroma_qp_offsets = if r.flag()? {
            let depth = r.ue_max(3, "chroma QP offset depth")?;
            let count = r.ue_max(5, "chroma QP offset count")? + 1;
            let mut offset = || r.se_range(-12, 12, "chroma QP offset");
            let list = (0..count).map(|_| Ok([offset()?, offset()?])).collect::<Result<_>>()?;
            Some(ChromaQpOffsets { depth, list })
        } else {
            None
        };
        let mut shift = || r.ue_max(MAX_BIT_DEPTH - 10, "SAO offset scale");
        let sao_shift = [shift()?, shift()?];
        Ok(PpsTools { transform_skip_log2, cross_component, chroma_qp_offsets, sao_shift })
    }
}

/// pps_multilayer_extension() (F.7.3.2.3.4)
#[derive(Default)]
struct PpsLayers {
    poc_reset_info: bool,
    scaling_layer: Option<u8>,
    conversions: Conversions,
}

impl PpsLayers {
    fn parse(r: &mut BitReader) -> Result<PpsLayers> {
        let poc_reset_info = r.flag()?;
        let scaling_layer = if r.flag()? { Some(r.bits(6)? as u8) } else { None };
        let conversions = Conversions::parse(r)?;
        Ok(PpsLayers { poc_reset_info, scaling_layer, conversions })
    }
}

pub(crate) struct Pps {
    pub id: u32,
    pub sps_id: u32,
    pub dependent_slices: bool,
    pub output_flag_present: bool,
    pub extra_slice_header_bits: u32,
    pub sign_data_hiding: bool,
    pub cabac_init_present: bool,
    /// Default number of entries in the two reference picture lists.
    pub num_ref_idx: [usize; 2],
    pub constrained_intra_pred: bool,
    pub weighted_pred: bool,
    pub weighted_bipred: bool,
    pub lists_modification: bool,
    pub parallel_merge_log2: u32,
    pub init_qp: i32,
    pub transform_skip: bool,
    /// diff_cu_qp_delta_depth if QP changes within a slice are enabled.
    pub cu_qp_delta_depth: Option<u32>,
    pub cb_qp_offset: i32,
    pub cr_qp_offset: i32,
    pub slice_chroma_qp_offsets: bool,
    pub transquant_bypass: bool,
    pub tiles: Option<Tiles>,
    pub wavefront: bool,
    pub loop_filter_across_tiles: bool,
    pub loop_filter_across_slices: bool,
    pub deblocking_override: bool,
    pub deblocking_disabled: bool,
    pub beta_offset: i32,
    pub tc_offset: i32,
    pub scaling: Option<Arc<ScalingList>>,
    /// The scaling lists are those of this other layer.
    pub scaling_layer: Option<u8>,
    /// Slice headers can reset the POC.
    pub poc_reset_info: bool,
    /// Lower layers need to be converted before they can be referred to.
    pub conversions: Conversions,
    /// For each depth layer, in the order of nuh_layer_id.
    pub depth_tables: Vec<Option<Arc<DepthTable>>>,
    pub slice_header_extension: bool,
    pub tools: PpsTools,
}

impl Pps {
    /// Reads the id of a set that is not supported otherwise.
    pub fn peek_id(data: &[u8]) -> Result<u32> {
        BitReader::new(data).ue_max(63, "PPS id")
    }

    /// `data` is the unescaped NAL unit without its two header bytes.
    pub fn parse(data: &[u8]) -> Result<Pps> {
        Self::parse_layer(data, 0)
    }

    /// Reads a set for a picture of a layer.
    pub fn parse_layer(data: &[u8], layer: u8) -> Result<Pps> {
        let r = &mut BitReader::new(data);
        let id = r.ue_max(63, "PPS id")?;
        let sps_id = r.ue_max(15, "SPS id")?;
        let dependent_slices = r.flag()?;
        let output_flag_present = r.flag()?;
        let extra_slice_header_bits = r.bits(3)?;
        let sign_data_hiding = r.flag()?;
        let cabac_init_present = r.flag()?;
        let mut count = || Ok(r.ue_max(14, "reference picture count")? as usize + 1);
        let num_ref_idx = [count()?, count()?];
        let init_qp = 26 + r.se_range(-50, 25, "initial QP")?;
        let constrained_intra_pred = r.flag()?;
        let transform_skip = r.flag()?;
        let cu_qp_delta_depth = if r.flag()? { Some(r.ue_max(3, "QP delta depth")?) } else { None };
        let cb_qp_offset = r.se_range(-12, 12, "chroma QP offset")?;
        let cr_qp_offset = r.se_range(-12, 12, "chroma QP offset")?;
        let slice_chroma_qp_offsets = r.flag()?;
        let weighted_pred = r.flag()?;
        let weighted_bipred = r.flag()?;
        let transquant_bypass = r.flag()?;
        let tiles_enabled = r.flag()?;
        let wavefront = r.flag()?;
        let mut tiles = None;
        let mut loop_filter_across_tiles = true;
        if tiles_enabled {
            let columns = r.ue_max(1 << 12, "tile columns")? as usize + 1;
            let rows = r.ue_max(1 << 12, "tile rows")? as usize + 1;
            let spacing = if r.flag()? {
                TileSpacing::Uniform
            } else {
                let mut sizes = |count: usize| -> Result<Vec<usize>> {
                    (1..count).map(|_| Ok(r.ue_max(1 << 12, "tile size")? as usize + 1)).collect()
                };
                TileSpacing::Explicit(sizes(columns)?, sizes(rows)?)
            };
            loop_filter_across_tiles = r.flag()?;
            tiles = Some(Tiles { columns, rows, spacing });
        }
        let loop_filter_across_slices = r.flag()?;
        let mut deblocking_override = false;
        let mut deblocking_disabled = false;
        let mut beta_offset = 0;
        let mut tc_offset = 0;
        if r.flag()? {
            deblocking_override = r.flag()?;
            deblocking_disabled = r.flag()?;
            if !deblocking_disabled {
                beta_offset = 2 * r.se_range(-6, 6, "deblocking offset")?;
                tc_offset = 2 * r.se_range(-6, 6, "deblocking offset")?;
            }
        }
        let scaling = if r.flag()? {
            Some(Arc::new(expand_scaling_lists(&parse_scaling_lists(r)?)))
        } else {
            None
        };
        let lists_modification = r.flag()?;
        let parallel_merge_log2 = r.ue_max(4, "parallel merge level")? + 2;
        let slice_header_extension = r.flag()?;
        let mut tools = PpsTools {
            transform_skip_log2: 2,
            cross_component: false,
            chroma_qp_offsets: None,
            sao_shift: [0; 2],
        };
        let mut layers = PpsLayers::default();
        let mut depth_tables = Vec::new();
        if r.flag()? {
            let range_extension = r.flag()?;
            let other_extensions = r.bits(7)?;
            if range_extension {
                tools = PpsTools::parse(r, transform_skip)?;
            }
            if other_extensions & 0b100_0000 != 0 {
                // Without higher layers, it does not matter if this is damaged.
                layers = PpsLayers::parse(r).unwrap_or_default();
            }
            if layer != 0 && other_extensions & 0b010_0000 != 0 {
                depth_tables = DepthTable::parse(r)?;
            }
            if layer == 0 && other_extensions & 0b001_0000 != 0 {
                return Err(Error::Unsupported("screen content coding"));
            }
        }
        Ok(Pps {
            id,
            sps_id,
            dependent_slices,
            output_flag_present,
            extra_slice_header_bits,
            sign_data_hiding,
            cabac_init_present,
            num_ref_idx,
            constrained_intra_pred,
            weighted_pred,
            weighted_bipred,
            lists_modification,
            parallel_merge_log2,
            init_qp,
            transform_skip,
            cu_qp_delta_depth,
            cb_qp_offset,
            cr_qp_offset,
            slice_chroma_qp_offsets,
            transquant_bypass,
            tiles,
            wavefront,
            loop_filter_across_tiles,
            loop_filter_across_slices,
            deblocking_override,
            deblocking_disabled,
            beta_offset,
            tc_offset,
            scaling,
            scaling_layer: layers.scaling_layer,
            poc_reset_info: layers.poc_reset_info,
            conversions: layers.conversions,
            depth_tables,
            slice_header_extension,
            tools,
        })
    }
}

/// Order of the CTBs in a picture (6.5.1).
pub(crate) struct CtbLayout {
    /// Raster scan address for each address in decoding order.
    pub ts_to_rs: Vec<u32>,
    pub rs_to_ts: Vec<u32>,
    /// Tile of each CTB, by raster scan address.
    pub tile_id: Vec<u16>,
    /// Whether each CTB column is the first one of a tile.
    pub starts_tile_column: Vec<bool>,
}

impl CtbLayout {
    pub fn new(sps: &Sps, pps: &Pps) -> Result<CtbLayout> {
        let (width, height) = (sps.width_in_ctbs(), sps.height_in_ctbs());
        let (columns, rows) = match &pps.tiles {
            None => (vec![0, width], vec![0, height]),
            Some(t) => {
                if t.columns > width || t.rows > height || t.columns * t.rows > 1 << 16 {
                    return Err(Error::Invalid("tile count"));
                }
                match &t.spacing {
                    TileSpacing::Uniform => (
                        (0..=t.columns).map(|i| i * width / t.columns).collect(),
                        (0..=t.rows).map(|i| i * height / t.rows).collect(),
                    ),
                    TileSpacing::Explicit(w, h) => (bounds(w, width)?, bounds(h, height)?),
                }
            }
        };
        let mut layout = CtbLayout {
            ts_to_rs: Vec::with_capacity(width * height),
            rs_to_ts: vec![0; width * height],
            tile_id: vec![0; width * height],
            starts_tile_column: vec![false; width],
        };
        for &c in &columns[..columns.len() - 1] {
            layout.starts_tile_column[c] = true;
        }
        let mut tile = 0;
        for row in rows.windows(2) {
            for column in columns.windows(2) {
                for y in row[0]..row[1] {
                    for x in column[0]..column[1] {
                        let rs = y * width + x;
                        layout.rs_to_ts[rs] = layout.ts_to_rs.len() as u32;
                        layout.ts_to_rs.push(rs as u32);
                        layout.tile_id[rs] = tile as u16;
                    }
                }
                tile += 1;
            }
        }
        Ok(layout)
    }
}

fn bounds(sizes: &[usize], total: usize) -> Result<Vec<usize>> {
    let mut out = vec![0];
    let mut pos = 0;
    for size in sizes {
        pos += size;
        out.push(pos);
    }
    if pos >= total {
        return Err(Error::Invalid("tile sizes"));
    }
    out.push(total);
    Ok(out)
}
