//! CABAC arithmetic decoder and the context tables (H.265 9.3).

use crate::error::{Error, Result};

// Offsets of each syntax element's contexts in the context array.
pub(crate) const SAO_MERGE: usize = 0;
pub(crate) const SAO_TYPE: usize = 1;
pub(crate) const SPLIT_CU: usize = 2;
pub(crate) const TRANSQUANT_BYPASS: usize = 5;
pub(crate) const PART_MODE: usize = 6;
pub(crate) const PREV_INTRA_LUMA_PRED: usize = 7;
pub(crate) const INTRA_CHROMA_PRED_MODE: usize = 8;
pub(crate) const SPLIT_TRANSFORM: usize = 9;
pub(crate) const CBF_LUMA: usize = 12;
pub(crate) const CBF_CHROMA: usize = 14;
pub(crate) const CU_QP_DELTA_ABS: usize = 19;
pub(crate) const TRANSFORM_SKIP: usize = 21;
pub(crate) const LAST_X_PREFIX: usize = 23;
pub(crate) const LAST_Y_PREFIX: usize = 41;
pub(crate) const CODED_SUB_BLOCK: usize = 59;
pub(crate) const SIG_COEFF: usize = 63;
pub(crate) const GREATER1: usize = 105;
pub(crate) const GREATER2: usize = 129;
pub(crate) const CU_SKIP: usize = 135;
pub(crate) const PRED_MODE: usize = 138;
/// Contexts of the second and later bins of part_mode, inter pictures only.
pub(crate) const PART_MODE_INTER: usize = 139;
pub(crate) const RQT_ROOT_CBF: usize = 142;
pub(crate) const MERGE_FLAG: usize = 143;
pub(crate) const MERGE_IDX: usize = 144;
pub(crate) const INTER_PRED_IDC: usize = 145;
pub(crate) const REF_IDX: usize = 150;
pub(crate) const MVP_FLAG: usize = 152;
pub(crate) const MVD_GREATER0: usize = 153;
pub(crate) const MVD_GREATER1: usize = 154;
/// Contexts of sig_coeff_flag in blocks without transform.
pub(crate) const SIG_COEFF_SKIP: usize = 155;
pub(crate) const EXPLICIT_RDPCM: usize = 157;
pub(crate) const EXPLICIT_RDPCM_DIR: usize = 159;
pub(crate) const CU_CHROMA_QP_OFFSET: usize = 161;
pub(crate) const CU_CHROMA_QP_OFFSET_IDX: usize = 162;
pub(crate) const RES_SCALE_ABS: usize = 163;
pub(crate) const RES_SCALE_SIGN: usize = 171;
// Only for 3D-HEVC.
pub(crate) const SKIP_INTRA: usize = 173;
pub(crate) const NO_AREAS: usize = 174;
pub(crate) const AREAS_BY_TEXTURE: usize = 175;
pub(crate) const SKIP_INTRA_MODE: usize = 176;
pub(crate) const DEPTH_PARTITIONS: usize = 177;
pub(crate) const DC_ONLY: usize = 178;
pub(crate) const RESIDUAL_WEIGHT: usize = 179;
pub(crate) const ILLUMINATION: usize = 182;
pub(crate) const DEPTH_DC_PRESENT: usize = 183;
pub(crate) const DEPTH_DC_ABS: usize = 184;
pub(crate) const NUM_CONTEXTS: usize = 185;

/// Initial values for initType 0 (I slices), 1 and 2.
#[rustfmt::skip]
const INIT_VALUES: [[u8; NUM_CONTEXTS]; 3] = [[
    153,                               // sao_merge_left_flag, sao_merge_up_flag
    200,                               // sao_type_idx
    139, 141, 157,                     // split_cu_flag
    154,                               // cu_transquant_bypass_flag
    184,                               // part_mode
    184,                               // prev_intra_luma_pred_flag
    63,                                // intra_chroma_pred_mode
    153, 138, 138,                     // split_transform_flag
    111, 141,                          // cbf_luma
    94, 138, 182, 154, 154,            // cbf_cb, cbf_cr
    154, 154,                          // cu_qp_delta_abs
    139, 139,                          // transform_skip_flag
    // last_sig_coeff_x_prefix
    110, 110, 124, 125, 140, 153, 125, 127, 140, 109, 111, 143, 127, 111, 79, 108, 123, 63,
    // last_sig_coeff_y_prefix
    110, 110, 124, 125, 140, 153, 125, 127, 140, 109, 111, 143, 127, 111, 79, 108, 123, 63,
    91, 171, 134, 141,                 // coded_sub_block_flag
    // sig_coeff_flag, luma then chroma
    111, 111, 125, 110, 110, 94, 124, 108, 124, 107, 125, 141, 179, 153, 125, 107, 125, 141,
    179, 153, 125, 107, 125, 141, 179, 153, 125,
    140, 139, 182, 182, 152, 136, 152, 136, 153, 136, 139, 111, 136, 139, 111,
    // coeff_abs_level_greater1_flag, luma then chroma
    140, 92, 137, 138, 140, 152, 138, 139, 153, 74, 149, 92, 139, 107, 122, 152,
    140, 179, 166, 182, 140, 227, 122, 197,
    138, 153, 136, 167, 152, 152,      // coeff_abs_level_greater2_flag
    // Not used in I slices.
    154, 154, 154, 154, 154, 154, 154, 154, 154, 154, 154, 154, 154, 154, 154, 154, 154, 154,
    154, 154,
    141, 111,                          // sig_coeff_flag without transform, luma and chroma
    139, 139, 139, 139,                // explicit_rdpcm_flag, explicit_rdpcm_dir_flag
    154, 154,                          // cu_chroma_qp_offset_flag, cu_chroma_qp_offset_idx
    154, 154, 154, 154, 154, 154, 154, 154, // log2_res_scale_abs_plus1
    154, 154,                          // res_scale_sign_flag
    185, 155, 154, 137,                // skip_intra_flag, no_dim_flag, depth_intra_mode_idx_flag, skip_intra_mode_idx
    154, 154,                          // dbbp_flag, dc_only_flag
    162, 153, 162, 154,                // iv_res_pred_weight_idx, illu_comp_flag
    64, 154,                         // depth_dc_present_flag, depth_dc_abs
], [
    153,                               // sao_merge_left_flag, sao_merge_up_flag
    185,                               // sao_type_idx
    107, 139, 126,                     // split_cu_flag
    154,                               // cu_transquant_bypass_flag
    154,                               // part_mode, first bin
    154,                               // prev_intra_luma_pred_flag
    152,                               // intra_chroma_pred_mode
    124, 138, 94,                      // split_transform_flag
    153, 111,                          // cbf_luma
    149, 107, 167, 154, 154,           // cbf_cb, cbf_cr
    154, 154,                          // cu_qp_delta_abs
    139, 139,                          // transform_skip_flag
    // last_sig_coeff_x_prefix
    125, 110, 94, 110, 95, 79, 125, 111, 110, 78, 110, 111, 111, 95, 94, 108, 123, 108,
    // last_sig_coeff_y_prefix
    125, 110, 94, 110, 95, 79, 125, 111, 110, 78, 110, 111, 111, 95, 94, 108, 123, 108,
    121, 140, 61, 154,                 // coded_sub_block_flag
    // sig_coeff_flag, luma then chroma
    155, 154, 139, 153, 139, 123, 123, 63, 153, 166, 183, 140, 136, 153, 154, 166, 183, 140,
    136, 153, 154, 166, 183, 140, 136, 153, 154,
    170, 153, 123, 123, 107, 121, 107, 121, 167, 151, 183, 140, 151, 183, 140,
    // coeff_abs_level_greater1_flag, luma then chroma
    154, 196, 196, 167, 154, 152, 167, 182, 182, 134, 149, 136, 153, 121, 136, 137,
    169, 194, 166, 167, 154, 167, 137, 182,
    107, 167, 91, 122, 107, 167,       // coeff_abs_level_greater2_flag
    197, 185, 201,                     // cu_skip_flag
    149,                               // pred_mode_flag
    139, 154, 154,                     // part_mode, other bins
    79,                                // rqt_root_cbf
    110,                               // merge_flag
    122,                               // merge_idx
    95, 79, 63, 31, 31,                // inter_pred_idc
    153, 153,                          // ref_idx_l0, ref_idx_l1
    168,                               // mvp_l0_flag, mvp_l1_flag
    140, 198,                          // abs_mvd_greater0_flag, abs_mvd_greater1_flag
    140, 140,                          // sig_coeff_flag without transform, luma and chroma
    139, 139, 139, 139,                // explicit_rdpcm_flag, explicit_rdpcm_dir_flag
    154, 154,                          // cu_chroma_qp_offset_flag, cu_chroma_qp_offset_idx
    154, 154, 154, 154, 154, 154, 154, 154, // log2_res_scale_abs_plus1
    154, 154,                          // res_scale_sign_flag
    185, 141, 154, 137,                // skip_intra_flag, no_dim_flag, depth_intra_mode_idx_flag, skip_intra_mode_idx
    154, 154,                          // dbbp_flag, dc_only_flag
    162, 153, 162, 154,                // iv_res_pred_weight_idx, illu_comp_flag
    0, 154,                          // depth_dc_present_flag, depth_dc_abs
], [
    153,                               // sao_merge_left_flag, sao_merge_up_flag
    160,                               // sao_type_idx
    107, 139, 126,                     // split_cu_flag
    154,                               // cu_transquant_bypass_flag
    154,                               // part_mode, first bin
    183,                               // prev_intra_luma_pred_flag
    152,                               // intra_chroma_pred_mode
    224, 167, 122,                     // split_transform_flag
    153, 111,                          // cbf_luma
    149, 92, 167, 154, 154,            // cbf_cb, cbf_cr
    154, 154,                          // cu_qp_delta_abs
    139, 139,                          // transform_skip_flag
    // last_sig_coeff_x_prefix
    125, 110, 124, 110, 95, 94, 125, 111, 111, 79, 125, 126, 111, 111, 79, 108, 123, 93,
    // last_sig_coeff_y_prefix
    125, 110, 124, 110, 95, 94, 125, 111, 111, 79, 125, 126, 111, 111, 79, 108, 123, 93,
    121, 140, 61, 154,                 // coded_sub_block_flag
    // sig_coeff_flag, luma then chroma
    170, 154, 139, 153, 139, 123, 123, 63, 124, 166, 183, 140, 136, 153, 154, 166, 183, 140,
    136, 153, 154, 166, 183, 140, 136, 153, 154,
    170, 153, 138, 138, 122, 121, 122, 121, 167, 151, 183, 140, 151, 183, 140,
    // coeff_abs_level_greater1_flag, luma then chroma
    154, 196, 167, 167, 154, 152, 167, 182, 182, 134, 149, 136, 153, 121, 136, 122,
    169, 208, 166, 167, 154, 152, 167, 182,
    107, 167, 91, 107, 107, 167,       // coeff_abs_level_greater2_flag
    197, 185, 201,                     // cu_skip_flag
    134,                               // pred_mode_flag
    139, 154, 154,                     // part_mode, other bins
    79,                                // rqt_root_cbf
    154,                               // merge_flag
    137,                               // merge_idx
    95, 79, 63, 31, 31,                // inter_pred_idc
    153, 153,                          // ref_idx_l0, ref_idx_l1
    168,                               // mvp_l0_flag, mvp_l1_flag
    169, 198,                          // abs_mvd_greater0_flag, abs_mvd_greater1_flag
    140, 140,                          // sig_coeff_flag without transform, luma and chroma
    139, 139, 139, 139,                // explicit_rdpcm_flag, explicit_rdpcm_dir_flag
    154, 154,                          // cu_chroma_qp_offset_flag, cu_chroma_qp_offset_idx
    154, 154, 154, 154, 154, 154, 154, 154, // log2_res_scale_abs_plus1
    154, 154,                          // res_scale_sign_flag
    185, 154, 154, 137,                // skip_intra_flag, no_dim_flag, depth_intra_mode_idx_flag, skip_intra_mode_idx
    154, 154,                          // dbbp_flag, dc_only_flag
    162, 153, 162, 154,                // iv_res_pred_weight_idx, illu_comp_flag
    0, 154,                          // depth_dc_present_flag, depth_dc_abs
]];

#[rustfmt::skip]
const RANGE_LPS: [[u8; 4]; 64] = [
    [128, 176, 208, 240], [128, 167, 197, 227], [128, 158, 187, 216], [123, 150, 178, 205],
    [116, 142, 169, 195], [111, 135, 160, 185], [105, 128, 152, 175], [100, 122, 144, 166],
    [ 95, 116, 137, 158], [ 90, 110, 130, 150], [ 85, 104, 123, 142], [ 81,  99, 117, 135],
    [ 77,  94, 111, 128], [ 73,  89, 105, 122], [ 69,  85, 100, 116], [ 66,  80,  95, 110],
    [ 62,  76,  90, 104], [ 59,  72,  86,  99], [ 56,  69,  81,  94], [ 53,  65,  77,  89],
    [ 51,  62,  73,  85], [ 48,  59,  69,  80], [ 46,  56,  66,  76], [ 43,  53,  63,  72],
    [ 41,  50,  59,  69], [ 39,  48,  56,  65], [ 37,  45,  54,  62], [ 35,  43,  51,  59],
    [ 33,  41,  48,  56], [ 32,  39,  46,  53], [ 30,  37,  43,  50], [ 29,  35,  41,  48],
    [ 27,  33,  39,  45], [ 26,  31,  37,  43], [ 24,  30,  35,  41], [ 23,  28,  33,  39],
    [ 22,  27,  32,  37], [ 21,  26,  30,  35], [ 20,  24,  29,  33], [ 19,  23,  27,  31],
    [ 18,  22,  26,  30], [ 17,  21,  25,  28], [ 16,  20,  23,  27], [ 15,  19,  22,  25],
    [ 14,  18,  21,  24], [ 14,  17,  20,  23], [ 13,  16,  19,  22], [ 12,  15,  18,  21],
    [ 12,  14,  17,  20], [ 11,  14,  16,  19], [ 11,  13,  15,  18], [ 10,  12,  15,  17],
    [ 10,  12,  14,  16], [  9,  11,  13,  15], [  9,  11,  12,  14], [  8,  10,  12,  14],
    [  8,   9,  11,  13], [  7,   9,  11,  12], [  7,   9,  10,  12], [  7,   8,  10,  11],
    [  6,   8,   9,  11], [  6,   7,   9,  10], [  6,   7,   8,   9], [  2,   2,   2,   2],
];

#[rustfmt::skip]
const NEXT_STATE_LPS: [u8; 64] = [
     0,  0,  1,  2,  2,  4,  4,  5,  6,  7,  8,  9,  9, 11, 11, 12,
    13, 13, 15, 15, 16, 16, 18, 18, 19, 19, 21, 21, 22, 22, 23, 24,
    24, 25, 26, 26, 27, 27, 28, 29, 29, 30, 30, 30, 31, 32, 32, 33,
    33, 33, 34, 34, 35, 35, 35, 36, 36, 36, 37, 37, 37, 38, 38, 63,
];

/// Probability state of one context: pStateIdx in the upper bits, valMps in bit 0.
#[derive(Clone, Copy, Default)]
pub(crate) struct Context(u8);

#[cfg(test)]
impl Context {
    pub fn state(self) -> usize {
        (self.0 >> 1) as usize
    }

    pub fn most_probable(self) -> bool {
        self.0 & 1 == 1
    }

    pub fn range_lps(self, range: u32) -> u32 {
        RANGE_LPS[self.state()][(range >> 6 & 3) as usize] as u32
    }

    /// Adapts the state to a coded bin.
    pub fn update(&mut self, bin: bool) {
        if bin == self.most_probable() {
            self.0 += if self.state() < 62 { 2 } else { 0 };
        } else {
            let mps = self.most_probable() ^ (self.state() == 0);
            self.0 = NEXT_STATE_LPS[self.state()] << 1 | mps as u8;
        }
    }
}

/// Everything that adapts to the bins decoded so far.
#[derive(Clone, Copy)]
pub(crate) struct Contexts {
    bins: [Context; NUM_CONTEXTS],
    /// Statistics for the binarization of large coefficients (StatCoeff).
    pub levels: [u8; 4],
}

impl std::ops::Index<usize> for Contexts {
    type Output = Context;

    fn index(&self, i: usize) -> &Context {
        &self.bins[i]
    }
}

impl std::ops::IndexMut<usize> for Contexts {
    fn index_mut(&mut self, i: usize) -> &mut Context {
        &mut self.bins[i]
    }
}

/// Context initialization for a slice (9.3.2.2).
pub(crate) fn init_contexts(init_type: usize, slice_qp: i32) -> Contexts {
    let qp = slice_qp.clamp(0, 51);
    let bins = INIT_VALUES[init_type].map(|v| {
        let slope = (v >> 4) as i32 * 5 - 45;
        let offset = ((v & 15) as i32 * 8) - 16;
        let pre = (((slope * qp) >> 4) + offset).clamp(1, 126);
        let mps = pre > 63;
        let state = if mps { pre - 64 } else { 63 - pre };
        Context((state as u8) << 1 | mps as u8)
    });
    Contexts { bins, levels: [0; 4] }
}

/// Arithmetic decoding engine (9.3.4.3).
///
/// `value` is the offset register of the specification followed by
/// `lookahead` bits that have been fetched early.
pub(crate) struct Cabac<'a> {
    data: &'a [u8],
    pos: usize,
    range: u32,
    value: u64,
    lookahead: u32,
    /// Makes up the bins instead of decoding them, see `stress`.
    #[cfg(test)]
    pub generator: Option<Box<super::stress::Generator>>,
}

impl<'a> Cabac<'a> {
    /// Starts decoding at byte `pos` of `data`.
    pub fn new(data: &'a [u8], pos: usize) -> Self {
        let mut c = Cabac {
            data,
            pos,
            range: 510,
            value: 0,
            lookahead: 0,
            #[cfg(test)]
            generator: None,
        };
        c.restart(pos);
        c
    }

    fn restart(&mut self, pos: usize) {
        self.pos = pos;
        self.range = 510;
        self.value = (self.next_byte() << 8) | self.next_byte();
        self.lookahead = 7;
    }

    #[inline]
    fn next_byte(&mut self) -> u64 {
        let b = self.data.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        b as u64
    }

    #[inline]
    fn refill(&mut self) {
        if self.lookahead < 16 {
            while self.lookahead <= 40 {
                self.value = self.value << 8 | self.next_byte();
                self.lookahead += 8;
            }
        }
    }

    /// Fails once more bits have been consumed than the data holds.
    pub fn check(&self) -> Result<()> {
        #[cfg(test)]
        if self.generator.is_some() {
            return Ok(());
        }
        if self.pos - (self.lookahead / 8) as usize > self.data.len() {
            return Err(Error::Truncated);
        }
        Ok(())
    }

    #[inline]
    pub fn bin(&mut self, ctx: &mut Context) -> bool {
        #[cfg(test)]
        if let Some(g) = &mut self.generator {
            return g.bin(ctx);
        }
        self.refill();
        let state = ctx.0 >> 1;
        let mut bin = ctx.0 & 1;
        let lps = RANGE_LPS[(state & 63) as usize][(self.range >> 6 & 3) as usize] as u32;
        self.range -= lps;
        let scaled = (self.range as u64) << self.lookahead;
        if self.value < scaled {
            if state < 62 {
                ctx.0 += 2;
            }
            if self.range < 256 {
                self.range <<= 1;
                self.lookahead -= 1;
            }
        } else {
            self.value -= scaled;
            let shift = lps.leading_zeros() - 23;
            self.range = lps << shift;
            self.lookahead -= shift;
            let mps = if state == 0 { bin ^ 1 } else { bin };
            ctx.0 = NEXT_STATE_LPS[(state & 63) as usize] << 1 | mps;
            bin ^= 1;
        }
        bin != 0
    }

    #[inline]
    pub fn bypass(&mut self) -> bool {
        #[cfg(test)]
        if let Some(g) = &mut self.generator {
            return g.bypass();
        }
        self.refill();
        self.lookahead -= 1;
        let scaled = (self.range as u64) << self.lookahead;
        let bin = self.value >= scaled;
        if bin {
            self.value -= scaled;
        }
        bin
    }

    /// Reads `n` bypass bins as a fixed-length code (at most 32).
    pub fn bypass_bits(&mut self, n: u32) -> u32 {
        (0..n).fold(0, |v, _| v << 1 | self.bypass() as u32)
    }

    /// Prepares for bypass bins that can be read several at a time (9.3.4.3.6).
    pub fn align_bypass(&mut self) {
        #[cfg(test)]
        if let Some(g) = &mut self.generator {
            return g.align_bypass();
        }
        self.range = 256;
    }

    pub fn pcm_flag(&mut self) -> bool {
        #[cfg(test)]
        if let Some(g) = &mut self.generator {
            return g.pcm_flag();
        }
        self.terminate()
    }

    pub fn end_of_slice_segment(&mut self) -> bool {
        #[cfg(test)]
        if let Some(g) = &mut self.generator {
            return g.end_of_slice_segment();
        }
        self.terminate()
    }

    pub fn end_of_substream(&mut self) -> bool {
        #[cfg(test)]
        if let Some(g) = &mut self.generator {
            return g.terminate(true);
        }
        self.terminate()
    }

    fn terminate(&mut self) -> bool {
        self.refill();
        self.range -= 2;
        let scaled = (self.range as u64) << self.lookahead;
        if self.value >= scaled {
            return true;
        }
        if self.range < 256 {
            self.range <<= 1;
            self.lookahead -= 1;
        }
        false
    }

    /// Byte position after a terminating bin equal to 1 and its alignment.
    /// The last bit the engine has read by then is the alignment's one bit.
    fn aligned_pos(&self) -> usize {
        self.pos - (self.lookahead / 8) as usize
    }

    /// Restarts the engine at the next substream (9.3.2.5).
    pub fn next_substream(&mut self) {
        #[cfg(test)]
        if let Some(g) = &mut self.generator {
            return g.next_substream();
        }
        self.restart(self.aligned_pos());
    }

    /// Hands out `len` raw bytes that follow a terminating bin (PCM samples)
    /// and restarts the engine behind them.
    pub fn raw_bytes(&mut self, len: usize) -> Result<&'a [u8]> {
        #[cfg(test)]
        if let Some(g) = &mut self.generator {
            return Ok(g.raw_bytes(len));
        }
        let start = self.aligned_pos();
        let data = self.data;
        let end = start.checked_add(len).ok_or(Error::Truncated)?;
        let raw = data.get(start..end).ok_or(Error::Truncated)?;
        self.restart(end);
        Ok(raw)
    }
}
