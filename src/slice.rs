//! Slice segment headers (H.265 7.3.6).

use crate::bits::BitReader;
use crate::error::{Error, Result};
use crate::layers::{DisparityModel, LayerInfo, Vps};
use crate::params::{
    index_bits, parse_ref_pic_set, LongTermCandidate, Pps, RefPicSet, Sps, ViewTools,
};
use std::sync::Arc;

/// Largest number of entries in a reference picture list.
pub(crate) const MAX_REFS: usize = 16;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum SliceType {
    B,
    P,
    I,
}

/// A long-term reference picture as signalled in a slice header.
#[derive(Clone, Copy)]
pub(crate) struct LongTermRef {
    pub poc_lsb: u32,
    pub used: bool,
    /// Whether the upper bits of the POC are signalled, by `msb_cycle`.
    pub msb_present: bool,
    /// DeltaPocMsbCycleLt
    pub msb_cycle: u32,
}

/// Weights of explicit weighted prediction (7.4.7.3).
#[derive(Clone)]
pub(crate) struct Weights {
    /// log2 of the denominator for luma and for chroma.
    pub denominator: [u32; 2],
    /// Weight and offset by list, reference index and component.
    pub entries: [[[(i32, i32); 3]; MAX_REFS]; 2],
}

/// What a slice needs to know about its reference pictures besides samples.
#[derive(Clone, Copy, Default)]
pub(crate) struct RefInfo {
    pub poc: i32,
    pub long_term: bool,
    /// Layer that the picture belongs to.
    pub layer: u8,
    /// ViewIdx, only in 3D-HEVC streams.
    pub view: u8,
}

/// Prediction between views and between textures and depth maps in 3D-HEVC.
#[derive(Default)]
pub(crate) struct ViewHeader {
    /// Those that the slice really uses.
    pub tools: ViewTools,
    /// The slice belongs to a depth map.
    pub depth: bool,
    /// ViewIdx
    pub view: u32,
    /// Blocks have disparity vectors (DisparityDerivationFlag).
    pub disparity: bool,
    /// Coding units can compensate for different brightness.
    pub illumination: bool,
    /// But not if they use the first merge candidate.
    pub no_illumination_in_first: bool,
    /// By ViewIdx of the other view.
    pub models: Vec<(u32, DisparityModel)>,
}

/// What the header of a slice in a higher layer depends on.
pub(crate) struct LayerContext<'a> {
    pub vps: &'a Vps,
    pub layer: &'a LayerInfo,
    pub temporal_id: u32,
}

/// How a picture changes the counting of the POC (F.7.4.7.1).
#[derive(Clone, Copy, Default)]
pub(crate) struct PocReset {
    /// poc_reset_idc
    pub kind: u32,
    /// poc_reset_period_id
    pub period: Option<u32>,
    pub full: bool,
    pub lsb: u32,
    /// poc_msb_cycle_val
    pub msb_cycle: Option<u32>,
}

#[derive(Clone)]
pub(crate) struct SliceHeader {
    /// Address in raster scan of the first CTB of the slice segment.
    pub segment_addr: usize,
    pub dependent: bool,
    /// Address of the first CTB of the slice, which identifies the slice.
    pub slice_addr: usize,
    pub slice_type: SliceType,
    pub no_output_of_prior_pics: bool,
    pub pic_output: bool,
    pub poc_lsb: u32,
    pub short_term_refs: RefPicSet,
    pub long_term_refs: Vec<LongTermRef>,
    /// Layers whose pictures of the same time can be referred to.
    pub reference_layers: Vec<u8>,
    pub poc_reset: PocReset,
    /// No other picture refers to this one (discardable_flag).
    pub discardable: bool,
    pub temporal_mvp: bool,
    /// Number of entries in the two reference picture lists, 0 if unused.
    pub num_refs: [usize; 2],
    /// Explicit order of the entries.
    pub list_entries: [Option<Vec<u8>>; 2],
    pub mvd_l1_zero: bool,
    pub cabac_init: bool,
    pub collocated_list: usize,
    pub collocated_ref: usize,
    pub weights: Option<Box<Weights>>,
    pub max_merge_candidates: usize,
    /// The reference picture lists, filled in by the decoder.
    pub refs: [[RefInfo; MAX_REFS]; 2],
    /// No reference picture follows the current one in output order.
    pub no_backward_refs: bool,
    pub qp: i32,
    pub cb_qp_offset: i32,
    pub cr_qp_offset: i32,
    /// Coding units can choose further offsets from the list in the PPS.
    pub cu_chroma_qp_offsets: bool,
    pub sao_luma: bool,
    pub sao_chroma: bool,
    pub deblocking_disabled: bool,
    pub beta_offset: i32,
    pub tc_offset: i32,
    pub loop_filter_across_slices: bool,
    pub views: Option<Arc<ViewHeader>>,
    /// Where the slice data starts, as an offset into the unescaped payload.
    pub data_offset: usize,
}

/// Reads the leading fields that are needed to find the PPS.
pub(crate) fn peek_pps_id(nal_type: u8, data: &[u8]) -> Result<(bool, u32)> {
    let r = &mut BitReader::new(data);
    let first = r.flag()?;
    if (16..=23).contains(&nal_type) {
        r.skip(1)?;
    }
    Ok((first, r.ue_max(63, "PPS id")?))
}

fn parse_long_term_refs(
    r: &mut BitReader,
    sps: &Sps,
    candidates: &[LongTermCandidate],
) -> Result<Vec<LongTermRef>> {
    let from_sps =
        if candidates.is_empty() { 0 } else { r.ue_max(16, "long-term reference count")? };
    let explicit = r.ue_max(16, "long-term reference count")?;
    let mut refs: Vec<LongTermRef> = Vec::new();
    for i in 0..from_sps + explicit {
        let LongTermCandidate { poc_lsb, used } = if i < from_sps {
            let index = r.bits(index_bits(candidates.len()))? as usize;
            *candidates.get(index).ok_or(Error::Invalid("long-term reference"))?
        } else {
            LongTermCandidate { poc_lsb: r.bits(sps.poc_lsb_bits)?, used: r.flag()? }
        };
        let msb_present = r.flag()?;
        let mut cycle = if msb_present { r.ue()? } else { 0 };
        // Cycles are coded as differences within each of the two groups.
        if i != 0 && i != from_sps {
            cycle = cycle.wrapping_add(refs[i as usize - 1].msb_cycle);
        }
        refs.push(LongTermRef { poc_lsb, used, msb_present, msb_cycle: cycle });
    }
    Ok(refs)
}

/// pred_weight_table() (7.3.6.3)
fn parse_weights(r: &mut BitReader, sps: &Sps, num_refs: [usize; 2]) -> Result<Weights> {
    let has_chroma = sps.chroma.planes() > 1;
    let luma = r.ue_max(7, "weight denominator")?;
    let mut chroma = 0;
    if has_chroma {
        chroma = luma as i32 + r.se_range(-7, 7, "weight denominator")?;
        if !(0..=7).contains(&chroma) {
            return Err(Error::Invalid("weight denominator"));
        }
    }
    let denominator = [luma, chroma as u32];
    // Offsets count in steps of 8-bit samples or, with high precision, in
    // steps of actual ones.
    let precision = |bit_depth: u32| {
        if sps.tools.high_precision_offsets {
            (1i32 << (bit_depth - 1), 0)
        } else {
            (128, bit_depth - 8)
        }
    };
    let default = [(1 << luma, 0), (1 << chroma, 0), (1 << chroma, 0)];
    let mut weights = Weights { denominator, entries: [[default; MAX_REFS]; 2] };
    for (entries, &n) in weights.entries.iter_mut().zip(&num_refs) {
        let mut flags = [[false; 2]; MAX_REFS];
        for f in &mut flags[..n] {
            f[0] = r.flag()?;
        }
        if has_chroma {
            for f in &mut flags[..n] {
                f[1] = r.flag()?;
            }
        }
        for (entry, [luma_flag, chroma_flag]) in entries[..n].iter_mut().zip(flags) {
            if luma_flag {
                let weight = (1 << luma) + r.se_range(-128, 127, "weight")?;
                let (half, shift) = precision(sps.bit_depth_luma);
                let offset = r.se_range(-half, half - 1, "weighted prediction offset")?;
                entry[0] = (weight, offset << shift);
            }
            if chroma_flag {
                let (half, shift) = precision(sps.bit_depth_chroma);
                for e in &mut entry[1..] {
                    let weight = (1 << chroma) + r.se_range(-128, 127, "weight")?;
                    let delta =
                        r.se_range(-4 * half, 4 * half - 1, "weighted prediction offset")?;
                    let offset = half + delta - ((half * weight) >> chroma);
                    *e = (weight, offset.clamp(-half, half - 1) << shift);
                }
            }
        }
    }
    Ok(weights)
}

/// Reads which lower layers the picture refers to.
fn parse_reference_layers(r: &mut BitReader, context: &LayerContext) -> Result<Vec<u8>> {
    let LayerContext { vps, layer, temporal_id } = *context;
    let all: Vec<_> = vps.list_references(layer).collect();
    if all.is_empty() {
        return Ok(Vec::new());
    }
    let usable = all.iter().filter(|other| vps.is_usable(other, temporal_id));
    let usable: Vec<u8> = usable.map(|other| other.id).collect();
    if vps.default_references_active {
        return Ok(usable);
    }
    if !r.flag()? {
        return Ok(Vec::new());
    }
    let mut count = 1;
    if all.len() > 1 {
        let bits = index_bits(all.len());
        if !vps.one_active_reference {
            count += r.bits(bits)? as usize;
        }
        if count != all.len() {
            let mut layers = Vec::new();
            for _ in 0..count {
                let index = r.bits(bits)? as usize;
                layers.push(all.get(index).ok_or(Error::Invalid("reference layer"))?.id);
            }
            return Ok(layers);
        }
    }
    Ok(usable.into_iter().take(count).collect())
}

/// Reads the part of the slice header extension that concerns the POC.
fn parse_poc_reset(
    r: &mut BitReader,
    length: u32,
    nal_type: u8,
    sps: &Sps,
    pps: &Pps,
    context: &LayerContext,
) -> Result<PocReset> {
    let mut reset = PocReset::default();
    if length == 0 {
        return Ok(reset);
    }
    if pps.poc_reset_info {
        reset.kind = r.bits(2)?;
    }
    if reset.kind != 0 {
        reset.period = Some(r.bits(6)?);
    }
    if reset.kind == 3 {
        reset.full = r.flag()?;
        reset.lsb = r.bits(sps.poc_lsb_bits)?;
    }
    let key = (16..=18).contains(&nal_type) || nal_type == 21;
    let aligned = context.vps.poc_lsb_aligned;
    let required = key && (!aligned || context.layer.references.is_empty());
    if required || aligned && r.flag()? {
        reset.msb_cycle = Some(r.ue()?);
    }
    Ok(reset)
}

/// Finds out which 3D tools a slice uses (I.7.4.7.1).
fn parse_view_tools(
    r: &mut BitReader,
    nal_type: u8,
    slice_type: SliceType,
    tools: &[ViewTools; 2],
    context: &LayerContext,
    reference_layers: &[u8],
) -> Result<ViewHeader> {
    let LayerContext { vps, layer, temporal_id } = *context;
    let depth = layer.depth;
    let mut tools = tools[depth as usize];
    let view = layer.view_order;
    let mut models = Vec::new();
    if let Some(camera) = vps.cameras.as_ref().and_then(|cameras| cameras.view(view)) {
        models = camera.models.clone();
    }
    // The views whose texture or depth map this layer looks at.
    let own = [layer.id];
    let layers = if depth { &own } else { reference_layers };
    let others = layers.iter().filter_map(|&id| Some(vps.layer(id)?.view_order));
    let has_models = others.clone().all(|other| models.iter().any(|model| model.0 == other));
    let mut components = others.map(|other| vps.component(other, !depth));
    let available = components.all(|component| {
        let id = component.map(|component| component.id);
        let mut references = layer.references.iter();
        references.any(|other| Some(other.id) == id && vps.is_usable(other, temporal_id))
    });
    let between_components = if depth {
        tools.contours || tools.texture_partitions || tools.texture_merge
    } else {
        tools.view_synthesis || tools.depth_partitions || tools.depth_refinement
    };
    let components = available && between_components && r.flag()?;
    let has_references = vps.list_references(layer).next().is_some();
    let key = (16..=23).contains(&nal_type);
    tools.inter_view_merge &= has_references;
    tools.scaled_disparity &= view != 0;
    tools.residual_prediction &= has_references;
    tools.view_synthesis &= has_references && components && has_models;
    tools.depth_partitions &= components;
    tools.depth_refinement &= components && has_models;
    tools.texture_merge &= components;
    tools.contours &= components;
    tools.texture_partitions &= components && slice_type != SliceType::I && !key;
    let disparity = tools.inter_view_merge
        || tools.residual_prediction
        || tools.view_synthesis
        || tools.depth_partitions;
    Ok(ViewHeader { tools, depth, view, disparity, models, ..ViewHeader::default() })
}

impl SliceHeader {
    /// Which set of initial context values applies (9.3.2.2).
    pub fn init_type(&self) -> usize {
        match (self.slice_type, self.cabac_init) {
            (SliceType::I, _) => 0,
            (SliceType::P, false) | (SliceType::B, true) => 1,
            _ => 2,
        }
    }

    /// `previous` is the header of the preceding slice segment of the picture.
    pub fn parse(
        nal_type: u8,
        data: &[u8],
        sps: &Sps,
        pps: &Pps,
        previous: Option<&SliceHeader>,
        layer: Option<&LayerContext>,
    ) -> Result<SliceHeader> {
        let r = &mut BitReader::new(data);
        let first = r.flag()?;
        let no_output_of_prior_pics = (16..=23).contains(&nal_type) && r.flag()?;
        r.ue()?;
        let mut dependent = false;
        let mut segment_addr = 0;
        if !first {
            if pps.dependent_slices {
                dependent = r.flag()?;
            }
            let ctbs = sps.width_in_ctbs() * sps.height_in_ctbs();
            segment_addr = r.bits(index_bits(ctbs))? as usize;
            if segment_addr == 0 || segment_addr >= ctbs {
                return Err(Error::Invalid("slice address"));
            }
        }
        let mut header = if dependent {
            let previous = previous.ok_or(Error::Invalid("dependent slice without a slice"))?;
            SliceHeader { segment_addr, dependent, ..previous.clone() }
        } else {
            Self::parse_independent(r, nal_type, segment_addr, sps, pps, layer)?
        };
        if pps.tiles.is_some() || pps.wavefront {
            // Substreams follow each other without gaps, so sequential
            // decoding does not need the entry points.
            let count = r.ue_max(1 << 20, "entry point count")? as usize;
            if count > 0 {
                let bits = r.ue_max(31, "entry point size")? as usize + 1;
                r.skip(count * bits)?;
            }
        }
        if pps.slice_header_extension {
            let len = r.ue_max(256, "slice header extension")?;
            if let Some(context) = layer {
                let reset = parse_poc_reset(&mut r.clone(), len, nal_type, sps, pps, context);
                // The base layer has to work without it.
                header.poc_reset = match reset {
                    Err(_) if context.layer.id == 0 => PocReset::default(),
                    reset => reset?,
                };
            }
            r.skip(len as usize * 8)?;
        }
        header.no_output_of_prior_pics = no_output_of_prior_pics;
        header.data_offset = r.byte_alignment()?;
        Ok(header)
    }

    fn parse_independent(
        r: &mut BitReader,
        nal_type: u8,
        segment_addr: usize,
        sps: &Sps,
        pps: &Pps,
        layer: Option<&LayerContext>,
    ) -> Result<SliceHeader> {
        let mut extra = [false; 8];
        for extra in &mut extra[..pps.extra_slice_header_bits as usize] {
            *extra = r.flag()?;
        }
        let slice_type =
            [SliceType::B, SliceType::P, SliceType::I][r.ue_max(2, "slice type")? as usize];
        let pic_output = !pps.output_flag_present || r.flag()?;
        let mut poc_lsb = 0;
        let mut short_term_refs = RefPicSet::default();
        let mut long_term_refs = Vec::new();
        let mut temporal_mvp = false;
        let idr = nal_type == 19 || nal_type == 20;
        if !idr || layer.is_some_and(|l| l.layer.id != 0 && !l.layer.poc_lsb_not_present) {
            poc_lsb = r.bits(sps.poc_lsb_bits)?;
        }
        if !idr {
            let sets = &sps.short_term_ref_sets;
            if !r.flag()? {
                short_term_refs = parse_ref_pic_set(r, sets.len() as u32, sets, true)?;
            } else {
                let index = r.bits(index_bits(sets.len()))? as usize;
                short_term_refs =
                    sets.get(index).ok_or(Error::Invalid("reference picture set"))?.clone();
            }
            if let Some(candidates) = &sps.long_term_refs {
                long_term_refs = parse_long_term_refs(r, sps, candidates)?;
            }
            temporal_mvp = sps.temporal_mvp && r.flag()?;
        }
        let reference_layers =
            layer.map_or(Ok(Vec::new()), |layer| parse_reference_layers(r, layer))?;
        let mut views = match (&sps.view_tools, layer) {
            (Some(tools), Some(context)) => {
                let layers = &reference_layers;
                Some(parse_view_tools(r, nal_type, slice_type, tools, context, layers)?)
            }
            _ => None,
        };
        let has_chroma = sps.chroma.planes() > 1;
        let mut sao_luma = false;
        let mut sao_chroma = false;
        if sps.sao {
            sao_luma = r.flag()?;
            sao_chroma = has_chroma && r.flag()?;
        }
        let mut num_refs = [0; 2];
        let mut list_entries = [None, None];
        let mut mvd_l1_zero = false;
        let mut cabac_init = false;
        let mut collocated_list = 0;
        let mut collocated_ref = 0;
        let mut weights = None;
        let mut max_merge_candidates = 0;
        if slice_type != SliceType::I {
            let lists = if slice_type == SliceType::B { 2 } else { 1 };
            num_refs[..lists].copy_from_slice(&pps.num_ref_idx[..lists]);
            if r.flag()? {
                for n in &mut num_refs[..lists] {
                    *n = r.ue_max(14, "reference picture count")? as usize + 1;
                }
            }
            let total = short_term_refs.before.iter().chain(&short_term_refs.after);
            let total = total.filter(|p| p.used).count()
                + long_term_refs.iter().filter(|p: &&LongTermRef| p.used).count()
                + reference_layers.len();
            if total == 0 || total > MAX_REFS {
                return Err(Error::Invalid("number of reference pictures"));
            }
            if pps.lists_modification && total > 1 {
                for (entries, &n) in list_entries.iter_mut().zip(&num_refs[..lists]) {
                    if r.flag()? {
                        let mut list = Vec::with_capacity(n);
                        for _ in 0..n {
                            let entry = r.bits(index_bits(total))? as usize;
                            if entry >= total {
                                return Err(Error::Invalid("reference picture list"));
                            }
                            list.push(entry as u8);
                        }
                        *entries = Some(list);
                    }
                }
            }
            mvd_l1_zero = lists == 2 && r.flag()?;
            cabac_init = pps.cabac_init_present && r.flag()?;
            if temporal_mvp {
                collocated_list = (lists == 2 && !r.flag()?) as usize;
                let count = num_refs[collocated_list];
                if count > 1 {
                    collocated_ref = r.ue_max(count as u32 - 1, "collocated picture")? as usize;
                }
            }
            let weighted = if lists == 2 { pps.weighted_bipred } else { pps.weighted_pred };
            if weighted {
                weights = Some(Box::new(parse_weights(r, sps, num_refs)?));
            }
            let mut most = 5;
            if let (Some(views), Some(context)) = (&mut views, layer) {
                let mut references = context.vps.list_references(context.layer);
                if !weighted && !views.depth && references.next().is_some() {
                    views.illumination = r.flag()?;
                    views.no_illumination_in_first = views.illumination && r.flag()?;
                }
                let ViewTools { inter_view_merge, texture_merge, view_synthesis, .. } = views.tools;
                most += (inter_view_merge || texture_merge || view_synthesis) as u32;
            }
            max_merge_candidates = (most - r.ue_max(most - 1, "merge candidate count")?) as usize;
        }
        let qp = pps.init_qp + r.se_range(-128, 128, "slice QP")?;
        if qp < -6 * (sps.bit_depth_luma as i32 - 8) || qp > 51 {
            return Err(Error::Invalid("slice QP"));
        }
        let mut cb_qp_offset = 0;
        let mut cr_qp_offset = 0;
        if pps.slice_chroma_qp_offsets {
            cb_qp_offset = r.se_range(-12, 12, "chroma QP offset")?;
            cr_qp_offset = r.se_range(-12, 12, "chroma QP offset")?;
        }
        let cu_chroma_qp_offsets = pps.tools.chroma_qp_offsets.is_some() && r.flag()?;
        let mut deblocking_disabled = pps.deblocking_disabled;
        let mut beta_offset = pps.beta_offset;
        let mut tc_offset = pps.tc_offset;
        if pps.deblocking_override && r.flag()? {
            deblocking_disabled = r.flag()?;
            if !deblocking_disabled {
                beta_offset = 2 * r.se_range(-6, 6, "deblocking offset")?;
                tc_offset = 2 * r.se_range(-6, 6, "deblocking offset")?;
            }
        }
        let mut loop_filter_across_slices = pps.loop_filter_across_slices;
        if loop_filter_across_slices && (sao_luma || sao_chroma || !deblocking_disabled) {
            loop_filter_across_slices = r.flag()?;
        }
        if let (Some(views), Some(context)) = (&mut views, layer) {
            let cameras = context.vps.cameras.as_ref();
            let camera = cameras.and_then(|cameras| cameras.view(views.view));
            if camera.is_some_and(|camera| camera.in_slices) {
                for (_, model) in &mut views.models {
                    *model = DisparityModel::parse(r)?;
                }
            }
        }
        Ok(SliceHeader {
            segment_addr,
            dependent: false,
            slice_addr: segment_addr,
            slice_type,
            no_output_of_prior_pics: false,
            pic_output,
            poc_lsb,
            short_term_refs,
            long_term_refs,
            reference_layers,
            poc_reset: PocReset::default(),
            discardable: layer.is_some() && extra[0],
            temporal_mvp,
            num_refs,
            list_entries,
            mvd_l1_zero,
            cabac_init,
            collocated_list,
            collocated_ref,
            weights,
            max_merge_candidates,
            refs: [[RefInfo::default(); MAX_REFS]; 2],
            no_backward_refs: false,
            qp,
            cb_qp_offset,
            cr_qp_offset,
            cu_chroma_qp_offsets,
            sao_luma,
            sao_chroma,
            deblocking_disabled,
            beta_offset,
            tc_offset,
            loop_filter_across_slices,
            views: views.map(Arc::new),
            data_offset: 0,
        })
    }
}
