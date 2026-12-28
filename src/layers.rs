//! Video parameter sets with their extension for streams that consist of
//! several layers (H.265 F.7.3.2.1).

use crate::bits::BitReader;
use crate::error::{Error, Result};
use crate::params::{index_bits, parse_profile, parse_window, skip_hrd, HrdFlags};
use crate::ChromaFormat;

/// Largest nuh_layer_id of a layer, plus one. 63 is reserved.
pub(crate) const MAX_LAYERS: usize = 63;

/// Size and sample format of the pictures of a layer (F.7.3.2.1.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RepFormat {
    pub width: usize,
    pub height: usize,
    pub chroma: ChromaFormat,
    pub bit_depth_luma: u32,
    pub bit_depth_chroma: u32,
    /// As in the SPS, in luma samples.
    pub window: [usize; 4],
}

/// A layer that pictures of another one can be predicted from.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DirectReference {
    /// Index of the layer in the VPS and its nuh_layer_id.
    pub index: usize,
    pub id: u8,
    /// Sub-layers of the other layer that can be used for non-key pictures.
    pub max_sub_layers: u32,
}

/// What a VPS says about a layer.
#[derive(Clone, Debug)]
pub(crate) struct LayerInfo {
    /// nuh_layer_id
    pub id: u8,
    pub depth: bool,
    /// ViewOrderIdx and ViewId
    pub view_order: u32,
    pub view_id: u32,
    pub dependency: u32,
    /// AuxId: 1 is alpha, 2 is depth.
    pub auxiliary: u32,
    pub references: Vec<DirectReference>,
    pub sub_layers: u32,
    pub rep_format: usize,
    pub poc_lsb_not_present: bool,
}

/// A video parameter set that describes several layers.
#[derive(Clone, Debug)]
pub(crate) struct Vps {
    /// In the order of nuh_layer_id. The first one is the base layer.
    pub layers: Vec<LayerInfo>,
    pub rep_formats: Vec<RepFormat>,
    pub default_references_active: bool,
    pub one_active_reference: bool,
    pub poc_lsb_aligned: bool,
    /// A 3D-HEVC stream, where layers look at how the units of others were
    /// coded.
    pub detailed: bool,
    /// Only in 3D-HEVC streams.
    pub cameras: Option<Cameras>,
}

/// How far apart things are in two views, depending on their depth
/// (I.7.4.3.1.7): the scale and offset for the depth in the other view, and
/// the same for the opposite direction plus these.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DisparityModel(pub [i32; 4]);

impl DisparityModel {
    pub fn parse(r: &mut BitReader) -> Result<DisparityModel> {
        let mut value = || r.se_range(-(1 << 24), 1 << 24, "disparity model");
        Ok(DisparityModel([value()?, value()?, value()?, value()?]))
    }

    /// Horizontal vector in quarter samples to the place in the other view
    /// (DepthToDisparityB).
    pub fn disparity(&self, depth: i32, bit_depth: u32, precision: u32) -> i16 {
        let [scale, offset, ..] = self.0.map(i64::from);
        let shift = bit_depth - 1 + precision;
        let sum = scale * depth as i64 + (offset << bit_depth) + (1 << shift >> 1);
        (sum >> shift) as i16
    }
}

/// What converts the depth in one view into the distance to another.
#[derive(Clone, Debug)]
pub(crate) struct ViewCamera {
    /// ViewOrderIdx
    pub view: u32,
    /// Slice headers contain the models for the same views instead.
    pub in_slices: bool,
    /// By ViewOrderIdx of the other view.
    pub models: Vec<(u32, DisparityModel)>,
}

/// vps_3d_extension()
#[derive(Clone, Debug)]
pub(crate) struct Cameras {
    pub precision: u32,
    pub views: Vec<ViewCamera>,
}

impl Cameras {
    fn parse(r: &mut BitReader, layers: &[LayerInfo]) -> Result<Cameras> {
        let precision = r.ue_max(5, "disparity precision")?;
        let mut order: Vec<u32> = Vec::new();
        for layer in layers {
            if !order.contains(&layer.view_order) {
                order.push(layer.view_order);
            }
        }
        let mut views = Vec::new();
        for &view in order.iter().skip(1) {
            let count = r.bits(6)?;
            let in_slices = count > 0 && r.flag()?;
            let mut models = Vec::new();
            for _ in 0..count {
                let other = r.ue()?;
                let model =
                    if in_slices { DisparityModel([0; 4]) } else { DisparityModel::parse(r)? };
                models.push((other, model));
            }
            views.push(ViewCamera { view, in_slices, models });
        }
        Ok(Cameras { precision, views })
    }

    pub fn view(&self, view: u32) -> Option<&ViewCamera> {
        self.views.iter().find(|camera| camera.view == view)
    }
}

impl Vps {
    /// Whether the stream has depth maps, as in 3D-HEVC.
    pub fn layer(&self, id: u8) -> Option<&LayerInfo> {
        self.layers.iter().find(|layer| layer.id == id)
    }

    /// The layer with the texture or the depth map of a view
    /// (ViewCompLayerId).
    pub fn component(&self, view: u32, depth: bool) -> Option<&LayerInfo> {
        self.layers.iter().rfind(|layer| {
            layer.depth == depth
                && layer.view_order == view
                && layer.dependency == 0
                && layer.auxiliary == 0
        })
    }

    /// Layers whose pictures can be in the reference picture lists of a layer:
    /// textures do not refer to depth maps that way.
    pub fn list_references<'a>(
        &'a self,
        layer: &'a LayerInfo,
    ) -> impl Iterator<Item = &'a DirectReference> + 'a {
        layer.references.iter().filter(|other| self.layers[other.index].depth == layer.depth)
    }

    /// Whether pictures of a sub-layer can use one of the direct references.
    pub fn is_usable(&self, other: &DirectReference, temporal_id: u32) -> bool {
        self.layers[other.index].sub_layers > temporal_id
            && (temporal_id == 0 || other.max_sub_layers > temporal_id)
    }

    /// Layers that are predicted from this one, directly or not, and itself.
    pub fn dependents(&self, id: u8) -> Vec<u8> {
        let mut found = vec![id];
        for layer in &self.layers {
            if layer.references.iter().any(|other| found.contains(&other.id)) {
                found.push(layer.id);
            }
        }
        found
    }

    /// Whether the layers show different views.
    pub fn has_views(&self) -> bool {
        self.layers.iter().any(|layer| layer.view_order != 0)
    }

    /// Reads a set. `None` if there is only one layer. `data` is the unescaped
    /// NAL unit without its two header bytes.
    pub fn parse(data: &[u8]) -> Result<Option<Vps>> {
        let r = &mut BitReader::new(data);
        r.skip(4)?;
        let base_internal = r.flag()?;
        r.skip(1)?;
        let max_layers = r.bits(6)? as usize + 1;
        let max_sub_layers = r.bits(3)? + 1;
        if max_sub_layers > 7 {
            return Err(Error::Invalid("sub-layer count"));
        }
        r.skip(17)?;
        parse_profile(r, true, max_sub_layers)?;
        let all_sub_layers = r.flag()?;
        for _ in 0..if all_sub_layers { max_sub_layers } else { 1 } {
            for _ in 0..3 {
                r.ue()?;
            }
        }
        let max_layer_id = r.bits(6)? as usize;
        let layer_sets = r.ue_max(1023, "layer set count")? as usize;
        // Layers by nuh_layer_id, as bits.
        let mut sets = vec![1u64];
        for _ in 0..layer_sets {
            let mut set = 0;
            for id in 0..=max_layer_id {
                set |= (r.flag()? as u64) << id;
            }
            sets.push(set);
        }
        if r.flag()? {
            r.skip(64)?;
            if r.flag()? {
                r.ue()?;
            }
            let count = r.ue_max(1024, "HRD count")?;
            let mut flags = HrdFlags::default();
            for i in 0..count {
                r.ue()?;
                let common = i == 0 || r.flag()?;
                skip_hrd(r, common, &mut flags, max_sub_layers)?;
            }
        }
        if !r.flag()? || max_layers < 2 {
            return Ok(None);
        }
        r.align();
        let max_layers = max_layers.min(MAX_LAYERS);
        Self::parse_extension(r, base_internal, max_layers, max_sub_layers, sets).map(Some)
    }

    fn parse_extension(
        r: &mut BitReader,
        base_internal: bool,
        count: usize,
        max_sub_layers: u32,
        mut sets: Vec<u64>,
    ) -> Result<Vps> {
        if base_internal {
            parse_profile(r, false, max_sub_layers)?;
        }
        let mut layers = parse_dimensions(r, count)?;
        for i in 1..count {
            for index in 0..i {
                if r.flag()? {
                    let id = layers[index].id;
                    layers[i].references.push(DirectReference { index, id, max_sub_layers: 7 });
                }
            }
        }
        // Which layers a layer needs, directly or not, and itself; by index.
        let mut needs = vec![0u64; count];
        for (i, layer) in layers.iter().enumerate() {
            needs[i] = layer.references.iter().fold(1 << i, |all, r| all | needs[r.index]);
        }
        let independent: Vec<usize> =
            (0..count).filter(|&i| layers[i].references.is_empty()).collect();
        let first_added = sets.len();
        parse_added_sets(r, &layers, &needs, &independent, &mut sets)?;

        if r.flag()? {
            for layer in &mut layers {
                layer.sub_layers = r.bits(3)? + 1;
            }
        } else {
            layers.iter_mut().for_each(|layer| layer.sub_layers = max_sub_layers);
        }
        if r.flag()? {
            for i in 0..count - 1 {
                for layer in &mut layers[i + 1..] {
                    if let Some(reference) = layer.references.iter_mut().find(|r| r.index == i) {
                        reference.max_sub_layers = r.bits(3)?;
                    }
                }
            }
        }
        let default_references_active = r.flag()?;
        let profiles = r.ue_max(63, "profile count")? as usize + 1;
        let mut detailed = layers.iter().any(|layer| layer.depth);
        for _ in if base_internal { 2 } else { 1 }..profiles {
            let present = r.flag()?;
            detailed |= parse_profile(r, present, max_sub_layers)?;
        }
        let outputs = skip_output_sets(r, &layers, &needs, &sets, first_added, profiles)?;

        let formats = r.ue_max(255, "picture format count")? as usize + 1;
        let mut rep_formats = Vec::new();
        for _ in 0..formats {
            rep_formats.push(parse_rep_format(r, rep_formats.last())?);
        }
        let explicit = formats > 1 && r.flag()?;
        for (i, layer) in layers.iter_mut().enumerate() {
            layer.rep_format = i.min(formats - 1);
            if explicit && (i > 0 || !base_internal) {
                layer.rep_format = r.bits(index_bits(formats))? as usize;
                if layer.rep_format >= formats {
                    return Err(Error::Invalid("picture format"));
                }
            }
        }
        let one_active_reference = r.flag()?;
        let poc_lsb_aligned = r.flag()?;
        for layer in &mut layers[1..] {
            if layer.references.is_empty() {
                layer.poc_lsb_not_present = r.flag()?;
            }
        }
        // What follows are sizes of the picture buffer, the kinds of
        // prediction between layers, and usability information. A decoder can
        // do without them, but the part for 3D-HEVC comes after all that.
        let cameras = parse_cameras(r, base_internal, &layers, &sets, &outputs).unwrap_or(None);
        Ok(Vps {
            layers,
            rep_formats,
            default_references_active,
            one_active_reference,
            poc_lsb_aligned,
            detailed,
            cameras,
        })
    }
}

/// Goes on to vps_3d_extension() and reads it, if it exists.
fn parse_cameras(
    r: &mut BitReader,
    base_internal: bool,
    layers: &[LayerInfo],
    sets: &[u64],
    outputs: &[OutputSet],
) -> Result<Option<Cameras>> {
    // dpb_size()
    for output in outputs {
        let explicit = r.flag()?;
        for sub_layer in 0..sub_layers(layers, output.layers) {
            if sub_layer == 0 || explicit && r.flag()? {
                for (i, layer) in layers.iter().enumerate() {
                    let member = output.layers >> layer.id & 1 != 0;
                    if member && output.necessary >> i & 1 != 0 && (base_internal || i > 0) {
                        r.ue()?;
                    }
                }
                r.ue()?;
                r.ue()?;
            }
        }
    }
    let length = r.ue()?.saturating_add(2).min(32);
    if r.flag()? {
        r.skip(length as usize)?;
    } else {
        let start = !base_internal as usize;
        for layer in layers.iter().skip(start + 1) {
            let count = layer.references.iter().filter(|other| other.index >= start).count();
            r.skip(count * length as usize)?;
        }
    }
    let data = r.ue_max(4096, "VPS extension data")?;
    r.skip(data as usize * 8)?;
    if r.flag()? {
        r.align();
        skip_vui(r, base_internal, layers, sets)?;
    }
    if !r.flag()? || !r.flag()? {
        return Ok(None);
    }
    r.align();
    Cameras::parse(r, layers).map(Some)
}

/// Largest number of sub-layers in a layer set.
fn sub_layers(layers: &[LayerInfo], set: u64) -> u32 {
    let members = layers.iter().filter(|layer| set >> layer.id & 1 != 0);
    members.map(|layer| layer.sub_layers).max().unwrap_or(1)
}

/// vps_vui()
fn skip_vui(
    r: &mut BitReader,
    base_internal: bool,
    layers: &[LayerInfo],
    sets: &[u64],
) -> Result<()> {
    let start = !base_internal as usize;
    let types_aligned = r.flag()?;
    if types_aligned || r.flag()? {
        r.skip(1)?;
    }
    let (bit_rate, picture_rate) = (r.flag()?, r.flag()?);
    for &set in sets.iter().skip(start).filter(|_| bit_rate || picture_rate) {
        for _ in 0..sub_layers(layers, set) {
            let bit_rate = bit_rate && r.flag()?;
            let picture_rate = picture_rate && r.flag()?;
            r.skip(if bit_rate { 32 } else { 0 } + if picture_rate { 18 } else { 0 })?;
        }
    }
    // Colours.
    let explicit = r.flag()?;
    let last = if explicit { r.bits(4)? as usize } else { layers.len() - 1 };
    r.skip((last + 1) * 28)?;
    if explicit && last > 0 {
        r.skip((layers.len() - start) * 4)?;
    }
    if !r.flag()? {
        let mut tiles = vec![false; layers.len()];
        for tiles in &mut tiles[start..] {
            *tiles = r.flag()?;
            if *tiles {
                r.skip(1)?;
            }
        }
        for (i, layer) in layers.iter().enumerate().skip(start + 1) {
            let count = layer.references.iter().filter(|other| tiles[i] && tiles[other.index]);
            r.skip(count.count())?;
        }
    }
    if !r.flag()? {
        r.skip(layers.len() - start)?;
    }
    r.skip(2)?;
    if r.flag()? {
        let references = layers.iter().flat_map(|layer| &layer.references);
        for _ in references.filter(|other| base_internal || other.index > 0) {
            if r.ue()? > 0 && r.flag()? {
                r.ue()?;
            }
        }
    }
    if r.flag()? {
        return Err(Error::Unsupported("buffer sizes for parts of a stream"));
    }
    r.skip(layers[1..].iter().filter(|layer| layer.references.is_empty()).count())
}

/// Reads which layers there are and what they are for.
fn parse_dimensions(r: &mut BitReader, count: usize) -> Result<Vec<LayerInfo>> {
    let splitting = r.flag()?;
    let mask = r.bits(16)?;
    // Indices of the dimensions that are present, from the first one on.
    let present: Vec<u32> = (0..16).filter(|i| mask >> (15 - i) & 1 != 0).collect();
    let mut lengths = Vec::new();
    for _ in 0..present.len().saturating_sub(splitting as usize) {
        lengths.push(r.bits(3)? + 1);
    }
    if splitting && !present.is_empty() {
        let used: u32 = lengths.iter().sum();
        lengths.push(6u32.checked_sub(used).ok_or(Error::Invalid("layer dimensions"))?);
    }
    let explicit_ids = r.flag()?;
    let mut layers: Vec<LayerInfo> = Vec::with_capacity(count);
    for i in 0..count {
        let id = if explicit_ids && i > 0 { r.bits(6)? as u8 } else { i as u8 };
        if id as usize >= MAX_LAYERS || layers.last().is_some_and(|last| id <= last.id) {
            return Err(Error::Invalid("layer id"));
        }
        let mut values = [0; 16];
        let mut offset = 0;
        for (&dimension, &length) in present.iter().zip(&lengths) {
            values[dimension as usize] = if splitting {
                id as u32 >> offset & ((1 << length) - 1)
            } else if i > 0 {
                r.bits(length)?
            } else {
                0
            };
            offset += length;
        }
        layers.push(LayerInfo {
            id,
            depth: values[0] != 0,
            view_order: values[1],
            view_id: 0,
            dependency: values[2],
            auxiliary: values[3],
            references: Vec::new(),
            sub_layers: 1,
            rep_format: 0,
            poc_lsb_not_present: false,
        });
    }
    let length = r.bits(4)?;
    if length > 0 {
        let mut views: Vec<u32> = Vec::new();
        for layer in &layers {
            if !views.contains(&layer.view_order) {
                views.push(layer.view_order);
            }
        }
        let ids: Vec<u32> = views.iter().map(|_| r.bits(length)).collect::<Result<_>>()?;
        for layer in &mut layers {
            // The list is in the order of ViewOrderIdx.
            layer.view_id = ids.get(layer.view_order as usize).copied().unwrap_or(0);
        }
    }
    Ok(layers)
}

/// Reads the additional layer sets, which do not contain the base layer.
fn parse_added_sets(
    r: &mut BitReader,
    layers: &[LayerInfo],
    needs: &[u64],
    independent: &[usize],
    sets: &mut Vec<u64>,
) -> Result<()> {
    if independent.len() < 2 {
        return Ok(());
    }
    // An independent layer and those that need it, unless they are already in
    // the tree of an earlier one.
    let mut taken = 0u64;
    let mut trees = Vec::new();
    for &root in independent {
        let mut tree = vec![root];
        for (i, needs) in needs.iter().enumerate() {
            if i != root && needs >> root & 1 != 0 && taken >> i & 1 == 0 {
                tree.push(i);
                taken |= 1 << i;
            }
        }
        trees.push(tree);
    }
    for _ in 0..r.ue_max(1023, "layer set count")? {
        let mut set = 0;
        for tree in &trees[1..] {
            let count = r.bits(index_bits(tree.len() + 1))? as usize;
            if count > tree.len() {
                return Err(Error::Invalid("layer set"));
            }
            set = tree[..count].iter().fold(set, |set, &i| set | 1u64 << layers[i].id);
        }
        sets.push(set);
    }
    Ok(())
}

/// Layers that are decoded together (output layer set).
struct OutputSet {
    /// By nuh_layer_id, as bits.
    layers: u64,
    /// Those that are really needed for the output, by index.
    necessary: u64,
}

/// Skips the sets of layers for output. The decoder outputs all layers.
/// Returns all but the first, which is the base layer.
fn skip_output_sets(
    r: &mut BitReader,
    layers: &[LayerInfo],
    needs: &[u64],
    sets: &[u64],
    first_added: usize,
    profiles: usize,
) -> Result<Vec<OutputSet>> {
    let mut outputs = Vec::new();
    if sets.len() < 2 {
        return Ok(outputs);
    }
    let count = sets.len() + r.ue_max(1023, "output layer set count")? as usize;
    let default = r.bits(2)?.min(2);
    for i in 1..count {
        let mut set = i;
        if i >= sets.len() {
            set = 1;
            if sets.len() > 2 {
                set += r.bits(index_bits(sets.len() - 1))? as usize;
            }
        }
        let set = *sets.get(set).ok_or(Error::Invalid("output layer set"))?;
        // Indices of the layers in the set. Damaged sets contain unknown ones.
        let members: Vec<usize> =
            (0..layers.len()).filter(|&i| set >> layers[i].id & 1 != 0).collect();
        if members.len() != set.count_ones() as usize {
            return Err(Error::Invalid("layer set"));
        }
        let mut output = vec![default == 0; members.len()];
        if i >= first_added || default == 2 {
            for output in &mut output {
                *output = r.flag()?;
            }
        } else if let Some(last) = output.last_mut() {
            *last = true;
        }
        let chosen = || members.iter().zip(&output).filter(|(_, &output)| output).map(|m| *m.0);
        let necessary = chosen().fold(0, |all, layer| all | needs[layer]);
        if profiles > 1 {
            let count = members.iter().filter(|&&layer| necessary >> layer & 1 != 0).count();
            r.skip(count * index_bits(profiles) as usize)?;
        }
        if let (Some(layer), 1) = (chosen().next(), chosen().count()) {
            if !layers[layer].references.is_empty() {
                r.skip(1)?;
            }
        }
        outputs.push(OutputSet { layers: set, necessary });
    }
    Ok(outputs)
}

/// rep_format() (F.7.3.2.1.2). Parts can be missing if `previous` has them.
fn parse_rep_format(r: &mut BitReader, previous: Option<&RepFormat>) -> Result<RepFormat> {
    let width = r.bits(16)? as usize;
    let height = r.bits(16)? as usize;
    let (chroma, bit_depth_luma, bit_depth_chroma) = if r.flag()? {
        let chroma = match r.bits(2)? {
            0 => ChromaFormat::Monochrome,
            1 => ChromaFormat::Yuv420,
            2 => ChromaFormat::Yuv422,
            _ if r.flag()? => return Err(Error::Unsupported("separate colour planes")),
            _ => ChromaFormat::Yuv444,
        };
        (chroma, r.bits(4)? + 8, r.bits(4)? + 8)
    } else {
        let other = previous.ok_or(Error::Invalid("picture format"))?;
        (other.chroma, other.bit_depth_luma, other.bit_depth_chroma)
    };
    let window = if r.flag()? { parse_window(r, chroma, width, height)? } else { [0; 4] };
    Ok(RepFormat { width, height, chroma, bit_depth_luma, bit_depth_chroma, window })
}
