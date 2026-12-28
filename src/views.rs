//! What slices of 3D-HEVC streams take from other views and from the other
//! component, texture or depth map (H.265 I.8.3).

use crate::depth::DepthTable;
use crate::layers::Vps;
use crate::params::{Pps, Sps};
use crate::picture::Partition;
use crate::reference::RefPicture;
use crate::slice::{RefInfo, SliceHeader, ViewHeader};
use crate::work::RefLists;
use std::sync::Arc;

/// Pictures by ViewIdx.
type ByView<T> = Vec<(u32, T)>;

fn of_view<T>(list: &ByView<T>, view: u32) -> Option<&T> {
    list.iter().find(|entry| entry.0 == view).map(|entry| &entry.1)
}

/// A finished or started picture of the same time.
pub(crate) struct UnitPicture {
    pub layer: u8,
    pub picture: Arc<RefPicture>,
    /// Pictures of the same layer that it may refer to, with their POC.
    pub references: Vec<(i32, Arc<RefPicture>)>,
}

/// What the slices of a picture have in common.
pub(crate) struct Surroundings {
    pub vps: Arc<Vps>,
    pub depth_table: Option<Arc<DepthTable>>,
    /// Pictures of the layers below that the layer refers to.
    pub pictures: Vec<Arc<UnitPicture>>,
}

/// What a slice refers to besides its reference picture lists.
pub(crate) struct ViewRefs {
    pub header: Arc<ViewHeader>,
    pub depth_table: Option<Arc<DepthTable>>,
    /// The texture that the depth map belongs to (TexturePic).
    pub texture: Option<Arc<RefPicture>>,
    /// Depth maps of other views.
    depth_maps: ByView<Arc<RefPicture>>,
    /// Pictures of the same component in other views.
    components: ByView<Arc<RefPicture>>,
    /// Disparity by depth (DepthToDisparityB).
    disparities: ByView<Vec<i16>>,
    /// DefaultRefViewIdx
    pub default_view: Option<u32>,
    /// Pictures that disparity vectors can come from (DdvCandPicList).
    pub disparity_sources: Vec<Arc<RefPicture>>,
    /// AltRefIdxL0, AltRefIdxL1
    pub alternative_refs: [Option<usize>; 2],
    /// RpRefIdxL0, RpRefIdxL1
    pub residual_refs: [Option<usize>; 2],
    /// ViewIdVal by ViewIdx.
    view_ids: ByView<i32>,
    /// Pictures of other views at the time of these (RefRpRefAvailFlag).
    residual_components: ByView<[Option<Arc<RefPicture>>; 2]>,
}

impl ViewRefs {
    /// Size of the coding unit of the texture at a place and how it is
    /// divided, if the depth map follows it.
    pub fn texture_unit(&self, x: usize, y: usize) -> Option<(u32, Partition)> {
        let texture = self.texture.as_ref().filter(|_| self.header.tools.texture_partitions)?;
        let detail = texture.detail(x, y);
        Some((detail.cu_log2 as u32, detail.partition))
    }

    pub fn depth_map(&self, view: u32) -> Option<&Arc<RefPicture>> {
        of_view(&self.depth_maps, view)
    }

    pub fn component(&self, view: u32) -> Option<&Arc<RefPicture>> {
        of_view(&self.components, view)
    }

    pub fn residual_component(&self, view: u32, list: usize) -> Option<&Arc<RefPicture>> {
        of_view(&self.residual_components, view)?[list].as_ref()
    }

    pub fn disparities(&self, view: u32) -> Option<&[i16]> {
        of_view(&self.disparities, view).map(|table| &table[..])
    }

    pub fn view_id(&self, view: u32) -> i32 {
        of_view(&self.view_ids, view).copied().unwrap_or(0)
    }

    /// Whether residuals can be predicted at all (RpRefPicAvailFlag).
    pub fn predicts_residuals(&self) -> bool {
        self.default_view.is_some() && self.residual_refs.iter().any(Option::is_some)
    }
}

impl Surroundings {
    pub fn new(
        vps: &Arc<Vps>,
        layer: u8,
        sps: &Sps,
        pps: &Pps,
        unit: &[Arc<UnitPicture>],
    ) -> Option<Surroundings> {
        let info = vps.layer(layer)?;
        let before = vps.layers.iter().take_while(|other| other.id != layer);
        let index = before.filter(|other| other.depth).count();
        let depth_table = pps.depth_tables.get(index).filter(|_| info.depth);
        let used = |other: &&Arc<UnitPicture>| {
            let own = &other.picture.sps;
            (own.width, own.height) == (sps.width, sps.height)
                && info.references.iter().any(|reference| reference.id == other.layer)
        };
        Some(Surroundings {
            vps: vps.clone(),
            depth_table: depth_table.cloned().flatten(),
            pictures: unit.iter().filter(used).cloned().collect(),
        })
    }

    /// Selects what a slice needs, once its lists are known.
    pub fn select(
        &self,
        slice: &SliceHeader,
        refs: &RefLists,
        sps: &Sps,
        poc: i32,
    ) -> Option<ViewRefs> {
        let header = slice.views.clone()?;
        let picture = |view: u32, depth: bool| {
            let id = self.vps.component(view, depth)?.id;
            self.pictures.iter().find(|other| other.layer == id)
        };
        let own = header.view;
        let others = || (0..own).chain(own + 1..64);
        let by_view = |depth: bool| {
            let pictures = others().filter_map(|view| Some((view, picture(view, depth)?)));
            pictures.map(|(view, other)| (view, other.picture.clone())).collect()
        };
        let lists = || slice.refs.iter().zip(refs).map(|(infos, refs)| &infos[..refs.len()]);
        let entries = || lists().flatten();
        let views = 0..own;
        let mut views = views.filter(|_| header.disparity);
        let default_view =
            views.find(|&view| entries().any(|r| r.view as u32 == view && r.poc == poc));

        let precision = self.vps.cameras.as_ref().map_or(0, |cameras| cameras.precision);
        let bit_depth = sps.bit_depth_luma;
        let disparities = header.models.iter().map(|(view, model)| {
            let disparity = |depth| model.disparity(depth, bit_depth, precision);
            (*view, (0..1 << bit_depth).map(disparity).collect())
        });

        let mut alternative_refs = [None; 2];
        let mut residual_refs = [None; 2];
        for (l, list) in lists().enumerate() {
            let Some(first) = list.first() else { continue };
            alternative_refs[l] = list.iter().position(|r| r.long_term != first.long_term);
            let distance = |r: &RefInfo| poc.abs_diff(r.poc);
            let moved = list.iter().enumerate().filter(|(_, r)| distance(r) != 0);
            residual_refs[l] = moved.min_by_key(|(_, r)| distance(r)).map(|(i, _)| i);
        }
        let mut residual_components = Vec::new();
        if header.tools.residual_prediction {
            for view in others() {
                let other = picture(view, header.depth);
                let active =
                    |other: &&Arc<UnitPicture>| slice.reference_layers.contains(&other.layer);
                let Some(other) = other.filter(active) else { continue };
                let find = |l: usize| {
                    let wanted = slice.refs[l][residual_refs[l]?].poc;
                    let found = other.references.iter().find(|(poc, _)| *poc == wanted);
                    found.map(|(_, picture)| picture.clone())
                };
                residual_components.push((view, [find(0), find(1)]));
            }
        }
        let disparity_sources = if header.disparity && !header.depth && slice.temporal_mvp {
            disparity_sources(slice, refs, poc)
        } else {
            Vec::new()
        };
        let texture = picture(own, false).map(|texture| texture.picture.clone());
        Some(ViewRefs {
            depth_table: self.depth_table.clone(),
            texture: texture.filter(|_| header.depth),
            depth_maps: by_view(true),
            components: by_view(header.depth),
            disparities: disparities.collect(),
            default_view,
            disparity_sources,
            alternative_refs,
            residual_refs,
            residual_components,
            view_ids: self.vps.layers.iter().map(|l| (l.view_order, l.view_id as i32)).collect(),
            header,
        })
    }
}

/// Finds up to two pictures whose blocks may have disparity vectors: the
/// collocated one and another that is a good source (I.8.3.1).
fn disparity_sources(slice: &SliceHeader, refs: &RefLists, poc: i32) -> Vec<Arc<RefPicture>> {
    let own = slice.views.as_ref().map_or(0, |views| views.view);
    let first = (slice.collocated_list, slice.collocated_ref);
    let Some(collocated) = refs[first.0].get(first.1) else { return Vec::new() };
    let mut sources = vec![collocated.clone()];
    // Starts with the list of the collocated picture.
    let lists = [first.0, 1 - first.0];
    let entries = lists.iter().flat_map(|&l| {
        let entries = slice.refs[l].iter().zip(&refs[l]).enumerate();
        entries.filter(move |&(i, _)| (l, i) != first).map(|(_, entry)| entry)
    });
    let others: Vec<_> = entries.filter(|(info, _)| info.view as u32 == own).collect();
    let second = others.iter().find(|(_, picture)| picture.key).or_else(|| {
        let lowest = others.iter().map(|(_, picture)| picture.temporal_id).min()?;
        let near = |info: &RefInfo| poc.abs_diff(info.poc);
        let lowest = others.iter().filter(|(_, picture)| picture.temporal_id == lowest);
        lowest.filter(|(info, _)| near(info) < 255).min_by_key(|(info, _)| near(info))
    });
    sources.extend(second.map(|(_, picture)| (*picture).clone()));
    sources
}
