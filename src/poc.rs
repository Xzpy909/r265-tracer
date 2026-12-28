//! Counting of the pictures in streams with several layers (H.265 F.8.3.1).
//!
//! Layers can restart the picture order count (POC) at a picture that is not
//! a key frame. The POCs of the pictures before it then change as well.

use crate::layers::Vps;
use crate::slice::PocReset;
use std::collections::BTreeMap;

/// Finds the whole POC from its lowest bits. `range` is their number of values.
pub(crate) fn complete(lsb: i32, previous: i32, range: i32) -> i32 {
    let previous_lsb = previous & (range - 1);
    let poc = previous.wrapping_sub(previous_lsb).wrapping_add(lsb);
    if lsb < previous_lsb && previous_lsb - lsb >= range / 2 {
        poc.wrapping_add(range)
    } else if lsb > previous_lsb && lsb - previous_lsb > range / 2 {
        poc.wrapping_sub(range)
    } else {
        poc
    }
}

/// What the POC of a picture depends on.
pub(crate) struct Position {
    pub layer: u8,
    pub lsb: i32,
    /// Number of values of `lsb`.
    pub range: i32,
    /// IDR picture, or the first one of its layer.
    pub restarts: bool,
    /// First picture of its layer (FirstPicInLayerDecodedFlag is 0).
    pub first: bool,
    /// Later pictures can count from it.
    pub anchor: bool,
    /// First picture for its time in all layers.
    pub first_of_unit: bool,
    pub reset: PocReset,
}

/// Result for a picture.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Count {
    pub poc: i32,
    /// To be subtracted from the POCs of all earlier pictures of these layers.
    pub shift: i32,
    pub shifted: Vec<u8>,
}

#[derive(Default)]
struct LayerCount {
    /// PrevPicOrderCnt
    previous: i32,
    /// A picture of the layer has been there in this resetting period.
    present: bool,
    /// PocDecrementedInDPBFlag
    shifted: bool,
}

/// State of the counting in all layers.
#[derive(Default)]
pub(crate) struct PocCounts {
    layers: BTreeMap<u8, LayerCount>,
    /// Identifier of the resetting period.
    period: Option<u32>,
}

impl PocCounts {
    pub fn count(&mut self, vps: &Vps, position: &Position) -> Count {
        let &Position { layer, lsb, range, restarts, first, anchor, first_of_unit, reset } =
            position;
        let begins = match reset.kind {
            0 => false,
            // Pictures for the same time belong to the same period.
            1 | 2 => first_of_unit || self.period != reset.period,
            _ => self.period != reset.period,
        };
        if begins {
            self.period = reset.period;
            for count in self.layers.values_mut() {
                (count.present, count.shifted) = (false, false);
            }
        }

        let affected = if vps.poc_lsb_aligned { vps.dependents(layer) } else { vec![layer] };
        let own = self.layers.entry(layer).or_default();
        let previous = own.previous;
        let resetting = reset.kind != 0 && !own.present;
        own.present |= reset.kind != 0;
        let mut result = Count { poc: 0, shift: 0, shifted: Vec::new() };
        let msb = reset.msb_cycle.map(|cycle| (cycle as i32).wrapping_mul(range));
        // Where the counting goes on after a reset.
        let base = if reset.full { 0 } else { reset.lsb as i32 };
        if resetting && !(vps.poc_lsb_aligned && own.shifted) {
            if !first {
                let lsb = if reset.kind == 3 { reset.lsb as i32 } else { lsb };
                result.shift = msb.unwrap_or_else(|| complete(lsb, previous, range) - lsb);
                if reset.kind == 2 || reset.kind == 3 && reset.full {
                    result.shift = result.shift.wrapping_add(lsb);
                }
                for &id in &affected {
                    let count = self.layers.entry(id).or_default();
                    if !count.shifted {
                        count.shifted = true;
                        result.shifted.push(id);
                    }
                }
            }
            result.poc = match reset.kind {
                1 => lsb,
                2 => 0,
                _ => complete(lsb, base, range),
            };
        } else {
            result.poc = match msb {
                Some(msb) => msb.wrapping_add(lsb),
                None if restarts => lsb,
                None => complete(lsb, previous, range),
            };
        }
        let next = if anchor {
            Some(result.poc)
        } else {
            (reset.kind == 3 && (first || resetting)).then_some(base)
        };
        if let Some(next) = next {
            for id in affected {
                self.layers.entry(id).or_default().previous = next;
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::{DirectReference, LayerInfo};

    /// Two layers. The higher one is predicted from the base layer.
    fn two_layers(poc_lsb_aligned: bool) -> Vps {
        let layer = |id: u8| LayerInfo {
            id,
            depth: false,
            view_order: 0,
            view_id: 0,
            dependency: id as u32,
            auxiliary: 0,
            references: Vec::new(),
            sub_layers: 1,
            rep_format: 0,
            poc_lsb_not_present: false,
        };
        let mut layers = vec![layer(0), layer(1)];
        layers[1].references.push(DirectReference { index: 0, id: 0, max_sub_layers: 7 });
        Vps {
            layers,
            detailed: false,
            rep_formats: Vec::new(),
            default_references_active: true,
            one_active_reference: true,
            poc_lsb_aligned,
            cameras: None,
        }
    }

    fn position(layer: u8, lsb: i32, kind: u32) -> Position {
        let period = (kind != 0).then_some(5);
        Position {
            layer,
            lsb,
            range: 16,
            restarts: false,
            first: false,
            anchor: true,
            first_of_unit: layer == 0,
            reset: PocReset { kind, period, ..PocReset::default() },
        }
    }

    #[test]
    fn numbers_continue() {
        let vps = two_layers(false);
        let mut counts = PocCounts::default();
        for poc in 0..40 {
            for layer in 0..2 {
                let count = counts.count(&vps, &position(layer, poc & 15, 0));
                assert_eq!(count, Count { poc, shift: 0, shifted: vec![] });
            }
        }
    }

    #[test]
    fn a_layer_restarts() {
        let vps = two_layers(false);
        for (kind, poc, shift) in [(1, 4, 16), (2, 0, 20)] {
            let mut counts = PocCounts::default();
            for poc in 0..20 {
                counts.count(&vps, &position(1, poc & 15, 0));
            }
            let count = counts.count(&vps, &position(1, 4, kind));
            assert_eq!(count, Count { poc, shift, shifted: vec![1] });
            let count = counts.count(&vps, &position(1, poc + 1, 0));
            assert_eq!(count, Count { poc: poc + 1, shift: 0, shifted: vec![] });
        }
    }

    #[test]
    fn the_base_layer_restarts_all() {
        let vps = two_layers(true);
        let mut counts = PocCounts::default();
        for poc in 0..20 {
            counts.count(&vps, &position(0, poc & 15, 0));
            counts.count(&vps, &position(1, poc & 15, 0));
        }
        let count = counts.count(&vps, &position(0, 4, 2));
        assert_eq!(count, Count { poc: 0, shift: 20, shifted: vec![0, 1] });
        // The other layer has been shifted, so it just goes on.
        let count = counts.count(&vps, &position(1, 0, 2));
        assert_eq!(count, Count { poc: 0, shift: 0, shifted: vec![] });
    }

    #[test]
    fn a_lost_restart_is_repeated() {
        let vps = two_layers(false);
        let mut counts = PocCounts::default();
        for poc in 0..20 {
            counts.count(&vps, &position(1, poc & 15, 0));
        }
        // The picture with POC 22 restarted the count at 0 but was lost. This
        // is the second one after it.
        let mut next = position(1, 2, 3);
        next.reset.full = true;
        next.reset.lsb = 6;
        let count = counts.count(&vps, &next);
        assert_eq!(count, Count { poc: 2, shift: 22, shifted: vec![1] });
        let mut next = position(1, 3, 3);
        next.reset.full = true;
        let count = counts.count(&vps, &next);
        assert_eq!(count, Count { poc: 3, shift: 0, shifted: vec![] });
    }
}
