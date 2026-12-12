//! Per-island geometry and clock health in the session picture (v8): how
//! old the layout is, whether the map's handedness is settled, and how
//! well each node's clock is held. The status line reads these instead of
//! inferring "pinpointing" from the presence of a layout.

use std::collections::BTreeSet;

use minimappr_core::protocol::NodeId;

use super::clocks::PictureClocks;
use super::SessionPictureBuilder;

/// One acoustic island as the log last described it.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FieldPictureIsland {
    pub island_id: u32,
    /// Latest layout (None before the island's first layout solve).
    pub layout_epoch: Option<u32>,
    /// Seconds since the relative positions were last ranged (None before
    /// a layout or before this phone's session clock locks).
    pub layout_age_s: Option<f64>,
    /// A chirp-bearing pair fixed the map's handedness for good.
    pub chirality_locked: bool,
    /// P(the GPS anchor picked the true handedness); None while unanchored.
    pub chirality_confidence: Option<f64>,
    /// Locked, or anchored with confidence at least the mesh config's
    /// `confident_chirality_threshold`. False: the picture may be the
    /// mirror image of the real scene.
    pub mirror_resolved: bool,
    /// Latest clock model (None before the island's clocks are fitted).
    pub clock_epoch: Option<u32>,
    pub clock_reference_node_id: Option<u32>,
    /// Seconds since the clock model was fitted (a round).
    pub clock_model_age_s: Option<f64>,
}

/// One node's clock as its island's latest clock model holds it.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(super) struct NodeClockHealth {
    pub(super) clock_synced: bool,
    pub(super) is_clock_reference: bool,
    pub(super) clock_offset_sigma_s: Option<f64>,
}

impl SessionPictureBuilder {
    /// Synced = listed (or the reference) in the latest clock model of the
    /// island that last mapped it; a later model leaving it out means the
    /// host dropped its clock (capture overrun, invalidation, island move).
    pub(super) fn node_clock_health(&self, node: NodeId) -> NodeClockHealth {
        let Some(clock) = self.clocks.get(&node) else { return NodeClockHealth::default() };
        let Some(model) = self.clock_models.get(&clock.island_id) else { return NodeClockHealth::default() };
        let is_clock_reference = model.reference_node_id == node;
        let listed = model.node_clocks.iter().any(|estimate| estimate.node_id == node);
        let clock_synced = (is_clock_reference || listed) && model.clock_epoch == clock.mapping.clock_epoch;
        NodeClockHealth {
            clock_synced,
            is_clock_reference,
            clock_offset_sigma_s: clock_synced.then_some(clock.mapping.offset_sigma_s),
        }
    }
}

pub(super) fn mirror_resolved(chirality_locked: bool, chirality_confidence: Option<f64>, confident_chirality_threshold: f64) -> bool {
    chirality_locked || chirality_confidence.is_some_and(|confidence| confidence >= confident_chirality_threshold)
}

pub(super) fn picture_islands(builder: &SessionPictureBuilder, clocks: &PictureClocks<'_>, confident_chirality_threshold: f64) -> Vec<FieldPictureIsland> {
    let island_ids: BTreeSet<u32> = builder.layouts.keys().chain(builder.clock_models.keys()).copied().collect();
    island_ids
        .into_iter()
        .map(|island_id| {
            let layout = builder.layouts.get(&island_id);
            let clock_model = builder.clock_models.get(&island_id);
            let chirality_locked = layout.is_some_and(|layout| layout.chirality_locked);
            let chirality_confidence = layout.and_then(|layout| layout.chirality_confidence).map(f64::from);
            FieldPictureIsland {
                island_id,
                layout_epoch: layout.map(|layout| layout.layout_epoch),
                layout_age_s: layout.and_then(|layout| clocks.age_s_of_session_ms(layout.solved_session_ms)),
                chirality_locked,
                chirality_confidence,
                mirror_resolved: mirror_resolved(chirality_locked, chirality_confidence, confident_chirality_threshold),
                clock_epoch: clock_model.map(|model| model.clock_epoch),
                clock_reference_node_id: clock_model.map(|model| model.reference_node_id.0),
                clock_model_age_s: clock_model.and_then(|model| clocks.age_s_of_session_ms(model.fitted_session_ms)),
            }
        })
        .collect()
}
