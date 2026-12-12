//! Operator array overrides carried on a pushed placement: body-frame mic
//! offsets (`overrides.sensor_offsets_m`) and per-channel polarity
//! (`overrides.sensor_polarity`).
//!
//! Python pushes each only when it covers every channel the node reported
//! (`sidecar_site_geometry._with_array_overrides`, the rule its registry uses).
//! The sidecar applies one only when it also covers the packet's channel count:
//! a firmware that changed its channel count since the push keeps its own
//! offsets and unflipped audio until Python re-pushes, as on the Python path.

use minimappr_core::localization_sensor_entry::NodePlacement;

use super::{SiteGeometryFrame, SiteGeometryState};

impl SiteGeometryState {
    fn pushed_placement(&self, node_id: &str) -> Option<&NodePlacement> {
        match &self.frame {
            SiteGeometryFrame::Pushed { push, .. } => push.node_placements.get(node_id),
            SiteGeometryFrame::Automatic { .. } => None,
        }
    }

    /// The operator's body offsets for `node_id` when they cover `channel_count`.
    pub fn operator_sensor_offsets_m(
        &self,
        node_id: &str,
        channel_count: usize,
    ) -> Option<&[[f64; 3]]> {
        self.pushed_placement(node_id)?
            .sensor_offsets_m
            .as_deref()
            .filter(|offsets| offsets.len() == channel_count)
    }

    /// Per-channel signs for `node_id` when they cover `channel_count`.
    pub fn sensor_polarity_signs(&self, node_id: &str, channel_count: usize) -> Option<&[i8]> {
        self.pushed_placement(node_id)?
            .sensor_polarity
            .as_deref()
            .filter(|signs| signs.len() == channel_count)
    }
}

/// `node` (the packet's `node_context.node`) with its `sensor_offsets_m`
/// replaced, so the array gate, routing and placement all see one geometry.
pub(crate) fn node_with_operator_sensor_offsets(
    node: Option<&serde_json::Value>,
    offsets_m: &[[f64; 3]],
) -> serde_json::Value {
    let mut patched = node
        .filter(|node| node.is_object())
        .cloned()
        .unwrap_or_else(|| serde_json::json!({}));
    patched["sensor_offsets_m"] = serde_json::json!(offsets_m);
    patched
}

/// Negates every channel whose sign is -1 (bit-exact for +1 channels).
pub fn apply_sensor_polarity(channels: &mut [Vec<f32>], signs: &[i8]) {
    for (channel, &sign) in channels.iter_mut().zip(signs) {
        if sign < 0 {
            for sample in channel.iter_mut() {
                *sample = -*sample;
            }
        }
    }
}

/// True when the placement carries an array override (an entry may hold
/// only these: the node keeps its GPS position and reported orientation).
pub(super) fn has_array_overrides(placement: &NodePlacement) -> bool {
    placement.sensor_offsets_m.is_some() || placement.sensor_polarity.is_some()
}

pub(super) fn validate_array_overrides(placement: &NodePlacement) -> Result<(), String> {
    if let Some(offsets_m) = &placement.sensor_offsets_m {
        if offsets_m.is_empty() {
            return Err("sensor_offsets_m must not be empty".to_string());
        }
        if !offsets_m.iter().flatten().all(|axis| axis.is_finite()) {
            return Err(format!("sensor_offsets_m must be finite (got {offsets_m:?})"));
        }
    }
    if let Some(signs) = &placement.sensor_polarity {
        if signs.is_empty() {
            return Err("sensor_polarity must not be empty".to_string());
        }
        if signs.iter().any(|sign| *sign != 1 && *sign != -1) {
            return Err(format!("sensor_polarity entries must be 1 or -1 (got {signs:?})"));
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "dsp_geometry_config_array_overrides_tests.rs"]
mod dsp_geometry_config_array_overrides_tests;
