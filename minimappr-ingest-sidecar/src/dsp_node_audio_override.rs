//! What one `POST /api/v1/dsp/config` does to the stored per-node audio
//! overrides.

use std::collections::HashMap;

use crate::dsp_worker::NodeAudioConfig;

/// `None` removes the node's entry, so ingest falls back to the default chain.
/// Storing an empty config instead would mean passthrough, i.e. a node whose
/// override was cleared would silently lose the default filters.
pub(crate) fn store_node_audio_override(
    node_audio_overrides: &mut HashMap<String, NodeAudioConfig>,
    node_id: &str,
    requested_override: Option<NodeAudioConfig>,
) {
    match requested_override {
        Some(config) => node_audio_overrides.insert(node_id.to_string(), config),
        None => node_audio_overrides.remove(node_id),
    };
}

/// Python clears an override by sending the node id alone. Any config field,
/// even an empty `stages` or a zero cutoff, is an override in its own right.
pub(crate) fn requested_node_audio_override(
    config_fields: serde_json::Map<String, serde_json::Value>,
) -> Result<Option<NodeAudioConfig>, serde_json::Error> {
    if config_fields.is_empty() {
        return Ok(None);
    }
    serde_json::from_value(serde_json::Value::Object(config_fields)).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn post(overrides: &mut HashMap<String, NodeAudioConfig>, fields: serde_json::Value) {
        let serde_json::Value::Object(fields) = fields else {
            panic!("fields must be an object");
        };
        let requested = requested_node_audio_override(fields).unwrap();
        store_node_audio_override(overrides, "node-a", requested);
    }

    #[test]
    fn a_request_without_config_fields_removes_the_override() {
        let mut overrides = HashMap::new();
        post(&mut overrides, serde_json::json!({"hp_hz": 150.0}));
        assert!(overrides.contains_key("node-a"));

        post(&mut overrides, serde_json::json!({}));

        assert!(!overrides.contains_key("node-a"));
    }

    #[test]
    fn explicit_passthrough_requests_stay_stored() {
        for fields in [
            serde_json::json!({"hp_hz": 0.0}),
            serde_json::json!({"stages": []}),
        ] {
            let mut overrides = HashMap::new();
            post(&mut overrides, fields.clone());
            let stored = overrides.get("node-a").expect("override stored");
            assert!(stored.effective_stages().is_empty(), "{fields}");
        }
    }
}
