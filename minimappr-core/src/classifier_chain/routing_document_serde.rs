//! Deserializers reproducing routing.py's lenient reads (`x or default`,
//! labels as a string or a list) so a document the server accepts parses
//! here to the same values.

use std::collections::BTreeSet;

use serde::{Deserialize, Deserializer};

use super::routing_document::ROUTING_SCHEMA_VERSION;

pub(super) fn routing_schema_version() -> u32 {
    ROUTING_SCHEMA_VERSION
}

/// routing.py `int(raw.get("version", 1))`: an absent version is 1. The
/// value is kept as given so validation can reject anything but 1.
pub(super) fn deserialize_version<'de, D: Deserializer<'de>>(deserializer: D) -> Result<u32, D::Error> {
    Ok(Option::<u32>::deserialize(deserializer)?.unwrap_or(ROUTING_SCHEMA_VERSION))
}

/// JSON null reads as the type's default (routing.py `value or default`).
pub(super) fn deserialize_null_as_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de> + Default,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

pub(super) fn default_chain_score_weight() -> f64 {
    1.0
}

/// routing.py `float(item.get("score_weight", 1.0) or 1.0)`: absent, null
/// *and 0* all read as 1.0. Mirrored so both sides weight a chain the same.
pub(super) fn deserialize_chain_score_weight<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
    let value = Option::<f64>::deserialize(deserializer)?;
    Ok(value.filter(|weight| *weight != 0.0).unwrap_or_else(default_chain_score_weight))
}

#[derive(Deserialize)]
#[serde(untagged)]
enum LabelSetInput {
    Single(String),
    Many(Vec<String>),
}

/// routing.py `_to_label_set`: one string or a list, stripped, lowercased,
/// empties dropped.
pub(super) fn deserialize_label_set<'de, D: Deserializer<'de>>(deserializer: D) -> Result<BTreeSet<String>, D::Error> {
    let raw_labels = match Option::<LabelSetInput>::deserialize(deserializer)? {
        None => Vec::new(),
        Some(LabelSetInput::Single(label)) => vec![label],
        Some(LabelSetInput::Many(labels)) => labels,
    };
    Ok(raw_labels
        .into_iter()
        .map(|label| label.trim().to_lowercase())
        .filter(|label| !label.is_empty())
        .collect())
}
