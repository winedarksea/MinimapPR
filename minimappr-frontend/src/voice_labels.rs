//! Which labels are people's voices. The names come from the server's list
//! (`core/voice_label_names.py`); `tests/test_voice_label_names.py` compares the two.

use serde::Deserialize;
use std::collections::HashSet;
use std::sync::LazyLock;

#[derive(Deserialize)]
struct VoiceLabelNames {
    voice_labels: HashSet<String>,
    voice_label_categories: HashSet<String>,
    human_category_labels_without_voice: HashSet<String>,
}

static NAMES: LazyLock<VoiceLabelNames> =
    LazyLock::new(|| serde_json::from_str(include_str!("voice_labels.json")).expect("voice_labels.json"));

/// The rule of the review queue (`storage/review_queue_scope.py`).
pub fn is_voice(label: Option<&str>, category: Option<&str>) -> bool {
    let Some(label) = label.map(|label| label.trim().to_ascii_lowercase()) else {
        return false;
    };
    let category = category.unwrap_or_default().trim().to_ascii_lowercase();
    NAMES.voice_labels.contains(&label)
        || label.contains("speech")
        || (NAMES.voice_label_categories.contains(&category)
            && !NAMES.human_category_labels_without_voice.contains(&label))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voices_are_told_by_name_or_category_and_animals_are_not_among_them() {
        let voices = [("Choir", "unknown"), (" SPEECH ", "unknown"), ("Speech-like", ""), ("New voice", "human")];
        for (label, category) in voices {
            assert!(is_voice(Some(label), Some(category)), "{label}");
        }
        let others = [("Ruby-throated Hummingbird", "wildlife"), ("Coyote", "wildlife"), ("Chainsaw", "human"), ("Whoop", "unknown")];
        for (label, category) in others {
            assert!(!is_voice(Some(label), Some(category)), "{label}");
        }
        assert!(!is_voice(None, Some("human")));
    }
}
