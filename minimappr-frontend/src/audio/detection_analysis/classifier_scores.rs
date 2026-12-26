//! What a record says about its classifier scores, and which classifier gave each.
//!
//! The server merges the scores of all classifiers into one map (`classifiers/composite.py`,
//! `classifiers/chaining.py`): `label` for the first classifier, `member:label` for the others.
//! The first one is named only in the feature summary.

use serde_json::Value;
use std::collections::BTreeMap;

/// `null` stands for a score that JSON cannot hold (NaN).
pub(super) type ScoresByKey = BTreeMap<String, Option<f64>>;

const SCORE_AT_CALL_TIME_ORIGIN: &str = "highest score at the time of this call";
const UNKNOWN_CLASSIFIER_ORIGIN: &str = "classifier not recorded";
const ORIGIN_SEPARATOR: &str = " › ";

#[derive(Clone, Debug, PartialEq)]
pub(super) struct ClassifierScore {
    pub(super) label: String,
    pub(super) score: Option<f64>,
    pub(super) origin: String,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum ClassifierScoreEvidence {
    NotRecorded,
    /// The classification timed out or failed; the server then stores an empty map.
    ClassificationInterrupted { reason: String },
    KnownEmpty,
    /// Highest first.
    Scored(Vec<ClassifierScore>),
}

pub(super) fn classifier_score_evidence(
    scores: Option<&ScoresByKey>,
    feature_summary: Option<&Value>,
) -> ClassifierScoreEvidence {
    let Some(scores) = scores else {
        return ClassifierScoreEvidence::NotRecorded;
    };
    if scores.is_empty() {
        return match interruption_reason(feature_summary) {
            Some(reason) => ClassifierScoreEvidence::ClassificationInterrupted { reason },
            None => ClassifierScoreEvidence::KnownEmpty,
        };
    }
    let first_classifier = first_classifier_name(scores, feature_summary);
    let mut scored: Vec<ClassifierScore> = scores
        .iter()
        .map(|(key, score)| {
            let (members, label) = split_score_key(key);
            let origin = if !members.is_empty() {
                members.join(ORIGIN_SEPARATOR)
            } else if is_time_bound_label(feature_summary, label) {
                SCORE_AT_CALL_TIME_ORIGIN.to_string()
            } else {
                first_classifier.clone().unwrap_or_else(|| UNKNOWN_CLASSIFIER_ORIGIN.to_string())
            };
            ClassifierScore { label: label.to_string(), score: *score, origin }
        })
        .collect();
    let rank = |entry: &ClassifierScore| entry.score.unwrap_or(f64::NEG_INFINITY);
    scored.sort_by(|left, right| rank(right).total_cmp(&rank(left)));
    ClassifierScoreEvidence::Scored(scored)
}

/// `core/classification.py` writes these reasons when it gives up on a clip.
fn interruption_reason(feature_summary: Option<&Value>) -> Option<String> {
    match text_feature(feature_summary, "reason")? {
        "classification_timeout" => Some("it took too long".to_string()),
        "classification_error" => Some(match text_feature(feature_summary, "error_type") {
            Some(error_type) => format!("it failed with {error_type}"),
            None => "it failed".to_string(),
        }),
        _ => None,
    }
}

fn text_feature<'a>(feature_summary: Option<&'a Value>, name: &str) -> Option<&'a str> {
    feature_summary?.get(name)?.as_str()
}

/// "yamnet:drone_head:ambient" is `ambient` by `drone_head` inside `yamnet`. Member ids are
/// identifiers, so a colon in a label with spaces or capitals before it splits nothing.
fn split_score_key(key: &str) -> (Vec<&str>, &str) {
    let mut members = Vec::new();
    let mut rest = key;
    while let Some((member, after)) = rest.split_once(':') {
        if !is_member_id(member) || after.is_empty() {
            break;
        }
        members.push(member);
        rest = after;
    }
    (members, rest)
}

fn is_member_id(text: &str) -> bool {
    !text.is_empty() && text.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '_' | '-' | '.'))
}

/// `core/time_bound_label_fanout.py` adds these without a prefix, whichever classifier gave them.
fn is_time_bound_label(feature_summary: Option<&Value>, label: &str) -> bool {
    feature_summary
        .and_then(|features| features.get("time_bound_labels"))
        .and_then(Value::as_array)
        .is_some_and(|bound| bound.iter().any(|entry| entry.get("label").and_then(Value::as_str) == Some(label)))
}

/// Who gave the scores without a prefix. `None` when the record does not tell.
fn first_classifier_name(scores: &ScoresByKey, feature_summary: Option<&Value>) -> Option<String> {
    let has_prefixed_scores =
        |member: &str| scores.keys().any(|key| split_score_key(key).0.first() == Some(&member));
    let ensemble = feature_summary.and_then(|features| features.get("ensemble")).and_then(Value::as_array);
    let candidate = match ensemble {
        Some(members) => members.first().and_then(|member| member.get("member_id")).and_then(Value::as_str),
        // A single classifier: its model, or the winner unless that is a later stage.
        None => text_feature(feature_summary, "model").or_else(|| text_feature(feature_summary, "winner_member")),
    };
    // Prefixed scores belong to another than the first, whose own run then failed.
    candidate.filter(|name| !name.is_empty() && !has_prefixed_scores(name)).map(str::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn evidence(scores: Value, features: Value) -> ClassifierScoreEvidence {
        let scores: Option<ScoresByKey> = serde_json::from_value(scores).unwrap();
        classifier_score_evidence(scores.as_ref(), Some(&features))
    }

    fn origins(scores: Value, features: Value) -> Vec<(String, String)> {
        match evidence(scores, features) {
            ClassifierScoreEvidence::Scored(scores) => scores.into_iter().map(|s| (s.label, s.origin)).collect(),
            other => panic!("no scores: {other:?}"),
        }
    }

    fn pair(label: &str, origin: &str) -> (String, String) {
        (label.to_string(), origin.to_string())
    }

    #[test]
    fn missing_empty_and_interrupted_are_three_answers() {
        assert_eq!(evidence(Value::Null, json!({})), ClassifierScoreEvidence::NotRecorded);
        assert_eq!(evidence(json!({}), json!({"model": "yamnet"})), ClassifierScoreEvidence::KnownEmpty);
        assert_eq!(
            evidence(json!({}), json!({"reason": "classification_error", "error_type": "OSError"})),
            ClassifierScoreEvidence::ClassificationInterrupted { reason: "it failed with OSError".to_string() }
        );
        assert_eq!(classifier_score_evidence(Some(&ScoresByKey::new()), None), ClassifierScoreEvidence::KnownEmpty);
    }

    #[test]
    fn ensemble_scores_name_their_member() {
        assert_eq!(
            origins(
                json!({"Bird": 0.7, "birdnet:Robin": 0.9, "yamnet:drone_head:ambient": 0.1}),
                json!({"ensemble": [{"member_id": "yamnet_first"}, {"member_id": "birdnet"}], "winner_member": "birdnet"}),
            ),
            [pair("Robin", "birdnet"), pair("Bird", "yamnet_first"), pair("ambient", "yamnet › drone_head")]
        );
    }

    #[test]
    fn an_added_time_bound_label_is_not_credited_to_the_first_classifier() {
        assert_eq!(
            origins(
                json!({"Bird": 0.7, "Robin": 0.9, "birdnet:Robin": 0.8}),
                json!({"ensemble": [{"member_id": "yamnet"}], "time_bound_labels": [{"label": "Robin"}]}),
            ),
            [pair("Robin", SCORE_AT_CALL_TIME_ORIGIN), pair("Robin", "birdnet"), pair("Bird", "yamnet")]
        );
    }

    #[test]
    fn a_winning_stage_is_not_credited_with_the_base_scores() {
        let scores = json!({"Engine": 0.4, "drone_head:drone": 0.9});
        assert_eq!(
            origins(scores.clone(), json!({"model": "yamnet", "winner_member": "drone_head"}))[1],
            pair("Engine", "yamnet")
        );
        assert_eq!(
            origins(scores, json!({"winner_member": "drone_head"}))[1],
            pair("Engine", UNKNOWN_CLASSIFIER_ORIGIN)
        );
    }

    #[test]
    fn unreadable_scores_come_last_and_a_label_keeps_its_colon() {
        assert_eq!(
            origins(json!({"Odd": null, "Music: soft": 0.2}), json!({"winner_member": "yamnet"})),
            [pair("Music: soft", "yamnet"), pair("Odd", "yamnet")]
        );
    }
}
