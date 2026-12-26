//! The minimum candidate score of a rule: how sure BirdNET is that a coyote label is one.

use crate::api::RuleModel;
use leptos::prelude::*;

const CANDIDATE_SCORE_NOTE: &str =
    "0 to 1. Coyote calls that have a score are judged by it instead of by minimum confidence.";

pub fn candidate_score_error(rule: &RuleModel) -> Option<String> {
    rule.when
        .min_candidate_score
        .filter(|score| !(0.0..=1.0).contains(score))
        .map(|_| {
            format!(
                "Rule {} minimum coyote score must be between 0 and 1",
                rule.id
            )
        })
}

/// The score is a coyote's: the server refuses it on rules that do not name coyotes.
pub fn names_coyotes(rule: &RuleModel) -> bool {
    rule.when
        .labels
        .iter()
        .any(|label| label.trim().eq_ignore_ascii_case("coyote"))
}

/// Empty means no minimum.
fn parse_score(text: &str) -> Option<f64> {
    text.trim().parse::<f64>().ok()
}

#[component]
pub fn MinCandidateScoreField(rules: RwSignal<Vec<RuleModel>>, index: usize) -> impl IntoView {
    let applies =
        Memo::new(move |_| rules.with(|items| items.get(index).is_some_and(names_coyotes)));
    view! {
        <Show when=move || applies.get()>
        <label>"Minimum coyote score"
            <input
                type="number"
                min="0"
                max="1"
                step="0.01"
                class="settings-field-input"
                prop:value=move || rules.with(|items| {
                    items
                        .get(index)
                        .and_then(|rule| rule.when.min_candidate_score)
                        .map(|value| value.to_string())
                        .unwrap_or_default()
                })
                on:input=move |event| {
                    let score = parse_score(&event_target_value(&event));
                    rules.update(|items| {
                        if let Some(rule) = items.get_mut(index) {
                            rule.when.min_candidate_score = score;
                        }
                    });
                }
            />
            <small class="muted">{CANDIDATE_SCORE_NOTE}</small>
        </label>
        </Show>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_score_survives_loading_and_saving_and_an_old_rule_has_none() {
        let saved = r#"{"id":"coyote_alert","when":{"min_candidate_score":0.2}}"#;
        let rule: RuleModel = serde_json::from_str(saved).unwrap();
        let sent = serde_json::to_value(&rule).unwrap();
        assert_eq!(sent["when"]["min_candidate_score"], 0.2);

        let old: RuleModel = serde_json::from_str(r#"{"id":"old","when":{}}"#).unwrap();
        assert_eq!(old.when.min_candidate_score, None);
        // Sent as null, which tells the server that this page knows the field.
        let sent = serde_json::to_value(&old).unwrap();
        assert!(sent["when"]
            .as_object()
            .unwrap()
            .contains_key("min_candidate_score"));
    }

    #[test]
    fn only_scores_between_0_and_1_are_accepted() {
        let mut rule = RuleModel {
            id: "coyote_alert".to_string(),
            ..RuleModel::default()
        };
        for (score, accepted) in [(None, true), (Some(0.2), true), (Some(1.1), false)] {
            rule.when.min_candidate_score = score;
            assert_eq!(candidate_score_error(&rule).is_none(), accepted);
        }
        assert_eq!(parse_score(" "), None);
        assert!(!names_coyotes(&rule));
        rule.when.labels = vec!["fox".to_string(), " Coyote".to_string()];
        assert!(names_coyotes(&rule));
        assert_eq!(parse_score("0.25"), Some(0.25));
    }
}
