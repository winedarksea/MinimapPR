//! The minimum candidate score of a rule: how sure BirdNET is that a coyote label is one.

use crate::api::RuleModel;
use crate::components::draft::NumberDraft;
use crate::components::number_field::NumberField;
use crate::components::number_rules::NumberRules;
use leptos::prelude::*;

pub const CANDIDATE_SCORE_LABEL: &str = "Minimum coyote score";
/// Blank: the rule has no minimum.
pub const CANDIDATE_SCORE_RULES: NumberRules = NumberRules::optional().between(0.0, 1.0);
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

#[component]
pub fn MinCandidateScoreField(rule: RwSignal<RuleModel>, score: NumberDraft) -> impl IntoView {
    let applies = Memo::new(move |_| rule.with(names_coyotes));
    view! {
        <Show when=move || applies.get()>
            <label>{CANDIDATE_SCORE_LABEL}
                <NumberField draft=score class="settings-field-input" placeholder="no minimum" />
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
        assert_eq!(CANDIDATE_SCORE_RULES.parse(" "), Ok(None));
        assert!(!names_coyotes(&rule));
        rule.when.labels = vec!["fox".to_string(), " Coyote".to_string()];
        assert!(names_coyotes(&rule));
        assert_eq!(CANDIDATE_SCORE_RULES.parse("0.25"), Ok(Some(0.25)));
        assert!(CANDIDATE_SCORE_RULES.parse("abc").is_err());
    }
}
