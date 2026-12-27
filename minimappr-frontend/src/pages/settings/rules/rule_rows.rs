//! The rules as they are being edited: one row per rule, with its own signals and the
//! texts of its numbers and payloads. Rows keep their identity, so typing in one rule
//! rebuilds neither its own inputs nor the other rules.

use super::candidate_score::{names_coyotes, CANDIDATE_SCORE_LABEL, CANDIDATE_SCORE_RULES};
use crate::api::{RuleAction, RuleModel};
use crate::components::draft::{not_saved, number_text, NumberDraft};
use crate::components::number_rules::NumberRules;
use leptos::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering};

const COOLDOWN: NumberRules = NumberRules::required().at_least(0.0);
/// Blank: the rule has no minimum.
const MIN_CONFIDENCE: NumberRules = NumberRules::optional().between(0.0, 1.0);

fn next_row_key() -> u64 {
    static NEXT_ROW_KEY: AtomicU64 = AtomicU64::new(0);
    NEXT_ROW_KEY.fetch_add(1, Ordering::Relaxed)
}

#[derive(Clone, Copy)]
pub struct ActionRow {
    pub key: u64,
    pub action: RwSignal<RuleAction>,
    pub payload_text: RwSignal<String>,
}

impl ActionRow {
    pub fn new(action: RuleAction) -> Self {
        let payload_text = serde_json::to_string_pretty(&action.payload).unwrap_or_else(|_| "{}".to_string());
        Self { key: next_row_key(), action: RwSignal::new(action), payload_text: RwSignal::new(payload_text) }
    }
}

pub fn parse_payload(text: &str) -> Result<serde_json::Value, String> {
    let payload: serde_json::Value =
        serde_json::from_str(text).map_err(|error| format!("payload is not valid JSON: {error}"))?;
    if payload.is_object() {
        Ok(payload)
    } else {
        Err("payload must be a JSON object".to_string())
    }
}

#[derive(Clone, Copy)]
pub struct RuleRow {
    pub key: u64,
    /// Everything but the parts below, which are typed as text or have rows of their own.
    pub rule: RwSignal<RuleModel>,
    pub cooldown_seconds: NumberDraft,
    pub min_confidence: NumberDraft,
    pub min_candidate_score: NumberDraft,
    pub actions: RwSignal<Vec<ActionRow>>,
}

impl RuleRow {
    pub fn new(rule: RuleModel) -> Self {
        let number = |label, rules, stored| NumberDraft::starting_with(label, rules, &number_text(stored));
        Self {
            key: next_row_key(),
            cooldown_seconds: number("Cooldown seconds", COOLDOWN, Some(rule.cooldown_seconds)),
            min_confidence: number("Minimum confidence", MIN_CONFIDENCE, rule.when.min_confidence),
            min_candidate_score: number(CANDIDATE_SCORE_LABEL, CANDIDATE_SCORE_RULES, rule.when.min_candidate_score),
            actions: RwSignal::new(rule.actions.iter().cloned().map(ActionRow::new).collect()),
            rule: RwSignal::new(rule),
        }
    }

    fn rule_to_send(self) -> Result<RuleModel, Vec<String>> {
        let mut rule = self.rule.get_untracked();
        let mut problems = Vec::new();
        let mut read = |draft: NumberDraft| {
            draft.value_to_send().unwrap_or_else(|problem| {
                problems.push(problem);
                None
            })
        };
        let cooldown_seconds = read(self.cooldown_seconds);
        rule.when.min_confidence = read(self.min_confidence);
        // Its field is hidden on other rules, so nobody could correct it there.
        rule.when.min_candidate_score = names_coyotes(&rule).then(|| read(self.min_candidate_score)).flatten();
        rule.cooldown_seconds = cooldown_seconds.unwrap_or(rule.cooldown_seconds);
        rule.actions.clear();
        for (index, row) in self.actions.get_untracked().into_iter().enumerate() {
            let mut action = row.action.get_untracked();
            match row.payload_text.with_untracked(|text| parse_payload(text)) {
                Ok(payload) => action.payload = payload,
                Err(problem) => problems.push(format!("action {}: {problem}", index + 1)),
            }
            rule.actions.push(action);
        }
        if problems.is_empty() {
            return Ok(rule);
        }
        Err(problems.into_iter().map(|problem| format!("Rule {}: {problem}", rule.id)).collect())
    }
}

pub fn rows_of(rules: Vec<RuleModel>) -> Vec<RuleRow> {
    rules.into_iter().map(RuleRow::new).collect()
}

/// The rules as typed, or all that is wrong with them. Marks the wrong fields.
pub fn rules_to_send(rows: &[RuleRow]) -> Result<Vec<RuleModel>, String> {
    let mut rules = Vec::new();
    let mut problems = Vec::new();
    for row in rows {
        match row.rule_to_send() {
            Ok(rule) => rules.push(rule),
            Err(found) => problems.extend(found),
        }
    }
    if problems.is_empty() { Ok(rules) } else { Err(not_saved(&problems)) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn coyote_rule() -> RuleModel {
        let mut rule = RuleModel { id: "coyotes".to_string(), cooldown_seconds: 60.0, ..RuleModel::default() };
        rule.when.labels = vec!["Coyote".to_string()];
        rule.when.min_confidence = Some(0.5);
        rule.when.min_candidate_score = Some(0.2);
        rule
    }

    #[test]
    fn untouched_rules_are_sent_unchanged() {
        Owner::new().with(|| {
            let rules = vec![coyote_rule(), RuleModel { id: "other".to_string(), ..RuleModel::default() }];
            assert_eq!(rules_to_send(&rows_of(rules.clone())), Ok(rules));
        });
    }

    #[test]
    fn a_blank_minimum_is_none_and_a_blank_cooldown_is_a_problem() {
        Owner::new().with(|| {
            let row = RuleRow::new(coyote_rule());
            row.min_confidence.text().change(String::new());
            assert_eq!(rules_to_send(&[row]).unwrap()[0].when.min_confidence, None);
            for broken in ["", "-", "abc", "1e999", "-1"] {
                row.cooldown_seconds.text().change(broken.to_string());
                let problem = rules_to_send(&[row]).unwrap_err();
                assert!(problem.contains("Rule coyotes: Cooldown seconds"), "{problem}");
            }
            row.cooldown_seconds.text().change("0".to_string());
            row.min_confidence.text().change("abc".to_string());
            assert!(rules_to_send(&[row]).is_err(), "unreadable is not the same as no minimum");
        });
    }

    #[test]
    fn a_hidden_coyote_score_does_not_block_the_save() {
        Owner::new().with(|| {
            let row = RuleRow::new(coyote_rule());
            row.min_candidate_score.text().change("abc".to_string());
            assert!(rules_to_send(&[row]).is_err());
            row.rule.update(|rule| rule.when.labels.clear());
            assert_eq!(rules_to_send(&[row]).unwrap()[0].when.min_candidate_score, None);
        });
    }

    #[test]
    fn a_broken_payload_is_reported_not_dropped() {
        Owner::new().with(|| {
            let row = RuleRow::new(coyote_rule());
            let action = row.actions.get_untracked()[0];
            action.payload_text.set("{\"node_id\": ".to_string());
            assert!(rules_to_send(&[row]).unwrap_err().contains("action 1: payload is not valid JSON"));
            action.payload_text.set("[1]".to_string());
            assert!(rules_to_send(&[row]).unwrap_err().contains("must be a JSON object"));
            action.payload_text.set("{\"node_id\": \"cam\"}".to_string());
            assert_eq!(rules_to_send(&[row]).unwrap()[0].actions[0].payload["node_id"], "cam");
        });
    }
}
