"""Conditions that builtin rules gained after an operator's rules file was saved.

A saved ``coyote_alert`` without ``min_candidate_score`` reads as if it had the default
one. Only a missing key counts: ``null`` is an operator who removed it. The file itself is
not rewritten until the rules are saved, so an older server still reads it.
"""

from __future__ import annotations

from typing import Any

from minimappr.core.coyote_candidate_config import DEFAULT_COYOTE_LABEL_MIN_SCORE

MIN_CANDIDATE_SCORE_KEY = "min_candidate_score"
COYOTE_ALERT_RULE_ID = "coyote_alert"


def with_conditions_added_since_saved(raw_rule: dict[str, Any]) -> dict[str, Any]:
    conditions = raw_rule.get("when")
    if str(raw_rule.get("id") or "").strip() != COYOTE_ALERT_RULE_ID or not isinstance(conditions, dict):
        return raw_rule
    if MIN_CANDIDATE_SCORE_KEY in conditions:
        return raw_rule
    return {**raw_rule, "when": {**conditions, MIN_CANDIDATE_SCORE_KEY: DEFAULT_COYOTE_LABEL_MIN_SCORE}}


def with_conditions_the_client_does_not_know(
    raw_rule: dict[str, Any], *, sent_conditions: set[str], saved_rules: list[dict[str, Any]]
) -> dict[str, Any]:
    """A web page from before the field existed sends every rule back without it: keep the saved value."""
    if MIN_CANDIDATE_SCORE_KEY in sent_conditions:
        return raw_rule
    saved_by_id = {saved["id"]: saved["when"].get(MIN_CANDIDATE_SCORE_KEY) for saved in saved_rules}
    saved_value = saved_by_id.get(str(raw_rule["id"]).strip())
    return {**raw_rule, "when": {**raw_rule["when"], MIN_CANDIDATE_SCORE_KEY: saved_value}}
