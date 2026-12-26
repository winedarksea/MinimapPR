"""``min_candidate_score`` in saved rules and in rules sent by a web page.

- A saved ``coyote_alert`` from before the field existed reads as if it had the default
  one. Only a missing key counts: ``null`` is an operator who removed it.
- The score is a coyote's, so the field belongs only to rules that name coyotes. The API
  refuses it elsewhere; in a saved file it is ignored with a warning, or the rule would
  never fire.

The file itself is not rewritten until the rules are saved, so an older server still reads it.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

from minimappr.classifiers.coyote_score import COYOTE_LABEL
from minimappr.core.coyote_candidate_config import DEFAULT_COYOTE_LABEL_MIN_SCORE

logger = logging.getLogger(__name__)

MIN_CANDIDATE_SCORE_KEY = "min_candidate_score"
COYOTE_ALERT_RULE_ID = "coyote_alert"


def names_coyotes(labels: Any) -> bool:
    if isinstance(labels, str):
        labels = [labels]
    return isinstance(labels, Iterable) and COYOTE_LABEL in {str(label).strip().lower() for label in labels}


def _with_min_candidate_score(raw_rule: dict[str, Any], value: Any) -> dict[str, Any]:
    return {**raw_rule, "when": {**raw_rule["when"], MIN_CANDIDATE_SCORE_KEY: value}}


def saved_rule_as_read_now(raw_rule: dict[str, Any]) -> dict[str, Any]:
    conditions = raw_rule.get("when")
    if not isinstance(conditions, dict):
        return raw_rule
    rule_id = str(raw_rule.get("id") or "").strip()
    if not names_coyotes(conditions.get("labels")):
        if conditions.get(MIN_CANDIDATE_SCORE_KEY) is None:
            return raw_rule
        logger.warning(
            "rule %s: %s ignored, it is a coyote score and the rule's labels do not name coyote",
            rule_id,
            MIN_CANDIDATE_SCORE_KEY,
        )
        return _with_min_candidate_score(raw_rule, None)
    if rule_id == COYOTE_ALERT_RULE_ID and MIN_CANDIDATE_SCORE_KEY not in conditions:
        return _with_min_candidate_score(raw_rule, DEFAULT_COYOTE_LABEL_MIN_SCORE)
    return raw_rule


def with_conditions_the_client_does_not_know(
    raw_rule: dict[str, Any], *, sent_conditions: set[str], saved_rules: list[dict[str, Any]]
) -> dict[str, Any]:
    """A web page from before the field existed sends every rule back without it: keep the saved value."""
    if MIN_CANDIDATE_SCORE_KEY in sent_conditions or not names_coyotes(raw_rule["when"]["labels"]):
        return raw_rule
    saved_by_id = {saved["id"]: saved["when"].get(MIN_CANDIDATE_SCORE_KEY) for saved in saved_rules}
    return _with_min_candidate_score(raw_rule, saved_by_id.get(str(raw_rule["id"]).strip()))


def candidate_score_errors(raw_rules: list[dict[str, Any]]) -> list[str]:
    return [
        f"rules[{index}] ({rule['id']}): {MIN_CANDIDATE_SCORE_KEY} is a coyote score; "
        "add the label coyote or leave it empty"
        for index, rule in enumerate(raw_rules)
        if rule["when"].get(MIN_CANDIDATE_SCORE_KEY) is not None and not names_coyotes(rule["when"].get("labels"))
    ]
