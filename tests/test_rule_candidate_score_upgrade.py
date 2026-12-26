"""``min_candidate_score``: saved rules, the web page and an upgrade of the saved coyote alert."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from minimappr import main
from minimappr.core.rules import ConfigRuleEngine
from minimappr.models import RulesConfigUpdate

ALERT = [{"type": "alert", "destination": "cop"}]


def _saved(path: Path, when: dict, *, rule_id: str = "coyote_alert") -> Path:
    rules = [{"id": rule_id, "when": {"labels": ["coyote"], **when}, "actions": ALERT}]
    path.write_text(json.dumps({"rules": rules}), encoding="utf-8")
    return path


def _in_force(path: Path) -> float | None:
    """The engine and the rules page must agree."""
    (rule,) = ConfigRuleEngine(path).rules()
    ((shown,), source) = main._rules_config_payload_from_file(path)
    assert source == "file"
    assert shown["when"]["min_candidate_score"] == rule.condition.min_candidate_score
    return rule.condition.min_candidate_score


@pytest.mark.parametrize(
    ("when", "rule_id", "expected"),
    [
        ({"min_confidence": 0.4}, "coyote_alert", 0.2),  # saved before the field existed
        ({"min_candidate_score": None}, "coyote_alert", None),  # removed on purpose
        ({"min_candidate_score": 0.5}, "coyote_alert", 0.5),
        ({"min_confidence": 0.4}, "my_rule", None),
    ],
)
def test_only_a_coyote_alert_saved_before_the_field_existed_gets_the_default(tmp_path, when, rule_id, expected) -> None:
    path = _saved(tmp_path / "rules.json", when, rule_id=rule_id)
    before = path.read_bytes()
    assert _in_force(path) == expected
    assert path.read_bytes() == before  # an older server can still be put back


async def _put(path: Path, monkeypatch, when: dict) -> float | None:
    async def broadcast(event) -> None: ...

    state = SimpleNamespace(
        settings=SimpleNamespace(rules_config_path=path), live_hub=SimpleNamespace(broadcast=broadcast)
    )
    monkeypatch.setattr(main, "_require_state", lambda request: state)
    body = {"rules": [{"id": "coyote_alert", "when": {"labels": ["coyote"], **when}, "actions": ALERT}]}
    await main.put_rules_config(RulesConfigUpdate.model_validate(body), request=None)
    return _in_force(path)


async def test_a_page_that_does_not_know_the_field_does_not_remove_it(tmp_path, monkeypatch) -> None:
    path = _saved(tmp_path / "rules.json", {"min_candidate_score": 0.35})
    assert await _put(path, monkeypatch, {"min_confidence": 0.5}) == 0.35
    assert await _put(path, monkeypatch, {"min_candidate_score": 0.3}) == 0.3
    assert await _put(path, monkeypatch, {"min_candidate_score": None}) is None
    assert await _put(path, monkeypatch, {}) is None
