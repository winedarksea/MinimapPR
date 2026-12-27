"""A rule whose destination nobody serves must not say that it told somebody."""

from __future__ import annotations

import logging

import pytest

from minimappr.core.rule_action_handlers import NoSenderRuleActionHandler
from minimappr.interfaces import ActionDescriptor
from tests.effector_test_helpers import heard_detection
from tests.test_effector_pipeline_isolation import scene  # noqa: F401


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("destination", "reason"),
    [
        ("webhook", "no webhook sender is set up"),
        ("mqtt", "no mqtt sender is set up; the destination for Home Assistant is hass"),
        ("hass", "no hass sender is set up"),
        ("cop", None),
        ("log", None),
    ],
)
async def test_only_a_destination_with_a_sender_counts_as_delivered(scene, destination: str, reason) -> None:  # noqa: F811
    fusion, _, storage, _, _ = scene
    action = ActionDescriptor(
        action_type="alert", destination=destination, priority="normal", payload={"url": "http://127.0.0.1:9/closed"}
    )
    await fusion._dispatch_rule_action(descriptor=action, rule_id="r1", detection=heard_detection(), track=None)
    (alert,) = await storage.list_alerts(limit=10)
    assert alert["status"] == ("sent" if reason is None else "action_failed")
    assert (alert["payload"]["delivered"], alert["payload"].get("error")) == (reason is None, reason)


@pytest.mark.asyncio
async def test_a_rule_that_fires_often_is_logged_once_until_something_changes(caplog, monkeypatch) -> None:
    now = [1000.0]
    monkeypatch.setattr("minimappr.core.rule_action_handlers.time.monotonic", lambda: now[0])
    handler = NoSenderRuleActionHandler(repeat_warning_after_seconds=60.0)

    async def _warnings(rule_id: str, destination: str, times: int = 3) -> int:
        caplog.clear()
        action = ActionDescriptor(action_type="alert", destination=destination, priority="normal", payload={})
        for _ in range(times):
            assert (await handler.handle(action, rule_id=rule_id))["delivered"] is False
        return sum(record.levelno == logging.WARNING for record in caplog.records)

    caplog.set_level(logging.DEBUG)
    assert await _warnings("r1", "webhook") == 1
    assert await _warnings("r1", "webhook") == 0
    assert await _warnings("r2", "webhook") == 1
    assert await _warnings("r1", "mqtt") == 1
    now[0] += 61.0
    assert await _warnings("r1", "webhook") == 1
    assert len(handler._warned_monotonic) == 1, "the others are forgotten"
