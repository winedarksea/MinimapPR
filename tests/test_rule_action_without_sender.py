"""A rule whose destination nobody serves must not say that it told somebody."""

from __future__ import annotations

import pytest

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
