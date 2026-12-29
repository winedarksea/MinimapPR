"""A smoke alarm heard together with a louder-scoring bird or animal call must
still raise the alarm alert, through the scanner, composite, entity reporting and
default rules. Only the bird model is a stub."""

from __future__ import annotations

from pathlib import Path

import pytest

from minimappr.classifiers import factory
from minimappr.classifiers.composite import CompositeClassifier
from minimappr.classifiers.routing import CONTEXT_OMNI_CONTINUOUS
from minimappr.classifiers.temporal_alarm import T3_TEMPLATE, T4_TEMPLATE
from minimappr.config import Settings
from minimappr.core.omni_scan_classifier_binding import OmniScanClassifier
from tests.entity_alert_scene import COYOTE, entity_alert_scene
from tests.test_omni_scan_alarm_across_reads import _stream_with_alarms
from tests.test_omni_scan_new_audio import _scanner
from tests.test_omni_scanner import _StubClassifier

ALARM_RULE_ID = "temporal_alarm_alert"
BIRD_MODEL_CONFIDENCE = 0.99


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("template", "alarm_label"), [(T3_TEMPLATE, "alarm_t3"), (T4_TEMPLATE, "alarm_t4")], ids=["t3", "t4"]
)
async def test_a_smoke_alarm_alerts_although_the_bird_model_scores_higher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, template, alarm_label: str
) -> None:
    build_member = factory._build_member

    def build_member_with_stub_bird_model(spec, *args, **kwargs):
        if spec.member_id == "birdnet":
            return _StubClassifier(label=COYOTE, confidence=BIRD_MODEL_CONFIDENCE)
        return build_member(spec, *args, **kwargs)

    monkeypatch.setattr(factory, "_build_member", build_member_with_stub_bird_model)
    composite = factory.create_context_classifier(Settings(), CONTEXT_OMNI_CONTINUOUS)
    assert isinstance(composite, CompositeClassifier)

    scene = await entity_alert_scene(tmp_path)
    stream = _stream_with_alarms((14.0, template, 3))
    results: list = []
    scanner = _scanner(
        [stream], results, classifier=OmniScanClassifier(composite, owned_members=[], borrowed_member_ids=frozenset())
    )
    try:
        await stream.send(0, 30)
        await scanner.scan_once()
        (result,) = results
        member_confidences = {
            member["member_id"]: member["confidence"] for member in result.classification.features["ensemble"]
        }
        assert member_confidences["birdnet"] > member_confidences["t3t4_alarm"] > 0.0

        # The fusion node only takes scans of nodes it knows, and stores against their row.
        await scene.fusion.registry.upsert(result.node, last_seen_ns=result.end_time_ns)
        await scene.storage.upsert_node(result.node, last_seen_ns=result.end_time_ns)
        await scene.fusion.ingest_continuous_scan_result(result)
        await scene.settle()

        alerts = await scene.alerts(ALARM_RULE_ID)
        assert [alert["priority"] for alert in alerts] == ["high"], alarm_label
        detections = await scene.storage.list_detections(limit=10)
        assert [detection["label"] for detection in detections] == [alarm_label]
    finally:
        await scene.close()
