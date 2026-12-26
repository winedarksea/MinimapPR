"""One-node scene driving real renders through FusionNode to stored alerts (entity reporting on)."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from minimappr.api.rust_dsp_manifests import LocalizedClassifierRenderRequest
from minimappr.classifiers.heuristic import HeuristicClassifier
from minimappr.config import Settings
from minimappr.core.audio_buffer import MultiSensorBuffer
from minimappr.core.fusion_node import FusionNode
from minimappr.core.geo import LocalCoordinateFrame
from minimappr.core.localization import LocalizationEngine
from minimappr.core.node_registry import NodeRegistry
from minimappr.core.tracking import TrackManager
from minimappr.core.zones import ZoneMatcher
from minimappr.models import (
    ClassificationResult,
    GeoPoint,
    NodeSpec,
    NodeType,
)
from minimappr.storage.db import Storage
from tests.bird_entity_helpers import seconds

SAMPLE_RATE_HZ = 48_000
GRACE_SECONDS = 0.05
GRACE_WAIT_SECONDS = 0.25
TEST_TIMEOUT_SECONDS = 5.0
# Longer than any test: the window never ends by itself.
LONG_GRACE_SECONDS = 60.0
COYOTE = "coyote"
COYOTE_ALERT = "coyote_alert"
NODE_POSITION_M = (0.0, 0.0, 0.0)
DEN_M = (6.0, 12.0, 1.0)
FAR_DEN_M = (-40.0, -35.0, 1.0)
FIX_COVARIANCE_M2 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


@dataclass
class EntityAlertScene:
    fusion: FusionNode
    storage: Storage
    live_payloads: list[dict] = field(default_factory=list)

    async def hear(
        self,
        at_s: float,
        *,
        confidence: float = 0.9,
        position_m: tuple[float, float, float] | None = None,
        label: str = COYOTE,
        range_projection_mode: str = "range_refined",
        settle: bool = True,
        audio: np.ndarray | None = None,
        extra_scores: dict[str, float] | None = None,
        features: dict | None = None,
    ) -> None:
        """One classified call; no position = heard but not localized."""
        localized = position_m is not None
        if audio is None:
            audio = np.random.default_rng(19).normal(0.0, 0.3, SAMPLE_RATE_HZ).astype(np.float32)
        await self.fusion.ingest_localized_render(
            LocalizedClassifierRenderRequest(
                manifest_id=f"manifest-{at_s}-{localized}",
                node=NodeSpec(id="den-node", node_type=NodeType.SIRITH_TETRA, position_m=NODE_POSITION_M),
                event_time_ns=seconds(at_s),
                sample_rate_hz=SAMPLE_RATE_HZ,
                decoded_audio=audio,
                localization_position_m=position_m or NODE_POSITION_M,
                localization_confidence=0.8 if localized else 0.3,
                localization_gdop=1.0,
                localization_position_covariance_m2=FIX_COVARIANCE_M2 if localized else None,
                localization_range_observability=1.0 if localized else None,
                localization_range_projection_mode=range_projection_mode if localized else None,
                reporting_modality="localized" if localized else "omni",
                authoritative_classification=ClassificationResult(
                    label=label, confidence=confidence, scores={label: confidence, **(extra_scores or {})},
                    features=features or {},
                ),
            )
        )
        if settle:
            await self.settle()

    async def settle(self) -> None:
        await self.fusion._rules_queue.join()
        await self.fusion.absorbed_call_rules.join()
        await self.fusion.alert_evidence.clips.join()

    async def end_grace(self) -> None:
        await asyncio.sleep(GRACE_WAIT_SECONDS)

    async def alerts(self, rule_id: str = COYOTE_ALERT) -> list[dict]:
        """Oldest first; the ``cop`` action only, so one firing is one row."""
        await self.fusion.alert_evidence.clips.join()
        rows = await self.storage.list_alerts(limit=100)
        return [row for row in reversed(rows) if row["rule_id"] == rule_id and row["destination"] == "cop"]

    async def queue_unlocalized_call(self, at_s: float, *, confidence: float) -> None:
        """An absorbed call that waits for ``evaluate_queued_calls``."""
        await self.fusion.absorbed_call_rules.stop(drain_timeout_seconds=TEST_TIMEOUT_SECONDS)
        await self.hear(at_s, confidence=confidence, settle=False)

    async def evaluate_queued_calls(self) -> None:
        self.fusion.absorbed_call_rules.start()
        await self.settle()

    def expire_cooldowns(self) -> None:
        self.fusion.rules_engine._last_fire_ns.clear()

    async def close(self) -> None:
        await self.fusion.stop()
        await self.storage.close()


def modality_rule(rule_id: str, modalities: list[str], *, min_confidence: float = 0.5) -> dict:
    return {
        "id": rule_id,
        "when": {"labels": [COYOTE], "reporting_modalities": modalities, "min_confidence": min_confidence},
        "actions": [{"type": "alert", "destination": "cop"}],
    }


# One rule per localization choice of the web UI.
CHOICE_RULES = [
    modality_rule("any", []),
    modality_rule("localized_only", ["localized"]),
    modality_rule("not_localized_only", ["omni"]),
]


async def entity_alert_scene(tmp_path: Path, *, rules: list[dict] | None = None, **overrides) -> EntityAlertScene:
    """Default rules unless *rules* is given."""
    rules_path = tmp_path / "rules.json"
    if rules is not None:
        rules_path.write_text(json.dumps({"rules": rules}), encoding="utf-8")
    settings = Settings(
        **{
            "db_path": tmp_path / "alerts.db",
            "snippet_dir": tmp_path / "snippets",
            "rules_config_path": rules_path,
            "snippet_retention_seconds": 0,
            "fusion_worker_count": 1,
            "stt_enabled": False,
            "omni_scan_enabled": False,
            "entity_notification_grace_seconds": GRACE_SECONDS,
            # Would store clips no test asked for; tests of the random sample turn it on.
            "coyote_random_clips_per_night": 0,
            **overrides,
        }
    )
    settings.snippet_dir.mkdir(parents=True, exist_ok=True)
    storage = Storage(settings.db_path)
    await storage.initialize()
    live_payloads: list[dict] = []

    async def live_callback(payload: dict) -> None:
        live_payloads.append(payload)

    fusion = FusionNode(
        settings=settings,
        registry=NodeRegistry(),
        buffer=MultiSensorBuffer(max_duration_seconds=2.0),
        localizer=LocalizationEngine(max_tau_s=0.03),
        classifier=HeuristicClassifier(),
        tracker=TrackManager(settings),
        storage=storage,
        live_callback=live_callback,
        coordinate_frame=LocalCoordinateFrame(origin=GeoPoint(lat=37.0, lon=-122.0, alt_m=0.0), mode="flat"),
        zone_matcher=ZoneMatcher(storage=storage),
    )
    await fusion.start()
    return EntityAlertScene(fusion=fusion, storage=storage, live_payloads=live_payloads)
