"""Wave 3 review wiring (use-case plan 3E): Python direct ingest's localization
worker clips a rate-limited continuous-source cadence solve and classifies it
under the ``continuous`` clip kind; the 3E Settings keys reach the flat config,
restart lists, sidecar env and validation. Off by default: a cadence fix is
released without classification, as before 3E."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from minimappr.api.classifier_render_clip_contract import ClassifierClipKind
from minimappr.classifiers.clip_kind_routing import ClipKindRoutedClassifier, current_classifier_clip_kind
from minimappr.classifiers.heuristic import HeuristicClassifier
from minimappr.config import Settings
from minimappr.core.audio_buffer import MultiSensorBuffer
from minimappr.core.continuous_classifier_clip_settings import (
    CONTINUOUS_CLASSIFIER_CLIP_SETTING_KEYS,
    continuous_classifier_clip_patch_errors,
)
from minimappr.core.fusion_node import FusionNode
from minimappr.core.geo import LocalCoordinateFrame
from minimappr.core.localization import LocalizationEngine
from minimappr.core.node_registry import NodeRegistry
from minimappr.core.python_ingest_continuous_classifier_clip import CLASSIFIER_CLIP_KIND_FEATURE_KEY
from minimappr.core.tracking import TrackManager
from minimappr.core.zones import ZoneMatcher
from minimappr.ingest_sidecar_runtime import build_ingest_sidecar_environment
from minimappr.models import GeoPoint
from minimappr.storage.db import Storage
from tests.test_continuous_classifier_clip import SAMPLE_RATE_HZ, _product


async def _ignore_live_payload(payload: dict) -> None:
    return None


async def _fusion(tmp_path: Path, **overrides) -> tuple[FusionNode, Storage]:
    settings = Settings(
        db_path=tmp_path / "wave3.db",
        snippet_dir=tmp_path / "snippets",
        snippet_retention_seconds=0,
        fusion_worker_count=1,
        **overrides,
    )
    storage = Storage(settings.db_path)
    await storage.initialize()
    fusion = FusionNode(
        settings=settings,
        registry=NodeRegistry(),
        buffer=MultiSensorBuffer(max_duration_seconds=settings.max_sensor_buffer_seconds),
        localizer=LocalizationEngine(max_tau_s=0.03),
        classifier=HeuristicClassifier(),
        tracker=TrackManager(settings),
        storage=storage,
        live_callback=_ignore_live_payload,
        coordinate_frame=LocalCoordinateFrame(origin=GeoPoint(lat=37.0, lon=-122.0, alt_m=0.0), mode="flat"),
        zone_matcher=ZoneMatcher(storage=storage),
    )
    return fusion, storage


class _ClipBuffer:
    async def get_synchronized_window_ending_at(self, *, sensor_ids, end_time_ns, window_seconds, sample_rate_hz):
        return {sensor_id: np.ones(int(round(window_seconds * sample_rate_hz)), dtype=np.float32) for sensor_id in sensor_ids}


async def _run_one_cadence_product(fusion: FusionNode, monkeypatch) -> tuple[list, list]:
    """Drive the localization worker with one cadence product; returns
    (enqueued products, released solve ids)."""
    product = _product()
    enqueued: list = []
    released: list = []

    async def localize(candidate):
        return product

    async def observe_localized_solve(**kwargs):
        return None

    async def enqueue(queue, item):
        enqueued.append(item)
        return True

    async def release(released_product):
        released.append(released_product)

    async def coverage(**kwargs):
        return True, []

    async def register(host, registered_product):
        return None

    async def significance(scored_product):
        return 0.0

    monkeypatch.setattr(fusion, "_localize_candidate", localize)
    monkeypatch.setattr(fusion, "_enqueue_stage", enqueue)
    monkeypatch.setattr(fusion, "_release_held_position_without_classification", release)
    monkeypatch.setattr(fusion, "_await_window_coverage", coverage)
    monkeypatch.setattr(fusion, "_score_classification_significance", significance)
    monkeypatch.setattr(fusion, "buffer", _ClipBuffer())
    monkeypatch.setattr("minimappr.core.fusion_node.register_python_ingest_call", register)
    monkeypatch.setattr(
        fusion._localization_seam_collaborators,
        "position_observation_sink",
        SimpleNamespace(observe_localized_solve=observe_localized_solve),
    )
    await fusion._localization_queue.put(product.candidate)
    await fusion._localization_queue.put(None)
    await fusion._localization_worker_loop(0)
    return enqueued, released


async def test_a_cadence_solve_is_released_unclassified_by_default(tmp_path: Path, monkeypatch) -> None:
    fusion, storage = await _fusion(tmp_path, localization_continuous_source_cadence_enabled=True)
    try:
        enqueued, released = await _run_one_cadence_product(fusion, monkeypatch)
        assert enqueued == []
        assert len(released) == 1
    finally:
        await storage.close()


async def test_a_clipped_cadence_solve_classifies_the_trailing_clip(tmp_path: Path, monkeypatch) -> None:
    fusion, storage = await _fusion(
        tmp_path, localization_continuous_source_cadence_enabled=True, classifier_continuous_clip_enabled=True
    )
    try:
        enqueued, released = await _run_one_cadence_product(fusion, monkeypatch)
        assert released == []
        assert len(enqueued) == 1
        clipped = enqueued[0]
        assert clipped.extra_classification_features[CLASSIFIER_CLIP_KIND_FEATURE_KEY] == "continuous"
        assert all(window.size == 2 * SAMPLE_RATE_HZ for window in clipped.classification_selected_windows.values())
    finally:
        await storage.close()


async def test_localized_classification_runs_under_the_product_clip_kind(tmp_path: Path, monkeypatch) -> None:
    fusion, storage = await _fusion(tmp_path)
    seen_clip_kinds: list[ClassifierClipKind] = []

    async def classify_call(host, product, *, default_classification):
        seen_clip_kinds.append(current_classifier_clip_kind())
        return None

    monkeypatch.setattr("minimappr.core.fusion_node.classify_python_ingest_call", classify_call)
    try:
        for cadence in (True, False):
            assert await fusion._classify_and_attribute_localized(_product(cadence=cadence)) is None
        assert seen_clip_kinds == [ClassifierClipKind.CONTINUOUS, ClassifierClipKind.SURVEY]
    finally:
        await storage.close()


def test_the_runtime_classifier_routes_by_clip_kind(monkeypatch, tmp_path: Path) -> None:
    from minimappr import main

    built: list[str] = []

    def fake_create(settings, contexts, routing=None):
        built.extend(contexts)
        return {context: HeuristicClassifier() for context in contexts}

    monkeypatch.setattr("minimappr.classifiers.factory.create_context_classifiers", fake_create)
    # An absent routing file means code defaults; Settings() alone would read a
    # checkout's git-ignored data/classifier_routing.json.
    absent_routing_path = tmp_path / "absent_classifier_routing.json"
    classifier = main._build_runtime_classifier(Settings(classifier_routing_config_path=absent_routing_path))
    assert isinstance(classifier, ClipKindRoutedClassifier)
    assert built == ["localized_render", "continuous_clip"]


def test_3e_keys_reach_flat_config_restart_lists_sidecar_env_and_validation() -> None:
    from minimappr.api import config_patch_restart_keys as restart_keys

    for key in CONTINUOUS_CLASSIFIER_CLIP_SETTING_KEYS:
        assert key in restart_keys.python_ingest_restart_required_keys(), key
        assert key in restart_keys.rust_ingest_restart_required_keys(), key
    environment = build_ingest_sidecar_environment(
        Settings(classifier_continuous_clip_enabled=True, classifier_continuous_clip_min_interval_seconds=1.5),
        default_classifier_command_json_builder=lambda _: None,
    )
    assert environment["MINIMAPPR_CLASSIFIER_CONTINUOUS_CLIP_ENABLED"] == "true"
    assert environment["MINIMAPPR_CLASSIFIER_CONTINUOUS_CLIP_MIN_INTERVAL_SECONDS"] == "1.5"
    with pytest.raises(ValueError, match="classifier_continuous_clip_min_interval_seconds"):
        Settings(classifier_continuous_clip_min_interval_seconds=-1.0)
    with pytest.raises(ValueError, match="drone_head_min_winning_frame_count"):
        Settings(drone_head_min_winning_frame_count=0)
    assert continuous_classifier_clip_patch_errors({"drone_head_min_winning_frame_count": 0}, Settings())
    assert continuous_classifier_clip_patch_errors({"classifier_continuous_clip_enabled": True}, Settings()) == []


def test_3e_keys_default_off() -> None:
    settings = Settings()
    assert settings.classifier_continuous_clip_enabled is False
    assert settings.classifier_continuous_clip_min_interval_seconds == 2.0
    assert settings.drone_head_min_winning_frame_count == 2
