"""Contract tests for the recording-objects / speech Settings registry and C1 types."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from minimappr.config import Settings
from minimappr.core.capture_session import CaptureSessionRecord, CaptureState
from minimappr.core.capture_session_rows import capture_session_record_from_row
from minimappr.core.config_groups import GROUPED_CONFIG_KEYS
from minimappr.core.object_recording_config import (
    OBJECT_RECORDING_EXPORT_FORMATS,
    OBJECT_RENDER_BACKEND_PYTHON,
    TETRA_MAX_LCMV_NULLS,
)
from minimappr.core.pipeline_graph import build_pipeline_graph
from minimappr.core.recording_objects_pipeline_nodes import OBJECT_RECORDING_NODE_ID
from minimappr.core.recording_objects_settings_registry import (
    RECORDING_OBJECTS_PATCH_ALLOWLIST,
    RECORDING_OBJECTS_SETTING_SPECS,
    recording_objects_flat_config_entries,
)
from minimappr.object_render.types import ActivityInterval, RenderStatus
from minimappr.settings_store import CONFIG_PATCH_ALLOWLIST
from minimappr.storage.db import Storage


@pytest.mark.parametrize("spec", RECORDING_OBJECTS_SETTING_SPECS, ids=lambda spec: spec.key)
def test_settings_field_default_matches_spec(spec) -> None:
    assert getattr(Settings(), spec.key) == spec.default


def test_every_contract_key_is_grouped_and_flat_exposed() -> None:
    flat = recording_objects_flat_config_entries(Settings())
    for spec in RECORDING_OBJECTS_SETTING_SPECS:
        assert spec.key in GROUPED_CONFIG_KEYS
        assert spec.key in flat
        assert not isinstance(flat[spec.key], Path)


def test_patchable_contract_keys_join_the_persisted_allowlist() -> None:
    for key, coercion_type in RECORDING_OBJECTS_PATCH_ALLOWLIST.items():
        assert CONFIG_PATCH_ALLOWLIST[key] is coercion_type
    assert "object_recording_raw_root_dir" not in CONFIG_PATCH_ALLOWLIST


def test_env_overrides_reach_settings(monkeypatch) -> None:
    monkeypatch.setenv("MINIMAPPR_OBJECT_RECORDING_MAX_DURATION_SECONDS", "1800")
    monkeypatch.setenv("MINIMAPPR_OBJECT_RECORDING_RAW_ROOT_DIR", "/tmp/raw-root")
    monkeypatch.setenv("MINIMAPPR_OBJECT_RECORDING_EXPORT_FORMATS", "adm, stems")
    settings = Settings.from_env()
    config = settings.object_recording_config()
    assert config.max_duration_seconds == 1800.0
    assert config.raw_root_dir == Path("/tmp/raw-root")
    assert config.export_formats == ("adm", "stems")
    assert config.format_enabled("adm") and not config.format_enabled("iamf")


def test_default_object_recording_config() -> None:
    config = Settings().object_recording_config()
    assert config.max_duration_seconds == 300.0
    assert config.export_formats == OBJECT_RECORDING_EXPORT_FORMATS
    assert config.render_backend == OBJECT_RENDER_BACKEND_PYTHON
    assert config.extraction.max_nulls == TETRA_MAX_LCMV_NULLS
    assert config.extraction.effective_diagonal_loading_trace_relative == pytest.approx(1e-3)
    assert config.raw_retention_seconds < config.rendered_retention_seconds
    assert config.trajectory_source == "offline_onset_localizer"


def test_configured_trajectory_source_reaches_the_recording_pipeline() -> None:
    from minimappr.recording_render.pipeline import IamfPipeline

    settings = Settings(object_recording_trajectory_source="live_track")
    pipeline = IamfPipeline(
        sidecar_url=None,
        db_storage=None,
        object_recording_config=settings.object_recording_config(),
        onset_clustering_config=settings.onset_srp_clustering_config(),
    )
    assert pipeline._trajectory_provider.policy == "live_track"


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("object_extraction_stft_size", 1000),
        ("object_extraction_stft_hop", 0),
        ("object_extraction_max_nulls", 4),
        ("object_extraction_postfilter_floor_db", 3.0),
        ("object_recording_export_formats", "adm,mp3"),
        ("object_render_backend", "gpu"),
        ("object_recording_trajectory_source", "guess"),
        ("object_recording_max_duration_seconds", 0.0),
    ],
)
def test_invalid_values_rejected(key, value) -> None:
    with pytest.raises(ValueError, match=key):
        Settings(**{key: value})


def test_object_recording_dag_card_links_config() -> None:
    from minimappr.classifiers.routing import load_routing

    settings = Settings()
    graph = build_pipeline_graph(
        settings=settings,
        nodes=[],
        routing=load_routing(settings),
        rules=[],
        fusion_status=None,
        sidecar_dsp_status=None,
        active_pipeline="python",
        now_ns=0,
    )
    card = next(node for node in graph.nodes if node.id == OBJECT_RECORDING_NODE_ID)
    assert {param.config_key for param in card.params} >= {
        "object_recording_max_duration_seconds",
        "object_render_backend",
        "object_recording_trajectory_source",
    }


def test_activity_interval_rejects_reversed_span() -> None:
    assert ActivityInterval(0, 10).overlaps(5, 20)
    with pytest.raises(ValueError):
        ActivityInterval(10, 0)


def test_capture_session_contract_columns_round_trip(tmp_path) -> None:
    async def _round_trip() -> dict:
        storage = Storage(tmp_path / "db.sqlite")
        await storage.initialize()
        try:
            record = CaptureSessionRecord(
                session_id="s1",
                state=CaptureState.COMPLETED,
                stream_key="node-a",
                range_lease_id=None,
                start_time_ns=1,
                end_time_ns=2,
                first_frame_pts_ns=None,
                work_dir=tmp_path / "work",
                video_path=None,
                ambix_path=None,
                iamf_path=None,
                youtube_path=None,
                error=None,
                raw_store_path=tmp_path / "raw" / "s1",
                render_status={"adm": RenderStatus.COMPLETED.value, "iamf": RenderStatus.FAILED.value},
                manifest_path=tmp_path / "work" / "manifest.json",
                object_count=3,
                render_backend="python",
                render_errors={"iamf": "ffmpeg exited 1"},
                stop_reason="max_duration",
            )
            await storage.upsert_capture_session(record)
            return await storage.get_capture_session("s1")
        finally:
            await storage.close()

    row = asyncio.run(_round_trip())
    assert json.loads(row["render_status_json"]) == {"adm": "completed", "iamf": "failed"}
    restored = capture_session_record_from_row(row)
    assert restored.raw_store_path == tmp_path / "raw" / "s1"
    assert restored.render_errors == {"iamf": "ffmpeg exited 1"}
    assert restored.object_count == 3
    assert restored.stop_reason == "max_duration"
