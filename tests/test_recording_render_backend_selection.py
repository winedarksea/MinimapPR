"""``object_render_backend`` reaches the R13 render engine (R16 wiring).

``rust_sidecar`` must route every extraction through the sidecar client and
raise when the sidecar is absent; it must never silently render with Python.
"""

from __future__ import annotations

import asyncio

import pytest

from minimappr.config import Settings
from minimappr.core.object_recording_config import OBJECT_RENDER_BACKEND_RUST_SIDECAR
from minimappr.object_render.multi_source_extractor import LcmvMultiSourceExtractor
from minimappr.object_render.rust_sidecar_extractor_client import (
    RustSidecarMultiSourceExtractor,
    RustSidecarUnavailableError,
)
from tests.recording_render_integration_support import (
    FakeRecordingStorage,
    SyntheticNode,
    SyntheticSource,
    build_pipeline,
    dry_source_signals,
    raw_store_session_record,
    render_node_capture,
    site_positioned_trajectory,
    write_raw_store,
)

DURATION_S = 2.0
NODE = SyntheticNode("tetra-backend", (0.0, 0.0, 1.5))
SOURCES = (SyntheticSource("bird-x", (6.0, 4.0, 1.5), ((0.3, 1.6),), label="robin"),)
UNUSED_SIDECAR_URL = "http://127.0.0.1:9"


def _run_rust_sidecar_render(tmp_path, sidecar_url):
    raw_store_path = tmp_path / "raw" / "rec-backend"
    dry = dry_source_signals(SOURCES, DURATION_S, seed=3)
    write_raw_store(raw_store_path, {NODE.node_id: render_node_capture(NODE, SOURCES, dry, seed=3)})
    storage = FakeRecordingStorage(node_rows={NODE.node_id: NODE.node_row()})
    settings = Settings(object_render_backend=OBJECT_RENDER_BACKEND_RUST_SIDECAR)
    trajectories = [site_positioned_trajectory(NODE, source, DURATION_S) for source in SOURCES]
    pipeline = build_pipeline(storage, trajectories=trajectories, settings=settings, sidecar_url=sidecar_url)
    assert pipeline.render_backend == OBJECT_RENDER_BACKEND_RUST_SIDECAR
    record = raw_store_session_record("rec-backend", NODE.node_id, tmp_path / "captures", raw_store_path, DURATION_S)
    return record, asyncio.run(pipeline.run(record))


def test_rust_sidecar_backend_without_a_sidecar_raises_instead_of_rendering_in_python(tmp_path):
    with pytest.raises(RustSidecarUnavailableError):
        _run_rust_sidecar_render(tmp_path, sidecar_url=None)


def test_rust_sidecar_backend_routes_extraction_through_the_sidecar_client(tmp_path, monkeypatch):
    calls: list[str] = []

    def spy_extract(self, **arguments):
        calls.append(arguments["node_id"])
        return LcmvMultiSourceExtractor(self._config, self._tuning).extract(**arguments)

    monkeypatch.setattr(RustSidecarMultiSourceExtractor, "extract", spy_extract)
    record, outcome = _run_rust_sidecar_render(tmp_path, sidecar_url=UNUSED_SIDECAR_URL)
    assert calls == [NODE.node_id]
    assert outcome.result.render_backend == OBJECT_RENDER_BACKEND_RUST_SIDECAR
    assert outcome.result.object_count == len(SOURCES)
    assert record.render_backend == OBJECT_RENDER_BACKEND_RUST_SIDECAR
