"""Former silent fallbacks now refuse (AGENTS.md section 2.3: no heuristic substitution).

* a classifier routing context with zero runnable members,
* a capture stream key that is not a registered node,
* a raw-store listener id that matches no stored node.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi import HTTPException

from minimappr.api.capture_route_support import capture_channel_sensor_ids
from minimappr.classifiers import factory
from minimappr.classifiers.heuristic import HeuristicClassifier
from minimappr.classifiers.routing import ContextSpec, RoutingConfig
from minimappr.config import Settings
from minimappr.recording_render import raw_store_audio_source
from minimappr.recording_render.raw_store_audio_source import resolve_raw_store_node_id
from minimappr.recording_store.raw_store_reader import RawStoreReadError


# --- classifier factory ---------------------------------------------------


def test_context_with_unknown_member_raises() -> None:
    routing = RoutingConfig(contexts={"localized_render": ContextSpec(name="localized_render", run=("missing",))})
    with pytest.raises(factory.EmptyClassifierContextError, match="unavailable=\\['missing'\\]"):
        factory.create_context_classifier(Settings(), "localized_render", routing=routing)


def test_context_with_empty_run_raises() -> None:
    routing = RoutingConfig(contexts={"omni_continuous": ContextSpec(name="omni_continuous", run=())})
    with pytest.raises(factory.EmptyClassifierContextError, match="'omni_continuous'"):
        factory.create_context_classifier(Settings(), "omni_continuous", routing=routing)


def _write_routing(path: Path, detection_trigger_run: list[str]) -> Path:
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "classifiers": {"birdnet": {"backend": "birdnet"}},
                "contexts": {"detection_trigger": {"run": detection_trigger_run}},
                "chains": [],
                "triggers": [],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_create_classifier_configured_empty_detection_trigger_is_heuristic_baseline(tmp_path) -> None:
    settings = Settings(classifier_routing_config_path=_write_routing(tmp_path / "routing.json", []))
    assert isinstance(factory.create_classifier(settings), HeuristicClassifier)


def test_create_classifier_kill_switched_members_raise(tmp_path) -> None:
    # birdnet_enabled=False strips the only configured member; that is not "configured empty".
    settings = Settings(
        classifier_routing_config_path=_write_routing(tmp_path / "routing.json", ["birdnet"]),
        birdnet_enabled=False,
    )
    with pytest.raises(factory.EmptyClassifierContextError):
        factory.create_classifier(settings)


# --- capture stream key -----------------------------------------------------


class _NodeRowStorage:
    def __init__(self, rows: dict[str, dict]) -> None:
        self._rows = rows

    async def get_node_by_id(self, node_id: str) -> dict | None:
        return self._rows.get(node_id)


async def test_capture_channels_for_registered_node() -> None:
    storage = _NodeRowStorage({"node-a": {"id": "node-a", "sensor_offsets_m": [[0, 0, 0], [0.1, 0, 0]]}})
    assert await capture_channel_sensor_ids(storage, "node-a") == ["node-a:ch0", "node-a:ch1"]


async def test_capture_channels_for_unregistered_stream_key_is_404() -> None:
    with pytest.raises(HTTPException) as raised:
        await capture_channel_sensor_ids(_NodeRowStorage({}), "ghost")
    assert raised.value.status_code == 404


async def test_capture_channels_for_node_without_offsets_is_409() -> None:
    storage = _NodeRowStorage({"node-a": {"id": "node-a", "sensor_offsets_m": None}})
    with pytest.raises(HTTPException) as raised:
        await capture_channel_sensor_ids(storage, "node-a")
    assert raised.value.status_code == 409


# --- raw-store listener id --------------------------------------------------


def _stub_raw_store_nodes(monkeypatch, node_ids: list[str]) -> None:
    class _Reader:
        def __init__(self, path: Path) -> None:
            del path

        def node_ids(self) -> list[str]:
            return list(node_ids)

    monkeypatch.setattr(raw_store_audio_source, "RawRecordingStoreReader", _Reader)


def test_raw_store_resolves_exact_and_sensor_ids(monkeypatch, tmp_path) -> None:
    _stub_raw_store_nodes(monkeypatch, ["node-a"])
    assert resolve_raw_store_node_id(tmp_path, "node-a") == "node-a"
    assert resolve_raw_store_node_id(tmp_path, "node-a:ch2") == "node-a"


def test_raw_store_unknown_id_raises_even_with_one_node(monkeypatch, tmp_path) -> None:
    _stub_raw_store_nodes(monkeypatch, ["node-a"])
    with pytest.raises(RawStoreReadError, match="node-b"):
        resolve_raw_store_node_id(tmp_path, "node-b")
