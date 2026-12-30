"""Tests for GET /api/v1/pipeline/nodes and PATCH /api/v1/pipeline/nodes/{node_id}/audio."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from minimappr.main import app


def _configure_env(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MINIMAPPR_DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setenv("MINIMAPPR_SNIPPET_DIR", str(tmp_path / "snippets"))
    monkeypatch.setenv("MINIMAPPR_LARGE_ARTIFACT_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("MINIMAPPR_INGEST_SIDECAR_ENABLED", "false")
    monkeypatch.setenv("MINIMAPPR_INGEST_BACKEND", "python")


# ---------------------------------------------------------------------------
# GET /api/v1/pipeline/nodes
# ---------------------------------------------------------------------------

class TestGetPipelineNodes:
    def test_returns_200_with_python_pipeline(self, monkeypatch, tmp_path):
        _configure_env(monkeypatch, tmp_path)
        with TestClient(app) as client:
            resp = client.get("/api/v1/pipeline/nodes")
            assert resp.status_code == 200
            body = resp.json()
            assert body["active_pipeline"] == "python"
            assert isinstance(body["nodes"], list)

    def test_response_shape(self, monkeypatch, tmp_path):
        _configure_env(monkeypatch, tmp_path)
        with TestClient(app) as client:
            resp = client.get("/api/v1/pipeline/nodes")
            assert resp.status_code == 200
            body = resp.json()
            assert "active_pipeline" in body
            assert "nodes" in body
            # pipeline_seconds_behind_realtime is optional
            assert "pipeline_seconds_behind_realtime" in body

    def test_empty_nodes_before_ingest(self, monkeypatch, tmp_path):
        _configure_env(monkeypatch, tmp_path)
        with TestClient(app) as client:
            resp = client.get("/api/v1/pipeline/nodes")
            assert resp.status_code == 200
            # No frames have been ingested, so no nodes tracked yet.
            assert resp.json()["nodes"] == []

    def test_rules_stage_reports_the_absorbed_call_queue(self, monkeypatch, tmp_path):
        _configure_env(monkeypatch, tmp_path)
        monkeypatch.setenv("MINIMAPPR_FUSION_RULES_QUEUE_SIZE", "7")
        with TestClient(app) as client:
            client.patch("/api/v1/pipeline/nodes/node-a/audio", json={"hp_hz": 80.0})  # lists the node
            (node,) = client.get("/api/v1/pipeline/nodes").json()["nodes"]
            (rules_stage,) = [stage for stage in node["stages"] if stage["name"] == "rules"]
            assert (rules_stage["queue_depth"], rules_stage["queue_max"]) == (0, 7)


# ---------------------------------------------------------------------------
# PATCH /api/v1/pipeline/nodes/{node_id}/audio
# ---------------------------------------------------------------------------

class TestPatchNodeAudio:
    def test_stores_override(self, monkeypatch, tmp_path):
        _configure_env(monkeypatch, tmp_path)
        with TestClient(app) as client:
            payload = {
                "mic_gains_db": [3.0, 3.0, 3.0, 3.0],
                "hp_hz": 80.0,
                "lp_hz": 8000.0,
                "smoothing": "off",
            }
            resp = client.patch("/api/v1/pipeline/nodes/test-node-1/audio", json=payload)
            assert resp.status_code == 200
            body = resp.json()
            assert body["node_id"] == "test-node-1"
            assert body["override"]["mic_gains_db"] == [3.0, 3.0, 3.0, 3.0]
            assert body["override"]["hp_hz"] == 80.0
            assert body["override"]["lp_hz"] == 8000.0
            # "off" is the only implemented smoothing, so nothing is stored for it.
            assert "smoothing" not in body["override"]

    def test_stored_override_visible_in_get(self, monkeypatch, tmp_path):
        _configure_env(monkeypatch, tmp_path)
        with TestClient(app) as client:
            # PATCH an override for a node.
            payload = {"hp_hz": 120.0, "lp_hz": 6000.0}
            patch_resp = client.patch("/api/v1/pipeline/nodes/node-xyz/audio", json=payload)
            assert patch_resp.status_code == 200

            # GET should now include this node even without ingest frames.
            get_resp = client.get("/api/v1/pipeline/nodes")
            assert get_resp.status_code == 200
            nodes = get_resp.json()["nodes"]
            node_ids = [n["node_id"] for n in nodes]
            assert "node-xyz" in node_ids

            node = next(n for n in nodes if n["node_id"] == "node-xyz")
            # Mics should reflect the override values.
            assert len(node["mics"]) >= 1
            assert abs(node["mics"][0]["hp_hz"] - 120.0) < 1e-6
            assert abs(node["mics"][0]["lp_hz"] - 6000.0) < 1e-6

    def test_partial_override_keeps_defaults(self, monkeypatch, tmp_path):
        _configure_env(monkeypatch, tmp_path)
        with TestClient(app) as client:
            # Only set HP — LP should fall back to global default.
            resp = client.patch("/api/v1/pipeline/nodes/partial-node/audio", json={"hp_hz": 200.0})
            assert resp.status_code == 200
            assert resp.json()["override"]["hp_hz"] == 200.0

    def test_stage_override_round_trips_canonical_shape(self, monkeypatch, tmp_path):
        _configure_env(monkeypatch, tmp_path)
        with TestClient(app) as client:
            resp = client.patch(
                "/api/v1/pipeline/nodes/stage-node/audio",
                json={"stages": [{"type": "highpass", "cutoff_hz": 120.0}]},
            )
            nodes = client.get("/api/v1/pipeline/nodes").json()["nodes"]

        assert resp.status_code == 200
        assert resp.json()["override"] == {
            "stages": [{"type": "highpass", "cutoff_hz": 120.0, "order": 4}]
        }
        stage_node = next(node for node in nodes if node["node_id"] == "stage-node")
        assert stage_node["audio_override"] == {
            "mic_gains_db": None,
            "hp_hz": None,
            "lp_hz": None,
            "smoothing": None,
            "stages": [{"type": "highpass", "cutoff_hz": 120.0, "order": 4}],
        }

    def test_invalid_stage_rejected(self, monkeypatch, tmp_path):
        _configure_env(monkeypatch, tmp_path)
        with TestClient(app) as client:
            resp = client.patch(
                "/api/v1/pipeline/nodes/bad-stage/audio",
                json={"stages": [{"type": "bandpass", "low_hz": 500.0, "high_hz": 400.0}]},
            )

        assert resp.status_code == 422
        assert "high_hz" in resp.json()["detail"]

    def test_legacy_hp_patch_edits_existing_stage_chain(self, monkeypatch, tmp_path):
        """A new hp_hz used to be dropped silently once a stage chain existed."""
        _configure_env(monkeypatch, tmp_path)
        with TestClient(app) as client:
            first = client.patch(
                "/api/v1/pipeline/nodes/stage-authoritative/audio",
                json={"stages": [{"type": "gain", "db": 6.0}, {"type": "dc_block"}]},
            )
            second = client.patch(
                "/api/v1/pipeline/nodes/stage-authoritative/audio",
                json={"hp_hz": 200.0},
            )
            third = client.patch(
                "/api/v1/pipeline/nodes/stage-authoritative/audio",
                json={"hp_hz": 300.0, "lp_hz": 6000.0},
            )
            fourth = client.patch(
                "/api/v1/pipeline/nodes/stage-authoritative/audio",
                json={"hp_hz": 0.0},
            )

        assert first.status_code == 200
        assert second.status_code == 200
        assert second.json()["override"]["stages"] == [
            {"type": "gain", "db": 6.0},
            {"type": "dc_block"},
            {"type": "highpass", "cutoff_hz": 200.0, "order": 4},
        ]
        assert third.json()["override"]["stages"] == [
            {"type": "gain", "db": 6.0},
            {"type": "dc_block"},
            {"type": "highpass", "cutoff_hz": 300.0, "order": 4},
            {"type": "lowpass", "cutoff_hz": 6000.0, "order": 4},
        ]
        # hp_hz 0 removes the highpass stage but keeps the rest of the chain.
        assert fourth.json()["override"]["stages"] == [
            {"type": "gain", "db": 6.0},
            {"type": "dc_block"},
            {"type": "lowpass", "cutoff_hz": 6000.0, "order": 4},
        ]
        assert fourth.json()["override"]["hp_hz"] == 0.0

    def test_legacy_patch_is_partial_and_keeps_unpatched_fields(self, monkeypatch, tmp_path):
        _configure_env(monkeypatch, tmp_path)
        with TestClient(app) as client:
            client.patch(
                "/api/v1/pipeline/nodes/partial-merge/audio",
                json={"mic_gains_db": [3.0, 3.0], "lp_hz": 5000.0},
            )
            resp = client.patch("/api/v1/pipeline/nodes/partial-merge/audio", json={"hp_hz": 150.0})

        override = resp.json()["override"]
        assert override["mic_gains_db"] == [3.0, 3.0]
        assert override["lp_hz"] == 5000.0
        assert override["hp_hz"] == 150.0
        assert override["stages"] == [
            {"type": "channel_gain", "db_by_channel": [3.0, 3.0]},
            {"type": "highpass", "cutoff_hz": 150.0, "order": 4},
            {"type": "lowpass", "cutoff_hz": 5000.0, "order": 4},
        ]

    def test_invalid_gain_db_rejected(self, monkeypatch, tmp_path):
        _configure_env(monkeypatch, tmp_path)
        with TestClient(app) as client:
            resp = client.patch(
                "/api/v1/pipeline/nodes/bad-node/audio",
                json={"mic_gains_db": [999.0]},
            )
            assert resp.status_code == 422

    def test_empty_gains_are_rejected_before_they_can_stop_the_nodes_audio(self, monkeypatch, tmp_path):
        _configure_env(monkeypatch, tmp_path)
        with TestClient(app) as client:
            resp = client.patch("/api/v1/pipeline/nodes/bad-node/audio", json={"mic_gains_db": []})
            assert resp.status_code == 422
            assert "bad-node" not in app.state.settings.node_audio_overrides

    def test_negative_hp_rejected(self, monkeypatch, tmp_path):
        _configure_env(monkeypatch, tmp_path)
        with TestClient(app) as client:
            resp = client.patch(
                "/api/v1/pipeline/nodes/bad-node/audio",
                json={"hp_hz": -10.0},
            )
            assert resp.status_code == 422

    @pytest.mark.parametrize("smoothing", ["ema_50ms", "ema_200ms"])
    def test_unimplemented_smoothing_is_rejected(self, monkeypatch, tmp_path, smoothing):
        """No DSP chain implements smoothing; storing it claimed an effect that never happened."""
        _configure_env(monkeypatch, tmp_path)
        with TestClient(app) as client:
            resp = client.patch(
                "/api/v1/pipeline/nodes/sm-node/audio",
                json={"smoothing": smoothing},
            )
            assert resp.status_code == 422
            assert "smoothing" in resp.json()["detail"]
            nodes = client.get("/api/v1/pipeline/nodes").json()["nodes"]
        assert all(node["node_id"] != "sm-node" for node in nodes)

    def test_non_finite_hp_rejected(self, monkeypatch, tmp_path):
        _configure_env(monkeypatch, tmp_path)
        with TestClient(app) as client:
            resp = client.patch(
                "/api/v1/pipeline/nodes/bad-node/audio",
                content=b'{"hp_hz": Infinity}',
                headers={"content-type": "application/json"},
            )
            assert resp.status_code == 422

    def test_python_pipeline_flagged_in_response(self, monkeypatch, tmp_path):
        _configure_env(monkeypatch, tmp_path)
        with TestClient(app) as client:
            resp = client.patch(
                "/api/v1/pipeline/nodes/flag-node/audio",
                json={"hp_hz": 50.0},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert "rust_sidecar_active" in body
            assert body["rust_sidecar_active"] is False

    def test_stage_override_forwarded_to_rust_sidecar(self, monkeypatch, tmp_path):
        _configure_env(monkeypatch, tmp_path)
        monkeypatch.setenv("MINIMAPPR_INGEST_BACKEND", "rust")
        captured: dict[str, object] = {}

        monkeypatch.setattr("minimappr.main._ingest_sidecar_is_running", lambda state: True)

        def fake_fetch_json_from_sidecar(base_url: str, endpoint_path: str, payload: dict):
            captured["base_url"] = base_url
            captured["endpoint_path"] = endpoint_path
            captured["payload"] = payload
            return {"applied": True}

        monkeypatch.setattr("minimappr.main._post_json_to_sidecar", fake_fetch_json_from_sidecar)

        with TestClient(app) as client:
            resp = client.patch(
                "/api/v1/pipeline/nodes/rust-stage-node/audio",
                json={"stages": [{"type": "gain", "db": 6.0}]},
            )

        assert resp.status_code == 200
        body = resp.json()
        assert body["rust_sidecar_active"] is True
        assert body["rust_sidecar_forwarded"] is True
        assert body["rust_sidecar_forward_error"] is None
        assert body["applied_to_pipeline"] is True
        assert captured["endpoint_path"] == "/api/v1/dsp/config"
        assert captured["payload"] == {
            "node_id": "rust-stage-node",
            "stages": [{"type": "gain", "db": 6.0}],
        }

    @pytest.mark.parametrize(
        ("sidecar_behaviour", "expected_error_fragment"),
        [
            ("unreachable", "unreachable"),
            ("rejected", "HTTP 422"),
            ("unconfirmed", "did not confirm"),
        ],
    )
    def test_failed_forward_to_rust_sidecar_is_reported_truthfully(
        self, monkeypatch, tmp_path, sidecar_behaviour, expected_error_fragment
    ):
        from minimappr.sidecar_json_http import SidecarRequestError

        _configure_env(monkeypatch, tmp_path)
        monkeypatch.setenv("MINIMAPPR_INGEST_BACKEND", "rust")
        monkeypatch.setattr("minimappr.main._ingest_sidecar_is_running", lambda state: True)

        def failing_post(base_url: str, endpoint_path: str, payload: dict):
            if sidecar_behaviour == "unreachable":
                raise SidecarRequestError(f"{endpoint_path} unreachable: connection refused")
            if sidecar_behaviour == "rejected":
                raise SidecarRequestError(f"{endpoint_path} returned HTTP 422: bad stage", status_code=422)
            return {}

        monkeypatch.setattr("minimappr.main._post_json_to_sidecar", failing_post)

        with TestClient(app) as client:
            resp = client.patch(
                "/api/v1/pipeline/nodes/rust-fail-node/audio",
                json={"stages": [{"type": "gain", "db": 6.0}]},
            )

        assert resp.status_code == 200
        body = resp.json()
        assert body["rust_sidecar_active"] is True
        assert body["rust_sidecar_forwarded"] is False
        assert body["applied_to_pipeline"] is False
        assert expected_error_fragment in body["rust_sidecar_forward_error"]


def test_post_json_to_sidecar_raises_when_the_sidecar_is_down() -> None:
    from minimappr.main import _post_json_to_sidecar
    from minimappr.sidecar_json_http import SidecarRequestError
    from tests.rust_sidecar_e2e_helpers import pick_free_tcp_port

    with pytest.raises(SidecarRequestError):
        _post_json_to_sidecar(f"http://127.0.0.1:{pick_free_tcp_port()}", "/api/v1/dsp/config", {"node_id": "n"})


def test_node_audio_override_is_persisted_and_reloaded(monkeypatch, tmp_path: Path) -> None:
    """Overrides lived only in memory and vanished on restart."""
    from minimappr.config import Settings

    _configure_env(monkeypatch, tmp_path)
    with TestClient(app) as client:
        resp = client.patch("/api/v1/pipeline/nodes/persist-node/audio", json={"hp_hz": 175.0})
        assert resp.status_code == 200

    reloaded = Settings.from_env()
    assert reloaded.node_audio_overrides["persist-node"]["hp_hz"] == 175.0

    with TestClient(app) as client:
        nodes = client.get("/api/v1/pipeline/nodes").json()["nodes"]
        clear = client.patch("/api/v1/pipeline/nodes/persist-node/audio", json={"stages": []})
        assert clear.status_code == 200
    persist_node = next(node for node in nodes if node["node_id"] == "persist-node")
    assert abs(persist_node["mics"][0]["hp_hz"] - 175.0) < 1e-6
    assert "persist-node" not in Settings.from_env().node_audio_overrides


def test_node_audio_override_cannot_be_written_through_config_patch(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path)
    with TestClient(app) as client:
        resp = client.patch("/api/v1/config", json={"node_audio_overrides": {"n": {"hp_hz": "bogus"}}})
    assert resp.status_code == 422


def test_node_audio_override_is_proxied_to_the_ingest_worker_in_api_role(monkeypatch, tmp_path: Path) -> None:
    """In split mode the pipeline lives in the ingest worker; a local-only update never reached it."""
    _configure_env(monkeypatch, tmp_path)
    proxied: dict[str, object] = {}

    async def fake_proxy(state, *, method, endpoint_path, json_body=None):
        proxied.update(method=method, endpoint_path=endpoint_path, json_body=json_body)
        return {"node_id": "split-node", "override": {"hp_hz": 90.0}, "applied_to_pipeline": True}

    monkeypatch.setattr("minimappr.main._should_proxy_ingest_to_python_worker", lambda state: True)
    monkeypatch.setattr("minimappr.main._proxy_json_to_python_worker", fake_proxy)

    with TestClient(app) as client:
        resp = client.patch(
            "/api/v1/pipeline/nodes/split-node/audio", json={"hp_hz": 90.0, "channel_gains_db": [1.0]}
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["proxied_to_ingest_worker"] is True
    assert body["applied_to_pipeline"] is True
    assert proxied == {
        "method": "PATCH",
        "endpoint_path": "/api/v1/pipeline/nodes/split-node/audio",
        "json_body": {"hp_hz": 90.0, "channel_gains_db": [1.0]},
    }
    # The API process keeps its own copy for the pipeline view.
    assert app.state.settings.node_audio_overrides["split-node"]["hp_hz"] == 90.0


def test_node_audio_override_proxy_failure_changes_nothing_locally(monkeypatch, tmp_path: Path) -> None:
    from fastapi import HTTPException

    _configure_env(monkeypatch, tmp_path)

    async def unreachable_proxy(state, *, method, endpoint_path, json_body=None):
        raise HTTPException(status_code=503, detail="Ingest worker unreachable")

    monkeypatch.setattr("minimappr.main._should_proxy_ingest_to_python_worker", lambda state: True)
    monkeypatch.setattr("minimappr.main._proxy_json_to_python_worker", unreachable_proxy)

    with TestClient(app) as client:
        resp = client.patch("/api/v1/pipeline/nodes/unreached-node/audio", json={"hp_hz": 90.0})
        assert resp.status_code == 503
        assert "unreached-node" not in app.state.settings.node_audio_overrides


def test_concurrent_node_audio_patches_do_not_lose_a_field(monkeypatch, tmp_path: Path) -> None:
    """The merge read the stored override before the proxy await and stored after
    it, so two overlapping PATCHes on one node each dropped the other's field."""
    import asyncio
    import threading

    _configure_env(monkeypatch, tmp_path)

    async def slow_proxy(state, *, method, endpoint_path, json_body=None):
        await asyncio.sleep(0.3)
        return {"node_id": "race-node", "applied_to_pipeline": True}

    monkeypatch.setattr("minimappr.main._should_proxy_ingest_to_python_worker", lambda state: True)
    monkeypatch.setattr("minimappr.main._proxy_json_to_python_worker", slow_proxy)

    with TestClient(app) as client:
        statuses: list[int] = []

        def patch(body: dict) -> None:
            statuses.append(client.patch("/api/v1/pipeline/nodes/race-node/audio", json=body).status_code)

        threads = [threading.Thread(target=patch, args=(body,)) for body in ({"hp_hz": 100.0}, {"lp_hz": 5000.0})]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        stored = dict(app.state.settings.node_audio_overrides["race-node"])

    assert statuses == [200, 200]
    assert stored["hp_hz"] == 100.0
    assert stored["lp_hz"] == 5000.0
