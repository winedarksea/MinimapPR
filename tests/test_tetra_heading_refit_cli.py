"""scripts/live_test/tetra_heading_refit.py: report, exit codes and --apply against a local fake server."""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from tests.heading_sweep_bundle_fixtures import (
    SYNTHETIC_NODE_ID,
    SYNTHETIC_TRUE_YAW_DEG,
    synthetic_reference_sweep,
    write_synthetic_bundle,
)
from tests.tetra_geometry_fixtures import TETRA_SENSOR_OFFSETS_M, TETRA_SENSOR_OFFSETS_PRE_FIX_M

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "live_test"))

import tetra_heading_refit  # noqa: E402

SOURCE_NORTH_M = (0.063, 1.449, 0.0)
SOURCE_NORTH_EAST_M = (0.964, 0.530, 0.0)


@pytest.fixture
def synthetic_cli_arguments(tmp_path: Path) -> list[str]:
    reference_path = tmp_path / "sweep_single.npy"
    np.save(reference_path, synthetic_reference_sweep())
    north = write_synthetic_bundle(tmp_path / "north", SOURCE_NORTH_M)
    north_east = write_synthetic_bundle(tmp_path / "ne", SOURCE_NORTH_EAST_M, seed=1)
    return [
        "--reference", str(reference_path),
        "--source", "north", str(north), "0.063,1.449",
        "--source", "north_east", str(north_east), "0.964,0.530",
    ]


class _FakeNodeServer:
    """GET/PATCH /api/v1/nodes/{id} and GET /api/v1/config on 127.0.0.1, recording PATCH bodies."""

    def __init__(
        self,
        sensor_offsets_m: list,
        orientation: dict | None = None,
        *,
        reported_sensor_offsets_m: list | None = None,
        metadata: dict | None = None,
        reported_position_fix_enabled: bool = False,
    ) -> None:
        orientation = orientation or {"yaw_deg": 98.5, "pitch_deg": 0.0, "roll_deg": 0.0}
        node_detail = {
            "id": SYNTHETIC_NODE_ID,
            "sensor_offsets_m": sensor_offsets_m,
            "reported_sensor_offsets_m": reported_sensor_offsets_m or sensor_offsets_m,
            "orientation": orientation,
            "metadata": metadata or {},
        }
        config = {"reported_position_fix_enabled": reported_position_fix_enabled}
        self.patches: list[dict] = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:  # keep pytest output clean
                return

            def _reply(self, payload: dict) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                self._reply(config if self.path == "/api/v1/config" else node_detail)

            def do_PATCH(self) -> None:
                length = int(self.headers["Content-Length"])
                fake.patches.append({"path": self.path, "body": json.loads(self.rfile.read(length))})
                self._reply({"id": SYNTHETIC_NODE_ID})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> "_FakeNodeServer":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._server.shutdown()
        self._server.server_close()


def test_json_report_carries_yaw_and_per_source_fit(synthetic_cli_arguments, capsys) -> None:
    assert tetra_heading_refit.main([*synthetic_cli_arguments, "--json"]) == 0

    report = json.loads(capsys.readouterr().out)
    assert abs(report["yaw_deg"] - SYNTHETIC_TRUE_YAW_DEG) < 0.5
    assert report["consistent"] is True
    assert [source["label"] for source in report["sources"]] == ["north", "north_east"]
    assert all(source["rms_at_yaw_us"] < 1.0 for source in report["sources"])


def test_text_report_names_the_yaw(synthetic_cli_arguments, capsys) -> None:
    assert tetra_heading_refit.main(synthetic_cli_arguments) == 0
    assert "yaw 104." in capsys.readouterr().out


def test_no_consistent_yaw_exits_nonzero(synthetic_cli_arguments) -> None:
    assert tetra_heading_refit.main([*synthetic_cli_arguments, "--max-fit-rms-us", "0.0001"]) == (
        tetra_heading_refit.EXIT_NO_CONSISTENT_YAW
    )


def test_apply_patches_the_yaw_with_the_fitted_pitch_and_roll(synthetic_cli_arguments) -> None:
    with _FakeNodeServer([list(offset) for offset in TETRA_SENSOR_OFFSETS_M]) as server:
        assert tetra_heading_refit.main([*synthetic_cli_arguments, "--apply", "--server-url", server.url]) == 0

    assert len(server.patches) == 1
    patch = server.patches[0]
    assert patch["path"] == f"/api/v1/nodes/{SYNTHETIC_NODE_ID}"
    orientation = patch["body"]["overrides"]["orientation"]
    assert abs(orientation["yaw_deg"] - SYNTHETIC_TRUE_YAW_DEG) < 0.5
    assert orientation["yaw_deg"] == round(orientation["yaw_deg"], 1)
    assert (orientation["pitch_deg"], orientation["roll_deg"]) == (0.0, 0.0)
    assert "sensor_offsets_m" not in patch["body"]["overrides"]


def test_a_single_source_exits_unverified(synthetic_cli_arguments, capsys) -> None:
    single_source_arguments = synthetic_cli_arguments[:6]  # --reference + the first --source
    exit_code = tetra_heading_refit.main([*single_source_arguments, "--apply"])

    assert exit_code == tetra_heading_refit.EXIT_NO_CONSISTENT_YAW
    assert "UNVERIFIED" in capsys.readouterr().out


def test_apply_refuses_to_overwrite_a_different_server_pitch_and_roll(synthetic_cli_arguments) -> None:
    tilted = {"yaw_deg": 98.5, "pitch_deg": 2.0, "roll_deg": -1.0}
    with _FakeNodeServer([list(offset) for offset in TETRA_SENSOR_OFFSETS_M], tilted) as server:
        refused = tetra_heading_refit.main([*synthetic_cli_arguments, "--apply", "--server-url", server.url])
        forced = tetra_heading_refit.main(
            [*synthetic_cli_arguments, "--apply", "--overwrite-pitch-roll", "--server-url", server.url]
        )

    assert refused == tetra_heading_refit.EXIT_APPLY_REFUSED
    assert forced == 0
    assert len(server.patches) == 1


BAKED_SECTION = {"reported_position_fix": {"baked_heading_deg": 90.0}}


def test_apply_adds_the_baked_heading_the_registry_will_undo(synthetic_cli_arguments) -> None:
    offsets = [list(offset) for offset in TETRA_SENSOR_OFFSETS_M]
    with _FakeNodeServer(offsets, metadata=BAKED_SECTION, reported_position_fix_enabled=True) as server:
        assert tetra_heading_refit.main([*synthetic_cli_arguments, "--apply", "--server-url", server.url]) == 0

    applied_yaw_deg = server.patches[0]["body"]["overrides"]["orientation"]["yaw_deg"]
    assert abs(applied_yaw_deg - (SYNTHETIC_TRUE_YAW_DEG + 90.0)) < 0.5


def test_apply_refuses_an_unknown_baked_heading_unless_given(synthetic_cli_arguments) -> None:
    offsets = [list(offset) for offset in TETRA_SENSOR_OFFSETS_M]
    with _FakeNodeServer(offsets, reported_position_fix_enabled=True) as server:
        refused = tetra_heading_refit.main([*synthetic_cli_arguments, "--apply", "--server-url", server.url])
        given = tetra_heading_refit.main(
            [*synthetic_cli_arguments, "--apply", "--baked-heading-deg", "0", "--server-url", server.url]
        )

    assert refused == tetra_heading_refit.EXIT_APPLY_REFUSED
    assert given == 0
    assert abs(server.patches[0]["body"]["overrides"]["orientation"]["yaw_deg"] - SYNTHETIC_TRUE_YAW_DEG) < 0.5


def test_an_offsets_override_is_not_derotated(synthetic_cli_arguments) -> None:
    offsets = [list(offset) for offset in TETRA_SENSOR_OFFSETS_M]
    with _FakeNodeServer(
        offsets,
        reported_sensor_offsets_m=[list(offset) for offset in TETRA_SENSOR_OFFSETS_PRE_FIX_M],
        metadata=BAKED_SECTION,
        reported_position_fix_enabled=True,
    ) as server:
        assert tetra_heading_refit.main([*synthetic_cli_arguments, "--apply", "--server-url", server.url]) == 0

    assert abs(server.patches[0]["body"]["overrides"]["orientation"]["yaw_deg"] - SYNTHETIC_TRUE_YAW_DEG) < 0.5


def test_fewer_than_two_required_sources_is_a_usage_error(synthetic_cli_arguments) -> None:
    with pytest.raises(SystemExit) as exit_info:
        tetra_heading_refit.main([*synthetic_cli_arguments, "--min-sources", "1"])
    assert exit_info.value.code == 2


def test_apply_refuses_when_the_server_offsets_differ_from_the_fitted_ones(synthetic_cli_arguments) -> None:
    with _FakeNodeServer([list(offset) for offset in TETRA_SENSOR_OFFSETS_PRE_FIX_M]) as server:
        exit_code = tetra_heading_refit.main([*synthetic_cli_arguments, "--apply", "--server-url", server.url])

    assert exit_code == tetra_heading_refit.EXIT_APPLY_REFUSED
    assert server.patches == []


def test_apply_with_explicit_offsets_sends_yaw_and_offsets_together(synthetic_cli_arguments) -> None:
    offsets_json = json.dumps([list(offset) for offset in TETRA_SENSOR_OFFSETS_M])
    with _FakeNodeServer([list(offset) for offset in TETRA_SENSOR_OFFSETS_PRE_FIX_M]) as server:
        exit_code = tetra_heading_refit.main(
            [*synthetic_cli_arguments, "--sensor-offsets", offsets_json, "--apply", "--server-url", server.url]
        )

    assert exit_code == 0
    overrides = server.patches[0]["body"]["overrides"]
    np.testing.assert_allclose(overrides["sensor_offsets_m"], TETRA_SENSOR_OFFSETS_M)
    assert "orientation" in overrides
