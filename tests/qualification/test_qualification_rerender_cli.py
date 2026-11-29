"""``scripts/rerender_recording_from_raw.py``: re-render a recorded session from its raw store, no server.

Uses the qualification session of the open-air two-bird scene (recorded through the capture
manager, so its raw store is exactly what a live box leaves behind).
"""

from __future__ import annotations

import json

import pytest
import soundfile

from minimappr.recording_render.session_manifest import load_session_manifest
from scripts.rerender_recording_from_raw import main as rerender_main

SCENE_ID = "sep_two_birds_030deg"


def _run_cli(capsys, *argv) -> tuple[int, dict]:
    exit_code = rerender_main([str(value) for value in argv])
    return exit_code, json.loads(capsys.readouterr().out)


def test_cli_rerenders_from_the_raw_store_with_node_geometry(qualification_runs, capsys, tmp_path):
    run = qualification_runs.get(SCENE_ID)
    geometry_path = tmp_path / "nodes.json"
    geometry_path.write_text(json.dumps({run.scene.node_id: run.scene.node_row()}))
    exit_code, summary = _run_cli(
        capsys, run.session.raw_store_path, "--output-dir", tmp_path / "out", "--node-geometry", geometry_path,
        "--formats", "ambix,stems,trajectories",
    )
    assert exit_code == 0, summary
    assert summary["session_id"] == run.session.session_id
    assert (summary["start_time_ns"], summary["end_time_ns"]) == (run.session.start_time_ns, run.session.end_time_ns)
    assert summary["object_count"] == run.session.object_count >= 2
    assert {name: a["status"] for name, a in summary["artifacts"].items()} == {
        "ambix": "completed", "stems": "completed", "trajectories": "completed", "raw": "completed",
    }
    assert soundfile.info(summary["artifacts"]["ambix"]["path"]).frames == run.scene.capture.shape[1]
    manifest = load_session_manifest(summary["manifest_path"])
    assert manifest.config_snapshot["render"]["microphone_geometry_source"] == "registered_sensor_offsets"
    assert manifest.config_snapshot["render"]["audio_source"] == "raw_store"


def test_cli_without_geometry_records_the_default_tetra_geometry(qualification_runs, capsys, tmp_path):
    run = qualification_runs.get(SCENE_ID)
    exit_code, summary = _run_cli(capsys, run.session.raw_store_path, "--output-dir", tmp_path / "out", "--formats", "trajectories")
    assert exit_code == 0, summary
    manifest = load_session_manifest(summary["manifest_path"])
    assert manifest.config_snapshot["render"]["microphone_geometry_source"] == "sirith_default:node_not_registered"


def test_cli_reads_geometry_and_the_previous_manifest_from_the_database(qualification_runs, capsys, tmp_path):
    run = qualification_runs.get(SCENE_ID)
    exit_code, summary = _run_cli(
        capsys, run.session.raw_store_path, "--output-dir", tmp_path / "out", "--db", run.session.db_path,
        "--formats", "trajectories",
    )
    assert exit_code == 0, summary
    manifest = load_session_manifest(summary["manifest_path"])
    assert manifest.config_snapshot["render"]["microphone_geometry_source"] == "registered_sensor_offsets"
    # Whole-file formats not re-rendered are carried over from the session's previous manifest.
    assert manifest.render_status_by_format()["adm"] == "completed"
    # Per-object formats are always rewritten: the new object entries must name their stem files.
    assert manifest.render_status_by_format()["stems"] == "completed"
    assert manifest.objects and all(entry.stem_file and entry.trajectory_file for entry in manifest.objects)


def test_cli_applies_a_config_override_and_rejects_unknown_keys(qualification_runs, capsys, tmp_path):
    run = qualification_runs.get(SCENE_ID)
    override_path = tmp_path / "override.json"
    override_path.write_text(json.dumps({"object_extraction_postfilter_floor_db": -6.0}))
    exit_code, summary = _run_cli(
        capsys, run.session.raw_store_path, "--output-dir", tmp_path / "out", "--config-override", override_path,
        "--formats", "stems",
    )
    assert exit_code == 0, summary
    snapshot = load_session_manifest(summary["manifest_path"]).config_snapshot
    assert snapshot["extraction"]["postfilter_floor_db"] == -6.0
    override_path.write_text(json.dumps({"object_extraction_not_a_key": 1}))
    with pytest.raises(SystemExit, match="unknown Settings keys"):
        rerender_main([str(run.session.raw_store_path), "--output-dir", str(tmp_path / "bad"), "--config-override", str(override_path)])


def test_cli_refuses_live_track_trajectories_without_a_database(qualification_runs, tmp_path):
    run = qualification_runs.get(SCENE_ID)
    override_path = tmp_path / "override.json"
    override_path.write_text(json.dumps({"object_recording_trajectory_source": "live_track"}))
    with pytest.raises(SystemExit, match="pass --db"):
        rerender_main([str(run.session.raw_store_path), "--output-dir", str(tmp_path / "out"), "--config-override", str(override_path)])
