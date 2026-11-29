"""Session manifest (R12): round trip, validation, artifact/object entries, record update."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from minimappr.object_render.types import RecordingRenderResult, RenderedArtifact, RenderStatus
from minimappr.recording_render.artifacts import (
    PIPELINE_RENDER_ERROR_KEY,
    apply_render_result_to_session_record,
    mark_render_formats,
)
from minimappr.recording_render.session_manifest import (
    SessionManifestValidationError,
    load_session_manifest,
    resolve_manifest_path,
    session_manifest_from_json_dict,
    session_manifest_to_json_dict,
    write_session_manifest,
)
from tests.recording_export_test_support import build_fake_rendered_session


def test_manifest_round_trips_with_objects_artifacts_and_bed(tmp_path: Path) -> None:
    session = build_fake_rendered_session(tmp_path)
    loaded = load_session_manifest(session.manifest_path)
    assert loaded == session.manifest
    assert loaded.bed.channel_ordering == "ACN" and loaded.bed.normalization == "SN3D"
    assert set(loaded.artifacts) == {"adm", "ambix", "iamf", "stems", "trajectories"}
    assert loaded.config_snapshot["extraction"]["stft_size"] == 1024
    assert "effective_diagonal_loading_trace_relative" in loaded.config_snapshot["extraction"]
    assert loaded.raw_store is not None and loaded.raw_store.node_ids == ("node-a",)


def test_object_entries_record_tier_dropped_nulls_and_provenance(tmp_path: Path) -> None:
    manifest = build_fake_rendered_session(tmp_path).manifest
    first, second = manifest.objects
    assert first.covariance_tier == "target_silent_frames" and first.nulled_source_ids == ("src-2",)
    assert second.covariance_tier == "spatially_white"
    assert second.dropped_nulls[0].reason == "too_close_to_target"
    assert second.dropped_nulls[0].affected_frame_count == 12
    assert first.provenance_counts == {"offline_onset_localizer": 5}
    assert first.distance_observed is False
    assert first.activity_intervals[0].end_ns > first.activity_intervals[0].start_ns
    # Stored relative to the manifest dir so the artifact dir can move as a unit.
    assert not Path(first.stem_file).is_absolute()
    assert resolve_manifest_path(tmp_path / "artifacts", first.stem_file).is_file()


def test_file_artifacts_carry_size_and_sha256(tmp_path: Path) -> None:
    session = build_fake_rendered_session(tmp_path)
    adm = session.manifest.artifacts["adm"]
    adm_path = resolve_manifest_path(session.artifacts_dir, adm.path)
    assert adm.size_bytes == adm_path.stat().st_size
    assert adm.sha256 == hashlib.sha256(adm_path.read_bytes()).hexdigest()
    stems = session.manifest.artifacts["stems"]
    assert stems.sha256 is None and stems.size_bytes > 0


def test_failed_format_keeps_others_completed(tmp_path: Path) -> None:
    session = build_fake_rendered_session(tmp_path, failed_formats={"iamf": "ffmpeg exited 1"})
    statuses = session.manifest.render_status_by_format()
    assert statuses["iamf"] == "failed" and statuses["adm"] == "completed"
    assert session.manifest.render_errors_by_format() == {"iamf": "ffmpeg exited 1"}


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d.update(schema_version=99), "schema_version"),
        (lambda d: d.update(kind="other"), "kind"),
        (lambda d: d.pop("session_id"), "session_id is missing"),
        (lambda d: d["artifacts"]["adm"].update(status="exploded"), "status"),
        (lambda d: d["artifacts"]["adm"].update(path=None), "needs a path"),
        (lambda d: d["artifacts"]["adm"].update(status="failed", error=None), "needs an error"),
        (lambda d: d["artifacts"].update(mp3=dict(d["artifacts"]["adm"], export_format="mp3")), "unknown export"),
        (lambda d: d["objects"][0].update(covariance_tier="magic"), "covariance_tier"),
        (lambda d: d["objects"][0]["dropped_nulls"].append(
            {"interferer_source_id": "x", "reason": "bad", "angular_separation_deg": 1.0, "affected_frame_count": 1}
        ), "reason"),
        (lambda d: d["objects"][0]["activity_intervals"][0].update(end_ns=0), "end_ns"),
        (lambda d: d["bed"].update(channel_count=9), "channel_count"),
        (lambda d: d["bed"].update(normalization="N3D"), "ACN/SN3D"),
        (lambda d: d.update(end_time_ns=0), "end_time_ns"),
        (lambda d: d["listener_pose"].update(position_site_m=[0, 1]), "position_site_m"),
    ],
)
def test_loader_rejects_invalid_documents(tmp_path: Path, mutate, message: str) -> None:
    document = json.loads(json.dumps(session_manifest_to_json_dict(build_fake_rendered_session(tmp_path).manifest)))
    mutate(document)
    with pytest.raises(SessionManifestValidationError, match=message):
        session_manifest_from_json_dict(document)


def test_loader_rejects_non_json(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_text("{not json")
    with pytest.raises(SessionManifestValidationError, match="not valid JSON"):
        load_session_manifest(path)


def test_writer_validates_before_touching_disk(tmp_path: Path) -> None:
    manifest = build_fake_rendered_session(tmp_path).manifest
    bad = replace(manifest, end_time_ns=manifest.start_time_ns - 1)
    target = tmp_path / "bad_manifest.json"
    with pytest.raises(SessionManifestValidationError):
        write_session_manifest(bad, target)
    assert not target.exists()


def test_render_result_updates_record_per_format(tmp_path: Path) -> None:
    session = build_fake_rendered_session(tmp_path, failed_formats={"iamf": "ffmpeg exited 1"})
    record = session.record
    mark_render_formats(record, ("adm", "iamf"), RenderStatus.PENDING.value)
    assert record.render_status["adm"] == "pending" and record.render_status["ambix"] == "completed"

    result = RecordingRenderResult(
        session_id=session.session_id,
        render_backend="python",
        object_count=3,
        artifacts=(
            RenderedArtifact("adm", RenderStatus.COMPLETED, session.artifacts_dir / "x.wav"),
            RenderedArtifact("iamf", RenderStatus.COMPLETED, session.artifacts_dir / "y.iamf"),
        ),
        manifest_path=session.manifest_path,
    )
    apply_render_result_to_session_record(record, result)
    assert record.render_status == {
        "adm": "completed", "ambix": "completed", "iamf": "completed", "stems": "completed", "trajectories": "completed"
    }
    assert "iamf" not in record.render_errors and record.object_count == 3

    mark_render_formats(record, ("adm",), RenderStatus.FAILED.value, error="boom")
    assert record.render_errors[PIPELINE_RENDER_ERROR_KEY] == "boom"
