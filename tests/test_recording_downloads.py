"""Object-recording downloads through the API (R12): every format, 404 reasons, streaming raw zip."""

from __future__ import annotations

import csv
import io
import json
import wave
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from minimappr.api.recording_zip_streaming import (
    RecordingDownloadStreamingConfig,
    directory_zip_members,
    stream_zip_members,
)
from tests.recording_export_test_support import (
    build_fake_rendered_session,
    build_recording_test_app,
    seed_capture_sessions,
)


def _client_for(session) -> TestClient:
    seed_capture_sessions(session.db_path, session.record)
    return TestClient(build_recording_test_app(session.db_path))


@pytest.mark.parametrize(
    ("export_format", "media_type", "filename", "content"),
    [
        ("adm", "audio/wav", "rec-1_adm.wav", b"RIFF-adm"),
        ("ambix", "audio/wav", "rec-1_ambix_3oa.wav", b"RIFF-ambix"),
        ("iamf", "application/octet-stream", "rec-1_audio.iamf", b"iamf"),
    ],
)
def test_single_file_formats_download(tmp_path: Path, export_format, media_type, filename, content) -> None:
    session = build_fake_rendered_session(tmp_path)
    with _client_for(session) as client:
        response = client.get(f"/api/v1/recordings/rec-1/download/{export_format}")
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith(media_type)
    assert filename in response.headers["content-disposition"]
    assert response.content == content


def test_iamf_mp4_artifact_served_as_mp4(tmp_path: Path) -> None:
    session = build_fake_rendered_session(tmp_path, iamf_suffix=".mp4")
    with _client_for(session) as client:
        response = client.get("/api/v1/recordings/rec-1/download/iamf")
    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/mp4"
    assert "rec-1_audio.mp4" in response.headers["content-disposition"]


def test_stems_zip_holds_mono_wavs_and_manifest(tmp_path: Path) -> None:
    session = build_fake_rendered_session(tmp_path)
    with _client_for(session) as client:
        response = client.get("/api/v1/recordings/rec-1/download/stems")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/zip"
    archive = zipfile.ZipFile(io.BytesIO(response.content))
    names = sorted(archive.namelist())
    assert names == ["rec-1_stems/manifest.json", "rec-1_stems/src-1.stem.wav", "rec-1_stems/src-2.stem.wav"]
    with wave.open(io.BytesIO(archive.read("rec-1_stems/src-1.stem.wav"))) as stem:
        assert stem.getnchannels() == 1 and stem.getframerate() == 48_000
    assert json.loads(archive.read("rec-1_stems/manifest.json"))["session_id"] == "rec-1"


def test_trajectories_json_and_csv(tmp_path: Path) -> None:
    session = build_fake_rendered_session(tmp_path)
    with _client_for(session) as client:
        as_json = client.get("/api/v1/recordings/rec-1/download/trajectories")
        as_csv = client.get("/api/v1/recordings/rec-1/download/trajectories?layout=csv")
        bad_layout = client.get("/api/v1/recordings/rec-1/download/trajectories?layout=xml")
    assert as_json.status_code == 200
    document = as_json.json()
    assert [obj["source_id"] for obj in document["objects"]] == ["src-1", "src-2"]
    assert document["objects"][0]["direction_samples"][0]["listener_azimuth_deg"] == 30.0
    assert document["objects"][0]["site_points"][0]["x_m"] == 1.0
    assert document["listener_pose"]["listener_id"] == "node-a"

    assert as_csv.status_code == 200 and as_csv.headers["content-type"].startswith("text/csv")
    rows = list(csv.DictReader(io.StringIO(as_csv.text)))
    frames = {row["frame"] for row in rows}
    assert frames == {"listener", "node_local", "site"}
    # 2 objects x (5 samples x 2 polar frames + 1 site point)
    assert len(rows) == 22
    assert bad_layout.status_code == 400


def test_raw_download_streams_whole_store(tmp_path: Path) -> None:
    session = build_fake_rendered_session(tmp_path, raw_audio_bytes=3 * (1 << 20) + 17)
    with _client_for(session) as client:
        with client.stream("GET", "/api/v1/recordings/rec-1/download/raw") as response:
            assert response.status_code == 200
            assert response.headers["content-type"] == "application/zip"
            assert "content-length" not in response.headers  # chunked stream, not a buffered body
            chunks = list(response.iter_bytes())
    archive = zipfile.ZipFile(io.BytesIO(b"".join(chunks)))
    assert sorted(archive.namelist()) == [
        "rec-1_raw/audio/node-a.wav",
        "rec-1_raw/frame_timing/node-a.jsonl",
        "rec-1_raw/manifest.json",
    ]
    assert archive.read("rec-1_raw/audio/node-a.wav") == (session.raw_store_path / "audio" / "node-a.wav").read_bytes()


def test_zip_stream_buffers_at_most_about_one_read_chunk(tmp_path: Path) -> None:
    big_file_bytes = 8 * (1 << 20)
    read_chunk_bytes = 1 << 18
    store = tmp_path / "store"
    store.mkdir()
    (store / "big.rf64").write_bytes(b"\x00" * big_file_bytes)
    chunks = list(
        stream_zip_members(
            directory_zip_members(store, archive_prefix="raw"),
            RecordingDownloadStreamingConfig(file_read_chunk_bytes=read_chunk_bytes),
        )
    )
    assert len(chunks) >= big_file_bytes // read_chunk_bytes
    # Header/descriptor bytes ride along with a data chunk; never a whole-file buffer.
    assert max(len(chunk) for chunk in chunks) <= read_chunk_bytes + 4096
    with zipfile.ZipFile(io.BytesIO(b"".join(chunks))) as archive:
        assert archive.getinfo("raw/big.rf64").file_size == big_file_bytes
        assert archive.testzip() is None


def test_manifest_route_and_render_status(tmp_path: Path) -> None:
    session = build_fake_rendered_session(tmp_path, failed_formats={"adm": "ear writer crashed"})
    with _client_for(session) as client:
        manifest = client.get("/api/v1/recordings/rec-1/manifest")
        status = client.get("/api/v1/recordings/rec-1/render-status")
    assert manifest.status_code == 200
    assert manifest.json()["schema_version"] == 1
    assert manifest.json()["artifacts"]["adm"]["status"] == "failed"
    body = status.json()
    assert body["render_status"]["adm"] == "failed" and body["render_status"]["ambix"] == "completed"
    assert body["render_errors"] == {"adm": "ear writer crashed"}
    assert body["manifest_available"] and body["raw_store_available"] and not body["rerender_in_progress"]


def test_missing_and_failed_formats_404_with_reason(tmp_path: Path) -> None:
    session = build_fake_rendered_session(tmp_path, failed_formats={"iamf": "ffmpeg exited 1"})
    (session.artifacts_dir / "rec-1_ambix_3oa.wav").unlink()
    with _client_for(session) as client:
        failed = client.get("/api/v1/recordings/rec-1/download/iamf")
        vanished = client.get("/api/v1/recordings/rec-1/download/ambix")
        unknown = client.get("/api/v1/recordings/rec-1/download/mp3")
        no_session = client.get("/api/v1/recordings/nope/download/adm")
        # ADM still downloads: one failed export leaves the others.
        adm = client.get("/api/v1/recordings/rec-1/download/adm")
    assert failed.status_code == 404 and failed.json()["detail"] == "format iamf is failed: ffmpeg exited 1"
    assert vanished.status_code == 404 and "missing on disk" in vanished.json()["detail"]
    assert unknown.status_code == 400
    assert no_session.status_code == 404 and "not found" in no_session.json()["detail"]
    assert adm.status_code == 200


def test_unrendered_session_and_removed_raw_store_404(tmp_path: Path) -> None:
    session = build_fake_rendered_session(tmp_path)
    session.record.manifest_path = None
    session.record.raw_store_path = None
    with _client_for(session) as client:
        stems = client.get("/api/v1/recordings/rec-1/download/stems")
        raw = client.get("/api/v1/recordings/rec-1/download/raw")
        manifest = client.get("/api/v1/recordings/rec-1/manifest")
    assert stems.status_code == 404 and "not rendered" in stems.json()["detail"]
    assert manifest.status_code == 404
    assert raw.status_code == 404 and "retention" in raw.json()["detail"]


def test_format_absent_from_manifest_404(tmp_path: Path) -> None:
    session = build_fake_rendered_session(tmp_path)
    document = json.loads(session.manifest_path.read_text())
    del document["artifacts"]["stems"]
    session.manifest_path.write_text(json.dumps(document))
    with _client_for(session) as client:
        response = client.get("/api/v1/recordings/rec-1/download/stems")
    assert response.status_code == 404
    assert response.json()["detail"] == "format stems was not rendered for this session"


def test_legacy_download_route_unchanged(tmp_path: Path) -> None:
    session = build_fake_rendered_session(tmp_path)
    with _client_for(session) as client:
        response = client.get("/api/v1/recordings/rec-1/download?format=iamf")
    assert response.status_code == 404 and response.json()["detail"] == "IAMF file not available"


def test_recordings_list_and_detail_report_the_stop_reason(tmp_path: Path) -> None:
    session = build_fake_rendered_session(tmp_path)
    session.record.stop_reason = "max_duration"
    with _client_for(session) as client:
        listing = client.get("/api/v1/recordings")
        detail = client.get("/api/v1/recordings/rec-1")
    assert listing.status_code == 200, listing.text
    assert [row["stop_reason"] for row in listing.json() if row["session_id"] == "rec-1"] == ["max_duration"]
    assert detail.status_code == 200, detail.text
    assert detail.json()["stop_reason"] == "max_duration"
