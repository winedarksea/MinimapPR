"""scripts/pack_outdoor_captures.py: no coordinates leave, and missing audio is marked."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from scripts import pack_outdoor_captures as packer

RATE_HZ = 32_000
NODE = "tetra-a"
SECRET = 12.3456789  # stands for every coordinate


def _capture(root: Path, *, samples: np.ndarray, frames: list[tuple[int, int]], session: str = "s1") -> Path:
    folder = root / f"{session}_calibration"
    for name in ("audio", "frame_timing"):
        (folder / name).mkdir(parents=True)
    wavfile.write(folder / "audio" / f"{NODE}.wav", RATE_HZ, samples)
    (folder / "frame_timing" / f"{NODE}.json").write_text(json.dumps(
        {"frames": [{"sample_offset": offset, "sample_count": count} for offset, count in frames]}))
    (folder / "detections.json").write_text(json.dumps({"detections": [{
        "label": "coyote", "label_confidence": 0.5, "report_window_start_ns": 1, "report_window_end_ns": 2,
        "position_geo": {"lat": SECRET, "lon": SECRET}, "review_notes": f"near {SECRET}"}]}))
    (folder / "manifest.json").write_text(json.dumps({
        "session_id": session, "created_utc": "2026-12-08T00:00:00Z", "environment": {"temperature_c": 3.0},
        "site": {"origin": {"lat": SECRET}},
        "nodes": [{
            "node_id": NODE, "node_type": "sirith_tetra", "sample_rate_hz": RATE_HZ, "audio_start_time_ns": 5,
            "audio_file": f"audio/{NODE}.wav", "frame_timing_file": f"frame_timing/{NODE}.json",
            "channel_sensor_ids": [f"{NODE}:ch{i}" for i in range(4)], "sensor_offsets_m": [[0.0, 0.0, 0.0]] * 4,
            "position_geo": {"lat": SECRET}, "position_m": [SECRET] * 3, "orientation": {"yaw_deg": SECRET}}],
    }))
    return folder


def _noise(count: int) -> np.ndarray:
    return np.random.default_rng(0).integers(1, 1000, (count, 4)).astype(np.int16)


def _packed(tmp_path: Path, folders: list[Path], name: str = "out.tar") -> tuple[dict, bytes]:
    archive = tmp_path / name
    packer.pack(folders, archive, location_period="garden", firmware_builds={NODE: "abc"})
    with tarfile.open(archive) as tar:
        content = {member.name: tar.extractfile(member).read() for member in tar}
    return content, archive.read_bytes()


def test_no_coordinate_reaches_the_archive_and_the_audio_is_unchanged(tmp_path):
    folder = _capture(tmp_path, samples=_noise(4000), frames=[(0, 4000)])
    content, archive_bytes = _packed(tmp_path, [folder])
    assert str(SECRET).encode() not in archive_bytes
    assert content[f"s1_{NODE}.wav"] == (folder / "audio" / f"{NODE}.wav").read_bytes()
    description = json.loads(content[f"s1_{NODE}.json"])
    assert description["location_period"] == "garden" and description["firmware_build"] == "abc"
    assert description["detections"][0]["label"] == "coyote"
    assert description["missing_audio_samples"] == []


def test_missing_audio_is_found_from_the_packets_and_from_the_zeros(tmp_path):
    samples = _noise(4000)
    samples[3000:3200] = 0  # zeros that the packet times do not explain
    samples[500:510] = 0  # too short to be a lost packet
    folder = _capture(tmp_path, samples=samples, frames=[(0, 1000), (1400, 2500)])
    description = json.loads(_packed(tmp_path, [folder])[0][f"s1_{NODE}.json"])
    assert description["missing_audio_samples"] == [[1000, 1400], [3000, 3200], [3900, 4000]]
    assert description["missing_audio_fraction"] == pytest.approx(700 / 4000)


def test_the_same_captures_give_the_same_bytes(tmp_path):
    folders = [_capture(tmp_path, samples=_noise(2000), frames=[(0, 2000)], session=name) for name in ("s1", "s2")]
    assert _packed(tmp_path, folders, "a.tar")[1] == _packed(tmp_path, folders[::-1], "b.tar")[1]


def test_a_channel_count_that_does_not_fit_is_refused(tmp_path):
    folder = _capture(tmp_path, samples=_noise(2000)[:, :3], frames=[(0, 2000)])
    with pytest.raises(ValueError, match="do not fit"):
        _packed(tmp_path, [folder])
