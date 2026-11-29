"""R15 qualification, acceptance 6 (opt-in): a 30-minute session records, renders and re-renders.

Set ``MINIMAPPR_QUALIFICATION_LONG_SESSION_SECONDS=1800`` to run (skipped otherwise). Three birds
(real field clips: robin, tanager, white-throated sparrow) sing on a perched schedule around one
tetra for the whole session; the audio is replayed frame by frame through the live
``MultiSensorBuffer`` into a production-built capture manager (raw-store write-through, the
300 s in-memory bound forces the render to read the raw store), one packet in ~100 s is lost.
After the render, the session is re-rendered from its stored raw audio with the CLI.

Checked: every export is sample-exact to the session length (no truncation), lost packets show up
as uncovered samples (not splices), the re-render finds the same objects. One object per bird is
expected and xfails with the count while the offline localizer over-segments (M7 follow-up).
Measured: feed and render real-time factors, peak RSS, disk use. Disk guard: aborts if free space
drops below ``MINIMUM_FREE_DISK_BYTES``; the workspace is deleted afterwards.
"""

from __future__ import annotations

import asyncio
import json
import os
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile

from minimappr.core.capture_write_through import CaptureWriteThroughConfig
from minimappr.recording_render.session_manifest import load_session_manifest
from minimappr.spatial_audio.geometry import SIRITH_MIC_POSITIONS_M
from tests.object_render_simulation import CENTRED_POSITIONS_M, render_source_to_microphones
from tests.qualification.qualification_session_support import (
    FRAME_SAMPLES,
    NANOSECONDS_PER_SECOND,
    record_session,
    recording_settings,
)

DURATION_ENVIRONMENT_VARIABLE = "MINIMAPPR_QUALIFICATION_LONG_SESSION_SECONDS"
SAMPLE_RATE_HZ = 48_000
SESSION_START_NS = 1_764_400_000_000_000_000
NODE_ID = "tetra-long"
NODE_POSITION_M = (0.0, 0.0, 1.5)
FIELD_AUDIO = Path(__file__).resolve().parents[1] / "fixtures" / "field_audio"
# (clip, centroid-relative position m, first call s, call period s, call length s)
BIRDS = (
    ("amro_song_xc132864.wav", (9.0, 4.0, 1.0), 0.5, 6.0, 2.0),
    ("scta_song_xc795439.wav", (-6.0, 8.0, 0.5), 2.6, 6.0, 2.0),
    ("wtsp_whistle_xc569523.wav", (-3.0, -10.0, 2.0), 4.4, 9.0, 2.5),
)
CALL_PEAK_RMS = 0.03
SENSOR_NOISE_RMS = 3e-4
CHUNK_SECONDS = 30.0
LOST_FRAME_EVERY = 5000  # one lost packet per ~100 s
MINIMUM_FREE_DISK_BYTES = 10 * 1024**3
TERMINAL_WAIT_SECONDS = 3 * 3600.0
REPO_ROOT = Path(__file__).resolve().parents[2]


class DiskSpaceGuardError(RuntimeError):
    pass


def _session_seconds() -> float:
    value = os.environ.get(DURATION_ENVIRONMENT_VARIABLE)
    if not value:
        pytest.skip(f"set {DURATION_ENVIRONMENT_VARIABLE}=1800 to run the 30-minute session")
    return float(value)


def _guard_disk(path: Path, low_water: list) -> None:
    free = shutil.disk_usage(path).free
    low_water[0] = min(low_water[0], free)
    if free < MINIMUM_FREE_DISK_BYTES:
        raise DiskSpaceGuardError(f"free disk {free / 1024**3:.1f} GB < {MINIMUM_FREE_DISK_BYTES / 1024**3:.0f} GB: aborted")


def _rendered_calls() -> list[tuple[np.ndarray, float, float]]:
    calls = []
    for clip, position, first_s, period_s, length_s in BIRDS:
        dry, rate = soundfile.read(str(FIELD_AUDIO / clip), dtype="float64")
        assert rate == SAMPLE_RATE_HZ
        dry = dry[: int(length_s * SAMPLE_RATE_HZ)] * np.hanning(int(length_s * SAMPLE_RATE_HZ))
        dry *= CALL_PEAK_RMS / np.sqrt(np.mean(dry**2))
        calls.append((render_source_to_microphones(dry, np.asarray(position), CENTRED_POSITIONS_M), first_s, period_s))
    return calls


def _session_frames(total_samples: int, workspace: Path, lost: list, low_water: list):
    """Chunked synthesis -> 960-sample frames (None = lost packet); checks disk once per chunk."""
    rng = np.random.default_rng(1800)
    calls = _rendered_calls()
    chunk_samples = int(CHUNK_SECONDS * SAMPLE_RATE_HZ)
    for chunk_start in range(0, total_samples, chunk_samples):
        _guard_disk(workspace, low_water)
        chunk_stop = min(chunk_start + chunk_samples, total_samples)
        chunk = rng.standard_normal((4, chunk_stop - chunk_start)) * SENSOR_NOISE_RMS
        for rendered, first_s, period_s in calls:
            length = rendered.shape[1]
            first_call = max(0, int(np.floor((chunk_start - length) / SAMPLE_RATE_HZ / period_s)))
            for call in range(first_call, 10**9):
                start = int((first_s + call * period_s) * SAMPLE_RATE_HZ)
                if start >= chunk_stop:
                    break
                lo, hi = max(start, chunk_start), min(start + length, chunk_stop)
                if hi > lo:
                    chunk[:, lo - chunk_start : hi - chunk_start] += rendered[:, lo - start : hi - start]
        chunk = (np.round(np.clip(chunk, -1.0, 1.0 - 2**-15) * 32768.0) / 32768.0).astype(np.float32)
        for offset in range(0, chunk.shape[1], FRAME_SAMPLES):
            slot = (chunk_start + offset) // FRAME_SAMPLES
            if slot % LOST_FRAME_EVERY == LOST_FRAME_EVERY - 1:
                lost[0] += 1
                yield slot, None
            else:
                yield slot, chunk[:, offset : offset + FRAME_SAMPLES]


def _directory_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in Path(path).rglob("*") if item.is_file())


def _peak_rss_megabytes(who: int = resource.RUSAGE_SELF) -> float:
    peak = resource.getrusage(who).ru_maxrss
    return peak / (1 << 20) if sys.platform == "darwin" else peak / 1024


def test_thirty_minute_session_renders_without_truncation_and_rerenders(tmp_path, qualification_measurements, capsys):
    duration_s = _session_seconds()
    workspace = tmp_path / "long_session"
    workspace.mkdir()
    low_water = [shutil.disk_usage(workspace).free]
    total_samples = int(duration_s * SAMPLE_RATE_HZ) // FRAME_SAMPLES * FRAME_SAMPLES
    session_seconds = total_samples / SAMPLE_RATE_HZ
    lost = [0]
    node_row = {"position_m": list(NODE_POSITION_M), "orientation": {"yaw_deg": 0.0}, "sensor_offsets_m": SIRITH_MIC_POSITIONS_M.tolist()}
    try:
        session = asyncio.run(record_session(
            workspace=workspace, node_id=NODE_ID, node_row=node_row, audio_start_ns=SESSION_START_NS,
            sample_rate_hz=SAMPLE_RATE_HZ, frame_source=_session_frames(total_samples, workspace, lost, low_water),
            duration_s=session_seconds, settings=recording_settings(workspace, session_seconds),
            terminal_wait_seconds=TERMINAL_WAIT_SECONDS,
        ))
        _guard_disk(workspace, low_water)
        assert session.state == "completed", (session.error, session.render_errors)
        # Past the in-memory capture bound the render must read the raw store (R10).
        in_memory_bound_s = CaptureWriteThroughConfig().in_memory_capture_bound_seconds
        assert session.render_audio_source == ("raw_store" if session_seconds > in_memory_bound_s else "capture_buffer")
        for export_format in ("adm", "ambix", "stems", "trajectories", "raw", "iamf"):
            assert session.render_status[export_format] == "completed", (export_format, session.render_errors)
        manifest = load_session_manifest(session.manifest_path)
        exports_dir = session.manifest_path.parent
        lengths = {"ambix_3oa": soundfile.info(str(exports_dir / f"{session.session_id}_ambix_3oa.wav")).frames,
                   "adm": soundfile.info(str(exports_dir / f"{session.session_id}_adm.wav")).frames,
                   "residual_bed": soundfile.info(str(exports_dir / manifest.bed.bed_file)).frames}
        lengths.update({f"stem:{e.source_id}": soundfile.info(str(exports_dir / e.stem_file)).frames for e in manifest.objects})
        summary = json.loads((exports_dir / f"{session.session_id}_object_render.json").read_text())
        disk = {"raw_store_bytes": _directory_bytes(session.raw_store_path), "work_dir_bytes": _directory_bytes(session.work_dir)}

        started = time.perf_counter()
        completed = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "rerender_recording_from_raw.py"), str(session.raw_store_path),
             "--output-dir", str(workspace / "rerender"), "--db", str(session.db_path), "--formats", "stems,trajectories"],
            capture_output=True, text=True, check=False, cwd=REPO_ROOT, env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
        )
        rerender_seconds = time.perf_counter() - started
        assert completed.returncode == 0, completed.stderr[-4000:]
        rerender = json.loads(completed.stdout)
        disk["rerender_bytes"] = _directory_bytes(workspace / "rerender")
        measured = {
            "session_seconds": session_seconds, "expected_frames": total_samples, "export_frames": lengths,
            "object_count": session.object_count, "objects": [(e.source_id, e.label) for e in manifest.objects],
            "render_audio_source": session.render_audio_source, "lost_frames": lost[0], "uncovered_samples": summary["audio"][0]["uncovered_sample_count"],
            "feed_seconds": round(session.feed_seconds, 1), "render_seconds": round(session.render_seconds, 1),
            "render_rtf": round(session.render_seconds / session_seconds, 4),
            "rerender_seconds": round(rerender_seconds, 1), "rerender_rtf": round(rerender_seconds / session_seconds, 4),
            "rerender_object_count": rerender["object_count"], "peak_rss_mb": round(_peak_rss_megabytes()),
            "rerender_cli_peak_rss_mb": round(_peak_rss_megabytes(resource.RUSAGE_CHILDREN)),
            "disk": disk, "min_free_disk_gb": round(low_water[0] / 1024**3, 1), "notes": list(manifest.notes),
        }
        qualification_measurements["long_session"] = measured
        with capsys.disabled():
            print("\nR15 long session:", json.dumps(measured, indent=1, default=str))
        assert all(frames == total_samples for frames in lengths.values()), lengths
        if session.render_audio_source == "raw_store":  # the raw store marks lost frames (R6); see report for the mirror
            assert measured["uncovered_samples"] == lost[0] * FRAME_SAMPLES
        assert session.object_count >= len(BIRDS), manifest.notes
        assert rerender["object_count"] == session.object_count
        assert {a["status"] for a in rerender["artifacts"].values()} == {"completed"}
        assert session.start_time_ns + int(round(session_seconds * NANOSECONDS_PER_SECOND)) == session.end_time_ns
        if session.object_count != len(BIRDS):
            # 2026-11-29: 7 objects for 3 perched birds over 30 min (M7 offline track over-segmentation).
            pytest.xfail(f"offline localizer split {len(BIRDS)} birds into {session.object_count} objects: {manifest.notes}")
    finally:
        shutil.rmtree(workspace, ignore_errors=True)
