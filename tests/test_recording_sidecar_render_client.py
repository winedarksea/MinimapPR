"""The ambisonics sidecar RPC writes/reads its WAVs in worker threads, never on the event loop."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path

import numpy as np

import minimappr.recording_render.sidecar_render_client as client_module
from minimappr.recording_render.sidecar_render_client import SidecarRenderClientMixin

CAPTURE_RATE_HZ = 16_000


class _Response:
    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return {"sample_rate_hz": CAPTURE_RATE_HZ}


class _Http:
    async def post(self, url: str, json: dict) -> _Response:
        return _Response()


class _Client(SidecarRenderClientMixin):
    def __init__(self) -> None:
        self._http = _Http()
        self._sidecar_url = "http://sidecar"
        self._iamf_ambi_profile = "parametric_v2"


def test_ambisonics_rpc_wav_io_runs_off_the_event_loop(tmp_path: Path, monkeypatch) -> None:
    io_thread_ids: list[int] = []

    def fake_write_wav(path, channels, sample_rate_hz) -> None:
        io_thread_ids.append(threading.get_ident())

    def fake_read_wav_channels(path, *, expected_channels):
        io_thread_ids.append(threading.get_ident())
        return np.zeros((expected_channels, 8), dtype=np.float32), CAPTURE_RATE_HZ

    monkeypatch.setattr(client_module, "_write_wav", fake_write_wav)
    monkeypatch.setattr(client_module, "_read_wav_channels", fake_read_wav_channels)

    async def run() -> tuple[np.ndarray, int]:
        bed = await _Client()._encode_ambisonic_bed_rust(np.zeros((4, 8), np.float32), CAPTURE_RATE_HZ, tmp_path)
        return bed, threading.get_ident()

    bed, loop_thread_id = asyncio.run(run())
    assert bed.shape == (4, 8)
    assert len(io_thread_ids) == 2 and loop_thread_id not in io_thread_ids
