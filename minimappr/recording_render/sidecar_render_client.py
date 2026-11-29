"""HTTP client methods for the Rust sidecar's offline render/encode endpoints.

Mixed into ``IamfPipeline``; expects ``self._http`` (``httpx.AsyncClient`` or
None), ``self._sidecar_url`` and ``self._iamf_ambi_profile``. Kept as methods
(not a separate client object) so callers and tests can swap individual RPCs
on the pipeline instance.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import httpx
import numpy as np
from numpy.typing import NDArray

from minimappr.core.ambi_atob import SIRITH_MIC_POSITIONS_M
from minimappr.recording_render.render_types import (
    OUTPUT_RATE_HZ,
    SAMPLES_PER_FRAME,
    LoudnessMeasurement,
    TrackTrajectory,
)
from minimappr.recording_render.wav_io import _read_wav_channels, _write_wav
from minimappr.utils.audio import read_wav_mono

logger = logging.getLogger(__name__)


class SidecarRenderClientMixin:
    """Rust sidecar ambisonics / MVDR / IAMF RPCs (file-path and JSON IPC)."""

    _http: Optional[httpx.AsyncClient]
    _sidecar_url: Optional[str]
    _iamf_ambi_profile: str

    async def _encode_ambisonic_bed_rust(
        self,
        raw_channels: NDArray[np.float32],
        capture_rate_hz: int,
        work_dir: Path,
    ) -> NDArray[np.float32]:
        assert self._http is not None
        input_path = work_dir / "ambisonics_input.wav"
        output_path = work_dir / "ambisonics_sidecar.wav"
        _write_wav(input_path, raw_channels, capture_rate_hz)
        payload = {
            "input_wav_path": str(input_path),
            "output_wav_path": str(output_path),
            "mic_positions_m": SIRITH_MIC_POSITIONS_M.tolist(),
            "profile": self._iamf_ambi_profile,
        }
        response = await self._http.post(
            f"{self._sidecar_url}/api/v1/capture/render/ambisonics",
            json=payload,
        )
        response.raise_for_status()
        data = response.json()
        if int(data.get("sample_rate_hz", 0)) != int(capture_rate_hz):
            raise ValueError("ambisonics sidecar returned a mismatched sample rate")
        channels, sample_rate_hz = _read_wav_channels(output_path, expected_channels=4)
        if sample_rate_hz != capture_rate_hz:
            raise ValueError("ambisonics sidecar WAV has a mismatched sample rate")
        return channels

    async def _mvdr_beamform_rust(
        self,
        channels: NDArray[np.float32],
        traj: TrackTrajectory,
        capture_rate_hz: int,
        work_dir: Path | None = None,
    ) -> NDArray[np.float32]:
        """Call the Rust MVDR endpoint for one track trajectory."""
        assert self._http is not None
        if work_dir is not None:
            try:
                return await self._mvdr_beamform_rust_file(
                    channels,
                    traj,
                    capture_rate_hz,
                    work_dir,
                )
            except (httpx.HTTPError, KeyError, ValueError, OSError) as exc:
                logger.warning(
                    "MVDR rust file render failed for track %s; falling back to JSON RPC: %s",
                    traj.track_id,
                    str(exc) or exc.__class__.__name__,
                )

        n_samples = channels.shape[1]
        estimated_json_mb = n_samples * 4 * 8 / 1_000_000  # ~8 bytes per float in JSON
        if estimated_json_mb > 50:
            logger.warning(
                "MVDR payload ~%.0f MB; consider file-based IPC for long sessions",
                estimated_json_mb,
            )

        waypoints_dto = [
            {"sample_offset": s, "position_m": list(pos)}
            for s, pos in traj.waypoints
        ]
        payload = {
            "channels": [ch.tolist() for ch in channels],
            "sample_rate_hz": capture_rate_hz,
            "trajectory": waypoints_dto,
        }
        resp = await self._http.post(
            f"{self._sidecar_url}/api/v1/capture/render/mvdr",
            json=payload,
        )
        resp.raise_for_status()
        data = resp.json()
        return np.asarray(data["samples"], dtype=np.float32)

    async def _mvdr_beamform_rust_file(
        self,
        channels: NDArray[np.float32],
        traj: TrackTrajectory,
        capture_rate_hz: int,
        work_dir: Path,
    ) -> NDArray[np.float32]:
        assert self._http is not None
        safe_track_id = "".join(
            ch if ch.isalnum() or ch in {"-", "_"} else "_"
            for ch in traj.track_id
        )[:80] or "track"
        input_path = work_dir / f"mvdr_input_{safe_track_id}.wav"
        output_path = work_dir / f"mvdr_object_{safe_track_id}.wav"
        _write_wav(input_path, channels, capture_rate_hz)
        waypoints_dto = [
            {"sample_offset": s, "position_m": list(pos)}
            for s, pos in traj.waypoints
        ]
        response = await self._http.post(
            f"{self._sidecar_url}/api/v1/capture/render/mvdr-file",
            json={
                "input_wav_path": str(input_path),
                "output_wav_path": str(output_path),
                "trajectory": waypoints_dto,
            },
        )
        response.raise_for_status()
        data = response.json()
        if int(data.get("sample_rate_hz", 0)) != int(capture_rate_hz):
            raise ValueError("MVDR sidecar returned a mismatched sample rate")
        mono, sample_rate_hz = read_wav_mono(output_path)
        if sample_rate_hz != capture_rate_hz:
            raise ValueError("MVDR sidecar WAV has a mismatched sample rate")
        return mono.astype(np.float32, copy=False)

    async def _encode_iamf_rust(
        self,
        bed_path: Path,
        object_path: Path | None,
        positions_path: Path,
        output_iamf_path: Path,
        bed_loudness: LoudnessMeasurement,
        object_loudness: list[LoudnessMeasurement],
    ) -> bytes | None:
        """POST file paths to the Rust IAMF Opus encoder."""
        assert self._http is not None
        if len(object_loudness) > 1:
            raise ValueError("IAMF base export supports at most one object track")
        payload = {
            "sample_rate_hz": OUTPUT_RATE_HZ,
            "samples_per_frame": SAMPLES_PER_FRAME,
            "bed_wav_path": str(bed_path),
            "object_wav_path": str(object_path) if object_path is not None else None,
            "positions_json_path": str(positions_path),
            "output_iamf_path": str(output_iamf_path),
            "bitrate_per_channel_bps": 128_000,
            "bed_loudness": {
                "integrated_loudness_lufs": bed_loudness.integrated_lufs,
                "true_peak_dbfs": bed_loudness.true_peak_dbfs,
            },
            "object_loudness": [
                {
                    "integrated_loudness_lufs": lm.integrated_lufs,
                    "true_peak_dbfs": lm.true_peak_dbfs,
                }
                for lm in object_loudness
            ],
        }
        resp = await self._http.post(
            f"{self._sidecar_url}/api/v1/capture/encode/iamf",
            json=payload,
        )
        resp.raise_for_status()
        return resp.content or None
