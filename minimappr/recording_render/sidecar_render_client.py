"""HTTP client method for the Rust sidecar's offline ambisonics render endpoint.

Mixed into ``IamfPipeline``; expects ``self._http`` (``httpx.AsyncClient`` or
None), ``self._sidecar_url`` and ``self._iamf_ambi_profile``. Kept as methods
(not a separate client object) so callers and tests can swap individual RPCs
on the pipeline instance.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Optional

import httpx
import numpy as np
from numpy.typing import NDArray

from minimappr.core.ambi_atob import SIRITH_MIC_POSITIONS_M
from minimappr.recording_render.wav_io import _read_wav_channels, _write_wav

logger = logging.getLogger(__name__)


class SidecarRenderClientMixin:
    """Rust sidecar ambisonics RPC (file-path IPC).

    Object extraction no longer goes through the sidecar: the Python LCMV
    extractor (``object_render``) is the reference; a Rust port is R16.
    """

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
        # The bed input can be minutes of 4-channel audio: never write it on the event loop.
        await asyncio.to_thread(_write_wav, input_path, raw_channels, capture_rate_hz)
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
        channels, sample_rate_hz = await asyncio.to_thread(_read_wav_channels, output_path, expected_channels=4)
        if sample_rate_hz != capture_rate_hz:
            raise ValueError("ambisonics sidecar WAV has a mismatched sample rate")
        return channels
