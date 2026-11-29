"""Per-track object beamforming: Rust sidecar first, in-process Python fallback.

Mixed into ``IamfPipeline``; expects ``self._db``, ``self._http`` and the MVDR
settings set in ``IamfPipeline.__init__``, plus ``_mvdr_beamform_rust`` from
``SidecarRenderClientMixin``.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, Optional

import httpx
import numpy as np
from numpy.typing import NDArray

from minimappr.core.ambi_atob import SIRITH_MIC_POSITIONS_M
from minimappr.recording_render.render_types import SUBTRACT_BLOCK, TrackTrajectory
from minimappr.recording_render.sensor_identifiers import _node_id_from_sensor_id
from minimappr.recording_render.trajectory_geometry import _interpolate_waypoints

logger = logging.getLogger(__name__)


class ObjectBeamformingMixin:
    """Beamform one track trajectory to a mono object signal."""

    _db: Any
    _http: Optional[httpx.AsyncClient]
    _mvdr_diagonal_loading: float
    _iamf_object_band_split_enabled: bool

    async def _registered_mic_positions(
        self,
        stream_key: str,
        channel_count: int,
    ) -> NDArray[np.float64] | None:
        """Registered node geometry for the recording's node, when available.

        Falls back to None (Sirith default downstream) when the node is
        unknown or its sensor offsets don't match the channel count.
        """
        node_id = _node_id_from_sensor_id(stream_key)
        lookup = getattr(self._db, "get_node_by_id", None)
        if not callable(lookup):
            return None
        try:
            node = await lookup(node_id)
        except Exception:  # pragma: no cover - storage backends vary in tests
            return None
        if not isinstance(node, dict):
            return None
        offsets = node.get("sensor_offsets_m")
        if not isinstance(offsets, list) or len(offsets) < channel_count:
            return None
        try:
            positions = np.asarray(offsets[:channel_count], dtype=np.float64)
        except (TypeError, ValueError):
            return None
        if positions.shape != (channel_count, 3):
            return None
        return positions

    async def _mvdr_beamform(
        self,
        channels: NDArray[np.float32],
        traj: TrackTrajectory,
        capture_rate_hz: int,
        mic_positions_m: NDArray[np.float64] | None = None,
        work_dir: Path | None = None,
    ) -> NDArray[np.float32]:
        """Beamform one track trajectory to a mono object signal.

        Prefer the Rust /api/v1/capture/render/mvdr endpoint when configured,
        but fall back to the in-process Python MVDR beamformer if that RPC
        fails. The offline renderer already has the extracted channel windows,
        so a transient sidecar read error should degrade performance, not
        convert the whole recording into a failed session.
        """
        if self._http is not None:
            try:
                return await self._mvdr_beamform_rust(channels, traj, capture_rate_hz, work_dir)
            except (httpx.HTTPError, KeyError, ValueError) as exc:
                logger.warning(
                    "MVDR rust beamform failed for track %s; falling back to Python beamformer: %s",
                    traj.track_id,
                    str(exc) or exc.__class__.__name__,
                )

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, self._mvdr_beamform_python, channels, traj, capture_rate_hz, mic_positions_m
        )

    def _mvdr_beamform_python(
        self,
        channels: NDArray[np.float32],
        traj: TrackTrajectory,
        capture_rate_hz: int,
        mic_positions_m: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float32]:
        """Pure-Python MVDR beamformer for offline rendering.

        Delegates to :class:`BlockTrajectoryRenderer` (Hann overlap-add) so
        independently estimated MVDR weights change smoothly instead of
        stepping at block boundaries. Trajectory interpolation stays here.
        """
        from minimappr.core.beamforming import BlockTrajectoryRenderer, MVDRBeamformer

        if not traj.waypoints:
            return np.zeros(channels.shape[1], dtype=np.float32)

        positions = mic_positions_m if mic_positions_m is not None else SIRITH_MIC_POSITIONS_M
        renderer = BlockTrajectoryRenderer(
            beamformer=MVDRBeamformer(diagonal_loading=self._mvdr_diagonal_loading),
            block_size=SUBTRACT_BLOCK,
            omni_blend_above_cutoff=self._iamf_object_band_split_enabled,
        )
        return renderer.render(
            channels,
            np.asarray(positions, dtype=np.float64),
            capture_rate_hz,
            lambda sample_mid: _interpolate_waypoints(traj.waypoints, sample_mid),
            active_range=(traj.waypoints[0][0], traj.waypoints[-1][0]),
        )
