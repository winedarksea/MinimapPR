"""Effector driver for Reolink PTZ cameras over their HTTP API.

Chosen with ``transport.driver = "reolink"``. It exists beside the ONVIF driver
because ONVIF on these cameras has no position readback and only continuous
moves, while the HTTP API reports motor positions.

Aiming is refused for now: the position counts have no known scale until the
camera is measured (``scripts/probe_reolink_ptz.py``), and a guessed scale would
point the camera somewhere arbitrary.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from minimappr.core.effectors.base import EffectorCapabilities, EffectorCommand, ExecutionResult
from minimappr.core.effectors.reolink_http import ReolinkHttpClient

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ReolinkLiveViewConfig:
    # The camera scales the picture itself; 16:9, about 50 kB instead of 630 kB.
    width: int = 896
    height: int = 512


class ReolinkPtzDriver:
    def __init__(
        self,
        *,
        effector_id: str,
        client: ReolinkHttpClient,
        live_view: ReolinkLiveViewConfig | None = None,
    ) -> None:
        self._effector_id = effector_id
        self._client = client
        self._live_view = live_view or ReolinkLiveViewConfig()
        self._self_movement_sources: list[str] = []
        self._model: str | None = None
        self._armed = False

    async def connect(self) -> None:
        await self._client.login()
        self._model = (await self._client.device_info()).get("model")
        self._self_movement_sources = await self._client.self_movement_sources()
        if self._self_movement_sources:
            logger.warning(
                "ptz node %s moves on its own (%s); aiming is refused until that is turned off",
                self._effector_id,
                ", ".join(self._self_movement_sources),
            )

    async def close(self) -> None:
        await self._client.close()

    async def get_capabilities(self) -> EffectorCapabilities:
        return EffectorCapabilities(
            snapshot_strategies=["reolink_http"],
            selected_snapshot_strategy="reolink_http",
            has_zoom=True,
            extra={"model": self._model, "self_movement_sources": list(self._self_movement_sources)},
        )

    async def arm(self, *, zone_id: str | None = None) -> bool:
        del zone_id
        self._armed = True
        return True

    async def disarm(self) -> bool:
        self._armed = False
        return True

    async def execute(self, command: EffectorCommand) -> ExecutionResult:
        del command
        if self._self_movement_sources:
            return ExecutionResult(
                status="REJECTED", failure_class=f"camera_moves_itself:{self._self_movement_sources[0]}"
            )
        return ExecutionResult(status="REJECTED", failure_class="movement_not_measured")

    async def get_status(self) -> dict[str, Any]:
        await self._client.position()
        return {"state": "idle", "armed": self._armed}

    async def snapshot(self, *, dest_path: Path) -> Path:
        jpeg = await self._client.still_jpeg()

        def _write() -> None:
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(jpeg)

        await asyncio.to_thread(_write)
        return dest_path

    async def live_frame(self) -> bytes:
        return await self._client.still_jpeg(width=self._live_view.width, height=self._live_view.height)
