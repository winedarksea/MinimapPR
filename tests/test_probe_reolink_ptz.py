"""The movement probe against a simulated motor on a virtual clock (nothing real moves)."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from minimappr.core.effectors.reolink_http import PtzDirection, ReolinkCameraError, ReolinkHttpClient
from scripts.probe_reolink_ptz import ProbeConfig, ReolinkMotionProbe, estimate_counts_per_turn
from tests.fake_reolink_camera import FAKE_CAMERA_PASSWORD, FakeReolinkCamera

_COUNTS_PER_TURN = 3600
_TILT_RANGE = (0, 900)
_ZOOM_RANGE = (0, 28)
_COAST_SECONDS = 0.3
_READ_DELAY_SECONDS = 0.25


class _VirtualClock:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += seconds
        await asyncio.sleep(0)


class _MovingCamera(FakeReolinkCamera):
    """Speed s turns s * 10 counts/s and coasts for 0.3 s after Stop."""

    def __init__(self, clock: _VirtualClock) -> None:
        super().__init__()
        self._clock = clock
        self._pan, self._tilt, self._zoom = 25.0, 115.0, 0.0
        self._velocity = (0.0, 0.0, 0.0)
        self._updated = 0.0
        self._stops_at: float | None = None
        self.moving = False

    def _advance(self) -> None:
        end = self._clock.now if self._stops_at is None else min(self._clock.now, self._stops_at)
        elapsed = max(0.0, end - self._updated)
        self._pan = (self._pan + self._velocity[0] * elapsed) % _COUNTS_PER_TURN
        self._tilt = min(max(self._tilt + self._velocity[1] * elapsed, _TILT_RANGE[0]), _TILT_RANGE[1])
        self._zoom = min(max(self._zoom + self._velocity[2] * elapsed, _ZOOM_RANGE[0]), _ZOOM_RANGE[1])
        self._updated = self._clock.now

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        self._advance()
        response = await super()._handle(request)
        if request.url.params["cmd"] == "PtzCtrl" and response.json()[0]["code"] == 0:
            parameters = self.commands[-1][1]
            if parameters["op"] == "Stop":
                self._stops_at = self._clock.now + _COAST_SECONDS
                self.moving = False
            else:
                rate = parameters["speed"] * 10.0
                self._velocity = {
                    "Right": (rate, 0.0, 0.0),
                    "Left": (-rate, 0.0, 0.0),
                    "Up": (0.0, rate, 0.0),
                    "Down": (0.0, -rate, 0.0),
                    "ZoomInc": (0.0, 0.0, rate / 20.0),
                    "ZoomDec": (0.0, 0.0, -rate / 20.0),
                }[parameters["op"]]
                self._stops_at = None
                self.moving = True
        if request.url.params["cmd"] == "GetPtzCurPos":
            self._clock.now += _READ_DELAY_SECONDS
            position = {"Ppos": int(self._pan), "Tpos": int(self._tilt), "Zpos": int(self._zoom)}
            return httpx.Response(200, json=[{"code": 0, "value": {"PtzCurPos": position}}])
        return response


def _probe() -> tuple[ReolinkMotionProbe, _MovingCamera]:
    clock = _VirtualClock()
    camera = _MovingCamera(clock)
    client = ReolinkHttpClient(
        host="192.0.2.1", port=80, username="admin", password=FAKE_CAMERA_PASSWORD, transport=camera.transport()
    )
    return ReolinkMotionProbe(client, config=ProbeConfig(), clock=clock), camera


@pytest.mark.asyncio
async def test_probe_recovers_the_simulated_motor() -> None:
    probe, camera = _probe()
    report = await probe.run()

    assert report["full_turn"]["counts_per_turn"] == pytest.approx(_COUNTS_PER_TURN, rel=0.01)
    right, left, up, down = report["bursts"][4:8]
    assert right["pan_change"] > 0 > left["pan_change"]
    assert up["tilt_change"] > 0 > down["tilt_change"]
    assert right["pan_coast_after_stop"] == pytest.approx(8 * 10 * _COAST_SECONDS, abs=2)
    assert report["unattended_move"]["stops_by_itself"] is False
    assert [end["position"]["tilt_counts"] for end in report["tilt_ends"]] == [900, 0]
    assert [end["position"]["zoom_counts"] for end in report["zoom_ends"]] == [28, 0]
    assert not any(end["flipped_over"] for end in report["tilt_ends"])
    assert all(end["reached_end"] for end in report["tilt_ends"] + report["zoom_ends"])
    assert report["center_on_region"]["accepted"] is True
    assert camera.moving is False


@pytest.mark.parametrize("interruption", [ReolinkCameraError("timeout"), asyncio.CancelledError()])
@pytest.mark.asyncio
async def test_interrupted_move_still_stops_the_camera(interruption: BaseException) -> None:
    probe, camera = _probe()
    with pytest.raises(type(interruption)):
        async with probe._moving(PtzDirection.RIGHT, 8):
            assert camera.moving is True
            raise interruption
    assert camera.moving is False


def test_counts_per_turn_needs_a_wrap() -> None:
    assert estimate_counts_per_turn([(t * 0.25, t * 50) for t in range(20)]) is None
    turning_left = [(t * 0.25, (300 - t * 50) % 7200) for t in range(20)]
    assert estimate_counts_per_turn(turning_left) == pytest.approx(7200)
