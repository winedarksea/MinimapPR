"""Waiting until an ONVIF camera faces its target, and when that cannot be known."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from minimappr.core.effectors.base import EffectorCapabilities, EffectorCommand
from minimappr.core.effectors.onvif_arrival import OnvifArrivalConfig, arrival_failure
from tests.test_effector_onvif_driver import _driver

_FAST = OnvifArrivalConfig(tolerance_deg=1.5, poll_seconds=0.001, limit_seconds=0.03)


async def _failure(positions: list, *, pan_deg: float = 90.0) -> str | None:
    remaining = list(positions)

    async def _read():
        return remaining.pop(0) if len(remaining) > 1 else remaining[0]

    return await arrival_failure(_read, pan_deg=pan_deg, tilt_deg=10.0, config=_FAST)


@pytest.mark.asyncio
async def test_arrival_is_judged_by_angle_not_by_standing_still() -> None:
    # A camera that has not started yet reads the same twice.
    assert await _failure([(0.0, 0.0), (0.0, 0.0), (60.0, 5.0), (89.0, 10.0)]) is None
    assert await _failure([(-179.5, 10.0)], pan_deg=180.0) is None
    assert await _failure([(60.0, 10.0)]) == "did_not_converge"
    assert await _failure([None]) == "arrival_unconfirmed"


@pytest.mark.asyncio
@pytest.mark.parametrize(("strategy", "expected"), [("AbsoluteMove", "did_not_converge"), ("ContinuousMove", None)])
async def test_only_moves_that_answer_early_are_waited_for(tmp_path, strategy: str, expected: str | None) -> None:
    driver = _driver(tmp_path)
    driver._arrival = _FAST
    driver._ptz_service = AsyncMock()
    driver._capabilities = EffectorCapabilities(selected_movement_strategy=strategy)
    # Set by hand: a timed move would really wait.
    driver._move_via_selected_strategy = AsyncMock()  # type: ignore[method-assign]
    elsewhere = SimpleNamespace(Position=SimpleNamespace(PanTilt=SimpleNamespace(x=-0.9, y=0.9)))
    driver._ptz_service.GetStatus.return_value = elsewhere
    assert (await driver.execute(EffectorCommand(target_position_m=(5.0, 5.0, 2.0)))).status == "COMPLETED"
    # A status poll in between must not make "where it is" look like "where it was sent".
    await driver.get_status()
    assert await driver.wait_for_arrival() == expected
