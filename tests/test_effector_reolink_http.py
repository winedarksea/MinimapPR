"""ReolinkHttpClient against a fake camera: login renewal, guards, Stop and secrecy."""

from __future__ import annotations

import asyncio
import logging

import httpx
import pytest

from minimappr.core.effectors.error_redaction import redact_text
from minimappr.core.effectors.reolink_http import (
    PtzDirection,
    ReolinkCameraError,
    ReolinkHttpClient,
    ReolinkHttpConfig,
    ReolinkPosition,
)
from tests.fake_reolink_camera import (
    FAKE_CAMERA_PASSWORD,
    FAKE_FULL_JPEG,
    FAKE_REDUCED_JPEG,
    FakeReolinkCamera,
)


def _client(camera: FakeReolinkCamera, *, password: str = FAKE_CAMERA_PASSWORD, **config) -> ReolinkHttpClient:
    return ReolinkHttpClient(
        host="192.0.2.1",
        port=80,
        username="admin",
        password=password,
        config=ReolinkHttpConfig(**config),
        transport=camera.transport(),
    )


@pytest.mark.asyncio
async def test_reads_position_and_logs_out_on_close() -> None:
    camera = FakeReolinkCamera()
    client = _client(camera)
    assert await client.position() == ReolinkPosition(pan_counts=25, tilt_counts=115, zoom_counts=26)
    await client.close()
    assert camera.valid_tokens == set()


@pytest.mark.asyncio
async def test_expired_login_recovers_for_commands_and_stills() -> None:
    camera = FakeReolinkCamera()
    client = _client(camera)
    await client.position()
    camera.expire_logins()
    await client.position()
    camera.expire_logins()
    assert await client.still_jpeg() == FAKE_FULL_JPEG
    assert await client.still_jpeg(width=896, height=512) == FAKE_REDUCED_JPEG
    assert camera.login_count == 3


@pytest.mark.asyncio
async def test_still_is_retried_when_the_camera_is_busy() -> None:
    camera = FakeReolinkCamera()
    client = _client(camera, still_retry_delay_seconds=0.0)
    camera.stills_to_refuse = 2
    assert await client.still_jpeg() == FAKE_FULL_JPEG
    camera.stills_to_refuse = 3
    with pytest.raises(ReolinkCameraError) as busy:
        await client.still_jpeg()
    assert busy.value.reason == "camera_busy"


@pytest.mark.asyncio
async def test_concurrent_requests_share_one_renewed_login() -> None:
    camera = FakeReolinkCamera()
    client = _client(camera)
    await client.position()
    camera.expire_logins()
    await asyncio.gather(*(client.position() for _ in range(6)))
    assert camera.login_count == 2


@pytest.mark.asyncio
async def test_lease_is_renewed_before_it_ends() -> None:
    camera = FakeReolinkCamera()
    client = _client(camera, login_renewal_margin_seconds=3600.0)
    await client.position()
    await client.position()
    assert camera.login_count == 2


@pytest.mark.asyncio
async def test_a_failed_early_renewal_keeps_the_login_that_still_works() -> None:
    camera = FakeReolinkCamera()
    client = _client(camera, login_renewal_margin_seconds=3600.0)
    await client.position()
    client._password = "changed-meanwhile"
    await client.position()
    await client.position()
    assert camera.login_count == 2, "a rejected login is not tried again at once"
    camera.expire_logins()
    with pytest.raises(ReolinkCameraError) as rejected:
        await client.position()
    assert (rejected.value.reason, camera.login_count) == ("login_rejected", 2)


@pytest.mark.asyncio
async def test_stop_does_not_wait_for_a_login_renewal() -> None:
    camera = FakeReolinkCamera()
    client = _client(camera, login_renewal_margin_seconds=3600.0)
    await client.position()
    camera.answer_delays["Login"] = 3600.0
    renewal = asyncio.create_task(client.position())
    await asyncio.sleep(0.01)
    async with asyncio.timeout(1.0):
        await client.stop()
    renewal.cancel()


@pytest.mark.asyncio
async def test_failures_carry_a_reason_and_no_secret(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    wrong_password = "planted-wrong-password"
    with pytest.raises(ReolinkCameraError) as rejected:
        await _client(FakeReolinkCamera(), password=wrong_password).position()
    assert rejected.value.reason == "login_rejected"

    camera = FakeReolinkCamera()
    client = _client(camera, request_timeout_seconds=0.05)
    await client.position()
    camera.refused_commands.add("GetPtzCurPos")
    with pytest.raises(ReolinkCameraError) as refused:
        await client.position()
    assert refused.value.reason == "command_refused"

    def _refuse_connection(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"cannot reach {request.url} {FAKE_CAMERA_PASSWORD}")

    unreachable_client = ReolinkHttpClient(
        host="192.0.2.1", port=80, username="admin", password=FAKE_CAMERA_PASSWORD,
        transport=httpx.MockTransport(_refuse_connection),
    )
    with pytest.raises(ReolinkCameraError) as unreachable:
        await unreachable_client.position()
    assert unreachable.value.reason == "unreachable"

    visible = caplog.text + "".join(str(error.value) for error in (rejected, refused, unreachable))
    assert "HTTP Request" in visible, "the httpx request log is what this test guards"
    for secret in (wrong_password, FAKE_CAMERA_PASSWORD, *camera.issued_tokens):
        assert secret not in visible


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({}, []),
        # aiTrack names the method here; bSmartTrack is the switch.
        ({"ai_config": {"aiTrack": 1, "bSmartTrack": 1}}, ["person_tracking"]),
        ({"ai_config": {"aiTrack": 1}}, ["person_tracking"]),
        ({"ai_config": {"aiTrack": 0}}, []),
        ({"ai_config": {}}, ["person_tracking_unknown"]),
        ({"patrols": [{"enable": 0, "running": 0}, {"enable": 1, "running": 0}]}, ["patrol"]),
        ({"guard": {"benable": 1}}, ["return_to_guard"]),
        ({"refused_commands": {"GetPtzGuard"}}, ["return_to_guard_unknown"]),
    ],
)
@pytest.mark.asyncio
async def test_self_movement_sources(change: dict, expected: list[str]) -> None:
    camera = FakeReolinkCamera()
    for name, value in change.items():
        setattr(camera, name, value)
    assert await _client(camera).self_movement_sources() == expected


@pytest.mark.asyncio
async def test_move_clamps_speed_and_stop_is_retried() -> None:
    camera = FakeReolinkCamera()
    client = _client(camera)
    await client.start_moving(PtzDirection.LEFT, speed=500)
    assert camera.commands[-1] == ("PtzCtrl", {"channel": 0, "op": "Left", "speed": 64})

    camera.stops_to_refuse = 2
    await client.stop()
    assert [parameters["op"] for _, parameters in camera.commands[1:]] == ["Stop"] * 3

    camera.stops_to_refuse = 3
    with pytest.raises(ReolinkCameraError):
        await client.stop()


def test_redaction_removes_urls_encoded_passwords_and_parameters() -> None:
    text = redact_text(
        "GET http://h/api.cgi?token=abc failed for planted%26Pass%2Fword%2B42, password=xyz",
        secrets=[FAKE_CAMERA_PASSWORD],
    )
    assert text == "GET <url> failed for <redacted>, password=<redacted>"


@pytest.mark.asyncio
async def test_a_position_asked_for_before_the_stop_is_not_taken_for_the_resting_one() -> None:
    camera = FakeReolinkCamera()
    client = _client(camera)
    await client.login()
    is_asked, may_answer = asyncio.Event(), asyncio.Event()
    command = client.command

    async def _command(name: str, *args, **kwargs):
        answer = await command(name, *args, **kwargs)
        if name == "GetPtzCurPos":
            is_asked.set()
            await may_answer.wait()
        return answer

    client.command = _command
    reading = asyncio.create_task(client.position())
    await is_asked.wait()
    await client.stop()
    may_answer.set()
    await reading
    assert client.recent_position(60.0) is None
    await client.position()
    assert client.recent_position(60.0) is not None
