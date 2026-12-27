"""Client for the Reolink camera HTTP API (``/cgi-bin/api.cgi``).

Checked against an RLC-823S1 on firmware v3.1.0.4885. Every failure is a
``ReolinkCameraError`` carrying a short ``reason``; request URLs, tokens and the
password never reach the exception, because the token is a query parameter.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any

import httpx

from minimappr.core.effectors.base import EffectorDriverError
from minimappr.core.effectors.error_redaction import strip_url_queries_from_httpx_logs
from minimappr.core.effectors.repeated_order import send_until_accepted

logger = logging.getLogger(__name__)

# The API's "please login first": the token expired or the camera rebooted.
_RSP_CODE_LOGIN_REQUIRED = -6
_JPEG_START_OF_IMAGE = b"\xff\xd8"


class ReolinkCameraError(EffectorDriverError):
    """``may_be_obeyed_later``: the request may have been sent, and no answer to it came."""

    def __init__(self, reason: str, *, rsp_code: int | None = None, may_be_obeyed_later: bool = False) -> None:
        super().__init__(reason if rsp_code is None else f"{reason} (rspCode {rsp_code})", reason=reason)
        self.rsp_code = rsp_code
        self.may_be_obeyed_later = may_be_obeyed_later


class PtzDirection(str, Enum):
    LEFT = "Left"
    RIGHT = "Right"
    UP = "Up"
    DOWN = "Down"
    LEFT_UP = "LeftUp"
    LEFT_DOWN = "LeftDown"
    RIGHT_UP = "RightUp"
    RIGHT_DOWN = "RightDown"
    ZOOM_IN = "ZoomInc"
    ZOOM_OUT = "ZoomDec"


# Runs the request it is given, once, and returns its result.
SendRequest = Callable[[Callable[[], Awaitable[dict[str, Any]]]], Awaitable[dict[str, Any]]]


@dataclass(frozen=True, slots=True)
class ReolinkHttpConfig:
    request_timeout_seconds: float = 6.0
    # Short, because Stop is what limits how far a runaway move gets. The earlier ones are
    # still listened to: a camera that needs 5 s to answer has stopped all the same.
    stop_repeat_after_seconds: float = 1.5
    stop_attempts: int = 3
    # For all of them together; below the limit of a status read, which repeats a failed Stop.
    stop_answer_limit_seconds: float = 7.5
    # Renew before the lease ends, so a move never starts on a dying token.
    login_renewal_margin_seconds: float = 120.0
    # The camera locks the account after a few wrong passwords, and status polls and live
    # frames all want a login. A new connection makes a new client, which tries at once.
    login_pause_after_rejection_seconds: float = 300.0
    # The camera answers about one still request in twenty with an empty 404;
    # asking again shortly after works.
    still_attempts: int = 3
    still_retry_delay_seconds: float = 0.15
    min_speed: int = 1
    max_speed: int = 64


@dataclass(frozen=True, slots=True)
class ReolinkPosition:
    """Raw motor positions; the counts have no documented unit."""

    pan_counts: int
    tilt_counts: int
    zoom_counts: int


class ReolinkHttpClient:
    def __init__(
        self,
        *,
        host: str,
        port: int,
        username: str,
        password: str,
        channel: int = 0,
        config: ReolinkHttpConfig | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        strip_url_queries_from_httpx_logs()
        self._url = f"http://{host}:{port}/cgi-bin/api.cgi"
        self._username = username
        self._password = password
        self._channel = channel
        self._config = config or ReolinkHttpConfig()
        # trust_env=False: a proxy setting must not route the login off the LAN.
        self._http = httpx.AsyncClient(
            timeout=self._config.request_timeout_seconds, transport=transport, trust_env=False
        )
        self._token: str | None = None
        self._token_renew_at_monotonic = 0.0
        self._token_expires_at_monotonic = 0.0
        self._login_paused_until_monotonic = float("-inf")
        self._login_lock = asyncio.Lock()
        self._is_closing = False
        self._last_position: ReolinkPosition | None = None
        self._last_position_monotonic = 0.0
        # Counts starts and confirmed Stops: a position asked for before one may be from before it.
        self._motor_order_count = 0

    # -- session ---------------------------------------------------------

    async def login(self) -> None:
        await self._current_token(rejected_token=None)

    async def close(self) -> None:
        """Log out (the camera allows few sessions) and drop the connection."""
        # Or a late read would open a session that nobody closes.
        self._is_closing = True
        try:
            async with self._login_lock:
                token, self._token = self._token, None
            if token is not None:
                with contextlib.suppress(ReolinkCameraError):
                    await self._post("Logout", {}, action=0, token=token)
        finally:
            await self._http.aclose()

    def _unexpired_token(self) -> str | None:
        return self._token if time.monotonic() < self._token_expires_at_monotonic else None

    async def _current_token(self, *, rejected_token: str | None) -> str:
        """Return a usable token, logging in if there is none, it is near expiry,
        or it is the one the camera just rejected. Concurrent callers share one login."""
        async with self._login_lock:
            if (
                self._token is not None
                and self._token != rejected_token
                and time.monotonic() < self._token_renew_at_monotonic
            ):
                return self._token
            if self._token == rejected_token:
                self._token = None
            try:
                return await self._log_in()
            except ReolinkCameraError:
                # Renewal starts early, so the old token usually still works.
                still_valid = self._unexpired_token()
                if still_valid is None:
                    raise
                return still_valid

    async def _log_in(self) -> str:
        if self._is_closing:
            raise ReolinkCameraError("unreachable")
        if time.monotonic() < self._login_paused_until_monotonic:
            raise ReolinkCameraError("login_rejected")
        try:
            value = await self._post(
                "Login",
                {"User": {"userName": self._username, "password": self._password}},
                action=0,
                token=None,
            )
        except ReolinkCameraError as exc:
            if exc.reason == "command_refused":
                self._login_paused_until_monotonic = (
                    time.monotonic() + self._config.login_pause_after_rejection_seconds
                )
                raise ReolinkCameraError("login_rejected", rsp_code=exc.rsp_code) from None
            raise
        try:
            token = str(value["Token"]["name"])
            lease_seconds = float(value["Token"]["leaseTime"])
        except (KeyError, TypeError, ValueError):
            raise ReolinkCameraError("bad_response") from None
        self._token = token
        self._token_expires_at_monotonic = time.monotonic() + lease_seconds
        self._token_renew_at_monotonic = time.monotonic() + max(
            0.0, lease_seconds - self._config.login_renewal_margin_seconds
        )
        return token

    # -- requests --------------------------------------------------------

    async def _request(self, method: str, *, timeout_seconds: float | None = None, **kwargs: Any) -> httpx.Response:
        if timeout_seconds is not None:
            kwargs["timeout"] = timeout_seconds
        try:
            response = await self._http.request(method, self._url, **kwargs)
        except httpx.TimeoutException as exc:
            was_sent = not isinstance(exc, (httpx.ConnectTimeout, httpx.PoolTimeout))
            raise ReolinkCameraError("timeout", may_be_obeyed_later=was_sent) from None
        except (httpx.NetworkError, httpx.RemoteProtocolError) as exc:
            was_sent = not isinstance(exc, httpx.ConnectError)
            raise ReolinkCameraError("unreachable", may_be_obeyed_later=was_sent) from None
        except (httpx.HTTPError, httpx.InvalidURL, RuntimeError):
            # RuntimeError: the client was closed by a concurrent detach.
            raise ReolinkCameraError("unreachable") from None
        if response.status_code == 404:
            raise ReolinkCameraError("camera_busy")
        if response.status_code != 200:
            raise ReolinkCameraError("bad_response")
        return response

    async def _post(
        self,
        command: str,
        parameters: dict[str, Any],
        *,
        action: int,
        token: str | None,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        query = {"cmd": command}
        if token is not None:
            query["token"] = token
        response = await self._request(
            "POST",
            params=query,
            json=[{"cmd": command, "action": action, "param": parameters}],
            timeout_seconds=timeout_seconds,
        )
        return _command_value(response)

    async def command(
        self,
        command: str,
        parameters: dict[str, Any],
        *,
        action: int = 0,
        timeout_seconds: float | None = None,
        waits_for_login_renewal: bool = True,
        send: SendRequest | None = None,
    ) -> dict[str, Any]:
        """Run one command, logging in again once if the token was rejected.

        ``send`` sends the request itself, without the login before it.
        """

        async def _post(token: str) -> dict[str, Any]:
            return await self._post(command, parameters, action=action, token=token, timeout_seconds=timeout_seconds)

        send = send or _send_plainly
        token = None if waits_for_login_renewal else self._unexpired_token()
        if token is None:
            token = await self._current_token(rejected_token=None)
        try:
            return await send(lambda: _post(token))
        except ReolinkCameraError as exc:
            if exc.rsp_code != _RSP_CODE_LOGIN_REQUIRED:
                raise
        token = await self._current_token(rejected_token=token)
        return await send(lambda: _post(token))

    # -- reads -----------------------------------------------------------

    async def device_info(self) -> dict[str, Any]:
        return dict((await self.command("GetDevInfo", {})).get("DevInfo") or {})

    async def position(self) -> ReolinkPosition:
        motor_order_count = self._motor_order_count
        value = await self.command("GetPtzCurPos", {"PtzCurPos": {"channel": self._channel}})
        try:
            counts = value["PtzCurPos"]
            position = ReolinkPosition(
                pan_counts=int(counts["Ppos"]),
                tilt_counts=int(counts["Tpos"]),
                zoom_counts=int(counts["Zpos"]),
            )
        except (KeyError, TypeError, ValueError):
            raise ReolinkCameraError("bad_response") from None
        if motor_order_count == self._motor_order_count:
            self._last_position, self._last_position_monotonic = position, time.monotonic()
        return position

    def recent_position(self, max_age_seconds: float) -> ReolinkPosition | None:
        """The last position read, if it is fresh enough; never asks the camera."""
        if time.monotonic() - self._last_position_monotonic > max_age_seconds:
            return None
        return self._last_position

    async def picture_flip_and_mirror(self) -> tuple[bool, bool]:
        picture = (await self.command("GetIsp", {"channel": self._channel})).get("Isp") or {}
        try:
            return bool(int(picture["rotation"])), bool(int(picture["mirroring"]))
        except (KeyError, TypeError, ValueError):
            raise ReolinkCameraError("bad_response") from None

    async def self_movement_sources(self) -> list[str]:
        """Camera features that would move it on their own and fight our aiming.

        A feature whose state cannot be read is reported as ``<name>_unknown``,
        so an unreadable setting blocks movement instead of permitting it.
        """
        checks = (
            ("person_tracking", "GetAiCfg", "", _person_tracking_is_on),
            ("patrol", "GetPtzPatrol", "PtzPatrol", _patrol_is_on),
            ("return_to_guard", "GetPtzGuard", "PtzGuard", _return_to_guard_is_on),
        )
        sources: list[str] = []
        for name, command, value_key, is_on in checks:
            try:
                value = await self.command(command, {"channel": self._channel})
                if is_on(value[value_key] if value_key else value):
                    sources.append(name)
            except (KeyError, TypeError, AttributeError):
                sources.append(f"{name}_unknown")
            except ReolinkCameraError as exc:
                if exc.reason != "command_refused":
                    raise
                sources.append(f"{name}_unknown")
        return sources

    async def still_jpeg(self, *, width: int | None = None, height: int | None = None) -> bytes:
        """One JPEG frame, full resolution unless a size is given."""
        for attempt in range(1, self._config.still_attempts + 1):
            try:
                return await self._still_with_login_renewal(width, height)
            except ReolinkCameraError as exc:
                if exc.reason != "camera_busy" or attempt == self._config.still_attempts:
                    raise
            await asyncio.sleep(self._config.still_retry_delay_seconds)
        raise ReolinkCameraError("camera_busy")

    async def _still_with_login_renewal(self, width: int | None, height: int | None) -> bytes:
        token = await self._current_token(rejected_token=None)
        try:
            return await self._fetch_still(token, width, height)
        except ReolinkCameraError as exc:
            if exc.rsp_code != _RSP_CODE_LOGIN_REQUIRED:
                raise
        return await self._fetch_still(await self._current_token(rejected_token=token), width, height)

    async def _fetch_still(self, token: str, width: int | None, height: int | None) -> bytes:
        query: dict[str, Any] = {
            "cmd": "Snap",
            "channel": self._channel,
            "rs": uuid.uuid4().hex,  # The camera's own cache-buster.
            "token": token,
        }
        if width is not None and height is not None:
            query.update(width=width, height=height)
        response = await self._request("GET", params=query)
        if response.content.startswith(_JPEG_START_OF_IMAGE):
            return response.content
        _command_value(response)  # Raises the camera's own error when there is one.
        raise ReolinkCameraError("bad_response")

    # -- movement --------------------------------------------------------

    async def start_moving(self, direction: PtzDirection, *, speed: int, send: SendRequest | None = None) -> None:
        """Start a move that runs until ``stop()``; the caller owns that Stop."""
        self._forget_position()
        bounded_speed = max(self._config.min_speed, min(self._config.max_speed, int(speed)))
        await self.command(
            "PtzCtrl", {"channel": self._channel, "op": direction.value, "speed": bounded_speed}, send=send
        )

    async def stop(self, *, before_repeat: Callable[[], Awaitable[None]] | None = None) -> None:
        """Until the camera accepts one of the attempts. ``before_repeat`` may raise to end them."""
        try:
            await send_until_accepted(
                self._send_stop,
                attempts=self._config.stop_attempts,
                repeat_after_seconds=self._config.stop_repeat_after_seconds,
                limit_seconds=self._config.stop_answer_limit_seconds,
                before_repeat=before_repeat,
            )
        except TimeoutError:
            logger.error("camera did not answer Stop within %.1f s", self._config.stop_answer_limit_seconds)
            raise ReolinkCameraError("timeout") from None
        # Read before the camera came to rest, so status must ask again.
        self._forget_position()

    def _forget_position(self) -> None:
        self._last_position = None
        self._motor_order_count += 1

    async def _send_stop(self) -> None:
        await self.command(
            "PtzCtrl",
            {"channel": self._channel, "op": "Stop"},
            timeout_seconds=self._config.stop_answer_limit_seconds,
            waits_for_login_renewal=False,
        )

    async def center_on_picture_region(
        self, *, x: int, y: int, width: int, height: int, picture_width: int, picture_height: int, speed: int
    ) -> None:
        """The web UI's "3D positioning": center (and zoom to) a picture rectangle."""
        await self.command(
            "Set3DPos",
            {
                "3DPos": {
                    "channel": self._channel,
                    "posX": x,
                    "posY": y,
                    "posWidth": width,
                    "posHeight": height,
                    "speed": speed,
                    "width": picture_width,
                    "height": picture_height,
                }
            },
        )


async def _send_plainly(send_request: Callable[[], Awaitable[dict[str, Any]]]) -> dict[str, Any]:
    return await send_request()


def _command_value(response: httpx.Response) -> dict[str, Any]:
    try:
        entry = response.json()[0]
        code = int(entry["code"])
        if code == 0:
            return dict(entry.get("value") or {})
        rsp_code = int(entry["error"]["rspCode"])
    except (ValueError, KeyError, IndexError, TypeError):
        raise ReolinkCameraError("bad_response") from None
    raise ReolinkCameraError("command_refused", rsp_code=rsp_code)


def _person_tracking_is_on(ai_config: dict[str, Any]) -> bool:
    # Where ``bSmartTrack`` exists it is the switch, and ``aiTrack`` only names the
    # tracking method (the RLC-823S1 always reports 1). Older firmware has only ``aiTrack``.
    switch = ai_config["bSmartTrack"] if "bSmartTrack" in ai_config else ai_config["aiTrack"]
    return int(switch) != 0


def _patrol_is_on(patrols: list[dict[str, Any]] | dict[str, Any]) -> bool:
    entries = patrols if isinstance(patrols, list) else [patrols]
    return any(int(entry.get("enable") or 0) or int(entry.get("running") or 0) for entry in entries)


def _return_to_guard_is_on(guard: dict[str, Any]) -> bool:
    return int(guard["benable"]) != 0
