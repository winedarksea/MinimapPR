"""In-memory Reolink HTTP API, with payloads recorded from an RLC-823S1 (fw v3.1.0.4885)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx

FAKE_CAMERA_PASSWORD = "planted&Pass/word+42"
FAKE_FULL_JPEG = b"\xff\xd8\xff\xe0full-size-still"
FAKE_REDUCED_JPEG = b"\xff\xd8\xff\xe0reduced-still"


class FakeReolinkCamera:
    def __init__(self) -> None:
        self.login_count = 0
        self.valid_tokens: set[str] = set()
        self.issued_tokens: list[str] = []
        self.commands: list[tuple[str, dict[str, Any]]] = []
        self.still_count = 0
        self.stops_to_refuse = 0
        self.stills_to_refuse = 0
        self.hang = False
        # Seconds between obeying a command (or a move, by its "op") and answering it.
        self.answer_delays: dict[str, float] = {}
        self.position: dict[str, int] = {"Fpos": 186, "Ppos": 25, "Tpos": 115, "Zpos": 26, "channel": 0}
        self.ai_config: dict[str, Any] = {"aiTrack": 1, "bSmartTrack": 0, "trackType": {"people": 1}}
        self.patrols: list[dict[str, Any]] = [{"id": 0, "enable": 0, "running": 0}]
        self.guard: dict[str, Any] = {"benable": 0, "bexistPos": 0, "timeout": 60}
        # Both on, as on the real camera, which stands on its base.
        self.picture: dict[str, int] = {"rotation": 1, "mirroring": 1}
        self.refused_commands: set[str] = set()

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def expire_logins(self) -> None:
        self.valid_tokens.clear()

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(3600.0 if self.hang else 0)
        query = request.url.params
        command = query["cmd"]
        if command == "Login":
            await asyncio.sleep(self.answer_delays.get("Login", 0.0))
            return self._login(json.loads(request.content)[0]["param"]["User"])
        if query.get("token") not in self.valid_tokens:
            return _error(command, -6, "please login first")
        if command == "Snap":
            self.still_count += 1
            if self.stills_to_refuse > 0:
                self.stills_to_refuse -= 1
                return httpx.Response(404)
            return httpx.Response(200, content=FAKE_REDUCED_JPEG if "width" in query else FAKE_FULL_JPEG)
        parameters = json.loads(request.content)[0]["param"]
        self.commands.append((command, parameters))
        await asyncio.sleep(self.answer_delays.get(parameters.get("op") or command, 0.0))
        if command in self.refused_commands:
            return _error(command, -9, "not support")
        if command == "PtzCtrl" and parameters["op"] == "Stop" and self.stops_to_refuse > 0:
            self.stops_to_refuse -= 1
            return _error(command, -1, "failed")
        if command == "Logout":
            self.valid_tokens.discard(query["token"])
        return _ok(
            command,
            {
                "GetDevInfo": {"DevInfo": {"model": "RLC-823S1"}},
                "GetPtzCurPos": {"PtzCurPos": self.position},
                "GetAiCfg": self.ai_config,
                "GetPtzPatrol": {"PtzPatrol": self.patrols},
                "GetIsp": {"Isp": self.picture},
                "GetPtzGuard": {"PtzGuard": self.guard},
            }.get(command, {"rspCode": 200}),
        )

    def _login(self, user: dict[str, str]) -> httpx.Response:
        self.login_count += 1
        if user["password"] != FAKE_CAMERA_PASSWORD:
            return _error("Login", -7, "login failed")
        token = f"planted-token-{self.login_count}"
        self.valid_tokens.add(token)
        self.issued_tokens.append(token)
        return _ok("Login", {"Token": {"leaseTime": 3600, "name": token}})


def _ok(command: str, value: dict[str, Any]) -> httpx.Response:
    return httpx.Response(200, json=[{"cmd": command, "code": 0, "value": value}])


def _error(command: str, rsp_code: int, detail: str) -> httpx.Response:
    return httpx.Response(200, json=[{"cmd": command, "code": 1, "error": {"rspCode": rsp_code, "detail": detail}}])
