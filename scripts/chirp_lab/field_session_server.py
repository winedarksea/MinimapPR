"""The three server calls of a field session (standard library only)."""

from __future__ import annotations

import http.client
import json
import os
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path

REQUEST_TIMEOUT_S = 20.0
BUNDLE_DOWNLOAD_TIMEOUT_S = 300.0
BUNDLE_WAIT_S = 180.0
BUNDLE_POLL_S = 2.0
HTTP_CONFLICT = 409


class ServerError(RuntimeError):
    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class CaptureServer:
    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")

    def _open(self, method: str, path: str, body: dict | None = None, timeout_s: float = REQUEST_TIMEOUT_S):
        request = urllib.request.Request(
            self.base_url + path,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
            method=method,
        )
        try:
            return urllib.request.urlopen(request, timeout=timeout_s)
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")[:500]
            raise ServerError(f"{method} {path}: HTTP {error.code} {detail}", error.code) from error
        except (urllib.error.URLError, OSError, http.client.HTTPException) as error:
            raise ServerError(f"{method} {path}: {error}") from error

    def _json(self, method: str, path: str, body: dict | None = None):
        with self._open(method, path, body) as response:
            try:
                return json.loads(response.read())
            except (ValueError, OSError, http.client.HTTPException) as error:
                raise ServerError(f"{method} {path}: unreadable reply: {error}") from error

    def check_reachable(self) -> None:
        self._json("GET", "/api/v1/capture")

    def start_calibration_capture(self, max_duration_s: float) -> str:
        reply = self._json(
            "POST",
            "/api/v1/capture/start",
            # stream_key is required by the route and unused for calibration, which takes every node.
            {"stream_key": "calibration", "capture_kind": "calibration", "max_duration_s": max_duration_s},
        )
        if reply.get("state") != "recording":
            raise ServerError(f"capture start answered state {reply.get('state')!r}: {reply}")
        granted_s = reply.get("max_duration_s")  # older servers do not say
        if granted_s is not None and granted_s < max_duration_s:
            self.stop_capture(reply["session_id"])
            raise ServerError(
                f"the server records at most {granted_s:.0f} s, not {max_duration_s:.0f} s: raise "
                "MINIMAPPR_CALIBRATION_MAX_DURATION_S and restart it, or shorten the session"
            )
        return reply["session_id"]

    def capture_state(self, session_id: str) -> str:
        return self._json("GET", f"/api/v1/capture/{session_id}/status")["state"]

    def stop_capture(self, session_id: str) -> None:
        self._json("POST", f"/api/v1/capture/{session_id}/stop")

    def download_bundle(self, session_id: str, destination: Path, wait_s: float = BUNDLE_WAIT_S) -> None:
        """The bundle answers 409 until the server has finished processing the capture."""
        deadline = time.monotonic() + wait_s
        partial = destination.with_suffix(".partial")
        while True:
            try:
                with self._open("GET", f"/api/v1/calibration/{session_id}/bundle", timeout_s=BUNDLE_DOWNLOAD_TIMEOUT_S) as response:
                    try:
                        with partial.open("wb") as output:
                            shutil.copyfileobj(response, output)
                    except (OSError, http.client.HTTPException) as error:
                        raise ServerError(f"bundle download broke off: {error}") from error
                    expected = response.headers.get("Content-Length")
                if expected is not None and partial.stat().st_size != int(expected):
                    raise ServerError(f"bundle download is short: {partial.stat().st_size} of {expected} bytes")
                os.replace(partial, destination)
                return
            except ServerError as error:
                if error.status != HTTP_CONFLICT or time.monotonic() >= deadline:
                    raise
            if self.capture_state(session_id) == "failed":
                raise ServerError(f"the server's capture {session_id} failed; it has no bundle")
            time.sleep(BUNDLE_POLL_S)
