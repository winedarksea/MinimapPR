"""JSON proxy from a split ``process_role=api`` process to the Python ingest worker.

Moved out of ``main.py`` unchanged so route modules (``api/recording_routes.py``)
can proxy without importing the app module.
"""

from __future__ import annotations

import asyncio
import http.client
import json
import os
import urllib.error
import urllib.request
from typing import TYPE_CHECKING

from fastapi import HTTPException

if TYPE_CHECKING:
    from minimappr.config import Settings


DEFAULT_PROXY_TIMEOUT_SECONDS = 30.0


def ingest_runtime_base_url(settings: "Settings") -> str:
    return settings.ingest_base_url.rstrip("/")


def should_proxy_ingest_to_python_worker(state) -> bool:
    settings = state.settings
    return (
        getattr(settings, "process_role", "combined") == "api"
        and getattr(settings, "ingest_backend", "python") == "python"
        and settings.ingest_port != settings.port
        and os.getenv("MINIMAPPR_INGEST_PORT") is not None
    )


async def proxy_json_to_python_worker(
    state,
    *,
    method: str,
    endpoint_path: str,
    json_body: object | None = None,
    timeout_seconds: float = DEFAULT_PROXY_TIMEOUT_SECONDS,
) -> dict | list:
    settings = state.settings
    if settings.ingest_port == settings.port:
        raise HTTPException(
            status_code=503,
            detail="Ingest proxy is misconfigured: ingest_port matches API port",
        )
    target_url = f"{ingest_runtime_base_url(settings)}{endpoint_path}"
    payload = None if json_body is None else json.dumps(json_body).encode("utf-8")
    headers = {"Content-Type": "application/json"} if payload is not None else {}

    def _request() -> tuple[int, bytes]:
        request = urllib.request.Request(
            target_url,
            data=payload,
            method=method,
            headers=headers,
        )
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            status = int(getattr(response, "status", 200))
            return status, response.read()

    try:
        status, response_payload = await asyncio.to_thread(_request)
    except urllib.error.HTTPError as exc:
        detail = exc.reason or "Ingest worker error"
        error_payload = exc.read()
        try:
            parsed = json.loads(error_payload)
            if isinstance(parsed, dict) and parsed.get("detail"):
                detail = str(parsed["detail"])
        except Exception:
            pass
        raise HTTPException(status_code=exc.code, detail=detail) from exc
    except urllib.error.URLError as exc:
        raise HTTPException(status_code=503, detail=f"Ingest worker unreachable: {exc}") from exc
    except TimeoutError as exc:
        # urllib wraps only connect failures in URLError; a worker that accepts
        # the connection and then stays silent raises this instead.
        raise HTTPException(
            status_code=504, detail=f"Ingest worker did not answer within {timeout_seconds:g} s"
        ) from exc
    except (OSError, http.client.HTTPException) as exc:
        # The worker died or was stopped in the middle of an answer.
        raise HTTPException(
            status_code=503, detail=f"Ingest worker closed the connection: {type(exc).__name__}"
        ) from exc

    if not response_payload:
        return {}
    try:
        decoded = json.loads(response_payload.decode("utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Invalid JSON response from ingest worker") from exc
    if not isinstance(decoded, (dict, list)):
        raise HTTPException(status_code=502, detail="Unexpected response shape from ingest worker")
    if status >= 400:
        detail = decoded.get("detail") if isinstance(decoded, dict) else "Ingest worker error"
        raise HTTPException(status_code=status, detail=str(detail or "Ingest worker error"))
    return decoded
