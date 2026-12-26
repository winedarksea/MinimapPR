"""Reloading a page works for names with a dot, and a missing asset is still an error."""

from __future__ import annotations

import re
from pathlib import Path

import httpx
import pytest

from minimappr import main
from minimappr.api.frontend_navigation import ASSET_FILE_EXTENSIONS

REPOSITORY = Path(__file__).resolve().parents[1]
HARNESS_SERVER = REPOSITORY / "minimappr-frontend" / "tests" / "ux" / "support" / "static-server.js"


async def _get(address: str, method: str = "GET") -> httpx.Response:
    transport = httpx.ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.request(method, address)


@pytest.mark.parametrize(
    "address",
    [
        "/analysis/labels/St.%20Vincent%20Amazon",
        "/analysis/labels/Mt.%20X",
        "/analysis/labels/St.Vincent",
        "/analysis/labels/sp.",
        "/analysis/labels/American%20Robin?window=7d",
        "/settings/nodes/creek.local",
        "/audio/d/call-0",
    ],
)
async def test_a_page_address_reloads(address: str) -> None:
    answer = await _get(address)
    assert answer.status_code == 200
    assert answer.headers["content-type"].startswith("text/html")


@pytest.mark.parametrize(
    "address",
    [
        "/audio/d/audio-interop.js",
        "/missing.js",
        "/missing%2Ejs",
        "/MISSING.JS",
        "/maplibre/none.css",
        "/fonts/none.woff2",
        "/minimappr-0123_bg.wasm",
        "/analysis/labels/favicon.svg",
        "/api/v1/nope.x",
        "/api/v1/St.%20Vincent",
        "/ws/nope",
    ],
)
async def test_a_missing_asset_or_api_address_is_a_json_404(address: str) -> None:
    answer = await _get(address)
    assert answer.status_code == 404
    assert answer.headers["content-type"] == "application/json"


async def test_only_get_falls_back_to_the_page() -> None:
    assert (await _get("/analysis/labels/Mt.%20X", method="POST")).status_code in (404, 405)


def test_every_file_type_in_the_shipped_bundle_counts_as_an_asset() -> None:
    shipped = {path.suffix.lower() for path in main.frontend_dir.rglob("*") if path.is_file() and path.suffix}
    assert shipped - {".html", ".md"} <= ASSET_FILE_EXTENSIONS


def test_the_browser_harness_server_uses_the_same_list() -> None:
    listed = re.search(r"ASSET_FILE_EXTENSIONS = new Set\(\[(.*?)\]\)", HARNESS_SERVER.read_text("utf-8"), re.DOTALL)
    assert listed is not None
    assert set(re.findall(r'"(\.\w+)"', listed.group(1))) == ASSET_FILE_EXTENSIONS
