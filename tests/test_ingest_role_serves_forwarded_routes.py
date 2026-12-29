"""In a split deployment the ingest process must accept every path the API process forwards to it."""

from __future__ import annotations

import re
from pathlib import Path

import minimappr
from minimappr.api.hass_routes import HASS_ROUTE_PREFIX
from minimappr.main import _INGEST_PATH_PREFIXES

PACKAGE = Path(minimappr.__file__).parent
FORWARDED_PATH = re.compile(r"""endpoint_path=f?(["'])(?P<path>[^\n]+)\1,\n""")


def _forwarded_paths() -> set[str]:
    sources = [PACKAGE / "main.py", *(PACKAGE / "api").glob("*.py")]
    paths = {match["path"] for source in sources for match in FORWARDED_PATH.finditer(source.read_text(encoding="utf-8"))}
    return {re.sub(r"\{[^}]*\}", "x", path.replace("{HASS_ROUTE_PREFIX}", HASS_ROUTE_PREFIX)) for path in paths}


def test_the_ingest_role_accepts_every_forwarded_path() -> None:
    paths = _forwarded_paths()
    assert "/api/v1/pipeline/nodes/x/audio" in paths and "/api/v1/capture/start" in paths
    refused = {path for path in paths if not path.startswith(_INGEST_PATH_PREFIXES)}
    assert refused == set()


def test_reading_the_node_list_stays_with_the_api_process() -> None:
    assert not "/api/v1/pipeline/nodes".startswith(_INGEST_PATH_PREFIXES)
