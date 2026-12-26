"""Which addresses are pages of the browser app, and which are files it asked for."""

from __future__ import annotations

from pathlib import PurePosixPath

# Known file types rather than "has a dot": labels and node names may contain one
# ("St. Vincent Amazon"). ``minimappr-frontend/tests/ux/support/static-server.js`` has the same list.
ASSET_FILE_EXTENSIONS = frozenset(
    {
        ".html", ".js", ".mjs", ".css", ".map", ".wasm", ".json", ".webmanifest",
        ".svg", ".png", ".jpg", ".jpeg", ".gif", ".ico", ".webp", ".avif",
        ".woff", ".woff2", ".ttf", ".otf", ".pbf",
        ".wav", ".mp3", ".ogg", ".flac", ".mp4", ".webm",
        ".txt", ".md", ".xml", ".pdf", ".zip", ".gz", ".br",
    }
)


def is_page_address(decoded_path: str) -> bool:
    """False for a missing file: answering one with the page would hide a wrong address."""
    if decoded_path.startswith(("/api/", "/ws/")):
        return False
    return PurePosixPath(decoded_path).suffix.lower() not in ASSET_FILE_EXTENSIONS
