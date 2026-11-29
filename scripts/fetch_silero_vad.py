#!/usr/bin/env python3
"""Download the official Silero VAD ONNX model (pinned release + SHA-256).

Source: github.com/snakers4/silero-vad, tag ``v6.2.3`` (2026-09-23), file
``src/silero_vad/data/silero_vad.onnx`` (MIT licence). Silero publishes no
quantized ONNX build; the full-precision model is ~2.3 MB and ~0.1 ms per
32 ms window on one core, so quantizing it buys nothing measurable.

The download streams to ``<name>.part`` and is renamed only after the size and
SHA-256 match the pin, so a truncated or substituted file never reaches the VAD.
The model is treated as data: nothing in it is executed beyond ONNX inference.

Destination (first that applies): ``--output-directory``, else
``~/.cache/minimappr/models`` (the last tier of the runtime lookup in
``minimappr/classifiers/silero_vad.py``). Use ``--output-directory data/models``
for a repo-local copy matching the ``speech_vad_model_path`` default.

Usage::

    python scripts/fetch_silero_vad.py
    python scripts/fetch_silero_vad.py --output-directory data/models
    python scripts/fetch_silero_vad.py --verify-only
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger("fetch_silero_vad")

SILERO_VAD_RELEASE_TAG = "v6.2.3"
SILERO_VAD_RAW_URL_TEMPLATE = "https://raw.githubusercontent.com/snakers4/silero-vad/{tag}/src/silero_vad/data/{name}"
DEFAULT_OUTPUT_DIRECTORY = Path.home() / ".cache" / "minimappr" / "models"
GENERIC_USER_AGENT = "model-fetch-client/1.0"
DOWNLOAD_CHUNK_BYTES = 1 << 20
DOWNLOAD_TIMEOUT_SECONDS = 120


@dataclass(frozen=True)
class PinnedModelFile:
    source_name: str
    local_name: str
    sha256_hex: str
    size_bytes: int


# Pinned 2026-11-29 from the v6.2.3 tag.
PINNED_SILERO_VAD_MODEL = PinnedModelFile(
    source_name="silero_vad.onnx",
    local_name="silero_vad.onnx",
    sha256_hex="1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3",
    size_bytes=2_327_524,
)


def compute_file_sha256_hex(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(DOWNLOAD_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_matches_pin(path: Path, pinned: PinnedModelFile) -> bool:
    if not (path.is_file() and path.stat().st_size == pinned.size_bytes):
        return False
    return compute_file_sha256_hex(path) == pinned.sha256_hex


def download_pinned_model(pinned: PinnedModelFile, output_directory: Path) -> Path:
    output_directory.mkdir(parents=True, exist_ok=True)
    destination = output_directory / pinned.local_name
    if file_matches_pin(destination, pinned):
        logger.info("%s already present and verified", destination)
        return destination
    url = SILERO_VAD_RAW_URL_TEMPLATE.format(tag=SILERO_VAD_RELEASE_TAG, name=pinned.source_name)
    partial_path = destination.with_name(destination.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": GENERIC_USER_AGENT})
    logger.info("downloading %s", url)
    with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response, partial_path.open("wb") as out:
        for chunk in iter(lambda: response.read(DOWNLOAD_CHUNK_BYTES), b""):
            out.write(chunk)
    if not file_matches_pin(partial_path, pinned):
        actual_size = partial_path.stat().st_size
        partial_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"{pinned.source_name}: download does not match the pin "
            f"(size {actual_size} vs {pinned.size_bytes}, or SHA-256 mismatch); refusing to install it"
        )
    partial_path.replace(destination)
    logger.info("installed %s", destination)
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-directory", type=Path, default=DEFAULT_OUTPUT_DIRECTORY)
    parser.add_argument("--verify-only", action="store_true", help="check an existing file; download nothing")
    arguments = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    destination = arguments.output_directory / PINNED_SILERO_VAD_MODEL.local_name
    if arguments.verify_only:
        if file_matches_pin(destination, PINNED_SILERO_VAD_MODEL):
            logger.info("%s verified", destination)
            return 0
        logger.error("%s missing or does not match the pin", destination)
        return 1
    try:
        download_pinned_model(PINNED_SILERO_VAD_MODEL, arguments.output_directory)
    except Exception as error:  # noqa: BLE001 - CLI edge: report and exit non-zero
        logger.error("fetch failed: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
