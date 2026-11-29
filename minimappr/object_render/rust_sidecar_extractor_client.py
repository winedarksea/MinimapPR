"""``object_render_backend = rust_sidecar``: the LCMV extractor run by the Rust sidecar.

Implements ``types.MultiSourceExtractor`` by POSTing file paths (raw
little-endian arrays in a temporary directory) to the sidecar's
``/api/v1/capture/render/object-extraction``; the Rust port lives in
``minimappr-core/src/object_render`` and matches the Python reference to
float rounding (``tests/test_object_render_rust_parity.py``).

No silent fallback: when ``rust_sidecar`` is selected and the sidecar is
not configured, unreachable or fails, ``extract`` raises
(``RustSidecarUnavailableError`` / ``RustSidecarExtractionError``); the
Python extractor is never substituted behind the operator's back.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
from numpy.typing import NDArray

from minimappr.core.object_recording_config import (
    OBJECT_RENDER_BACKEND_PYTHON,
    OBJECT_RENDER_BACKEND_RUST_SIDECAR,
    OBJECT_RENDER_BACKENDS,
    ObjectExtractionConfig,
)
from minimappr.object_render.extractor_tuning import LcmvExtractorTuning
from minimappr.object_render.multi_source_extractor import LcmvMultiSourceExtractor
from minimappr.object_render.rust_sidecar_extractor_wire import (
    extraction_report_from_wire,
    object_extraction_parameters,
    source_positions_per_frame,
    source_sample_spans,
)
from minimappr.object_render.steering_vectors import centroid_relative_microphone_positions
from minimappr.object_render.stft_block_processing import StftFrameGrid
from minimappr.object_render.types import (
    ExtractedStem,
    ExtractionResult,
    MultiSourceExtractor,
    SourceTrajectory,
)

OBJECT_EXTRACTION_SIDECAR_ENDPOINT = "/api/v1/capture/render/object-extraction"
_LITTLE_ENDIAN_FLOAT32 = np.dtype("<f4")
_LITTLE_ENDIAN_FLOAT64 = np.dtype("<f8")


class RustSidecarUnavailableError(RuntimeError):
    """``rust_sidecar`` selected but the sidecar is not configured or not reachable."""


class RustSidecarExtractionError(RuntimeError):
    """The sidecar answered but the extraction failed (error status or malformed output)."""


@dataclass(frozen=True, slots=True)
class RustSidecarExtractorClientSettings:
    # Base URL of the ingest sidecar (``http://host:port``); None = not configured.
    sidecar_url: str | None
    # A 30-minute 4-channel capture takes minutes offline; the render runs in an executor.
    request_timeout_seconds: float = 1800.0
    # Short so an absent sidecar is reported promptly instead of after the request timeout.
    connect_timeout_seconds: float = 5.0
    # Parent of the per-request temporary exchange directory (None = system temp).
    exchange_root_dir: Path | None = None


class RustSidecarMultiSourceExtractor:
    """``MultiSourceExtractor`` backed by the Rust sidecar (same inputs/outputs as R4's)."""

    render_backend = OBJECT_RENDER_BACKEND_RUST_SIDECAR

    def __init__(
        self,
        config: ObjectExtractionConfig,
        client_settings: RustSidecarExtractorClientSettings,
        tuning: LcmvExtractorTuning | None = None,
        http_client_factory: Callable[[httpx.Timeout], httpx.Client] | None = None,
    ) -> None:
        self._config = config
        self._client_settings = client_settings
        self._tuning = tuning or LcmvExtractorTuning()
        self._http_client_factory = http_client_factory or (lambda timeout: httpx.Client(timeout=timeout))

    def extract(
        self,
        *,
        node_id: str,
        microphone_signals: NDArray[np.float32],
        sample_rate_hz: int,
        start_time_ns: int,
        microphone_positions_node_local_m: NDArray[np.float64],
        trajectories: tuple[SourceTrajectory, ...],
    ) -> ExtractionResult:
        sidecar_url = self._client_settings.sidecar_url
        if not sidecar_url:
            raise RustSidecarUnavailableError(
                "object_render_backend=rust_sidecar but no sidecar URL is configured; "
                "start the ingest sidecar or set object_render_backend=python"
            )
        signals = np.asarray(microphone_signals, dtype=np.float32)
        positions = np.asarray(microphone_positions_node_local_m, dtype=np.float64)
        _validate_inputs(node_id, signals, positions, trajectories)
        grid = StftFrameGrid(self._config.stft_size, self._config.stft_hop, int(signals.shape[1]))
        source_ids = tuple(trajectory.source_id for trajectory in trajectories)
        positions_per_frame = source_positions_per_frame(trajectories, grid, start_time_ns, sample_rate_hz)
        with tempfile.TemporaryDirectory(prefix="object_extraction_", dir=self._client_settings.exchange_root_dir) as exchange:
            exchange_dir = Path(exchange)
            payload = {
                "input_signals_path": str(exchange_dir / "input_signals.f32le"),
                "source_positions_path": str(exchange_dir / "source_positions.f64le"),
                "output_stems_path": str(exchange_dir / "stems.f32le"),
                "output_residual_path": str(exchange_dir / "residual.f32le"),
                "channel_count": int(signals.shape[0]),
                "sample_count": int(signals.shape[1]),
                "sample_rate_hz": int(sample_rate_hz),
                "microphone_positions_m": positions.tolist(),
                "sources": [
                    {"source_id": trajectory.source_id, "sample_spans": source_sample_spans(trajectory, start_time_ns, sample_rate_hz)}
                    for trajectory in trajectories
                ],
                "parameters": object_extraction_parameters(self._config, self._tuning),
            }
            signals.astype(_LITTLE_ENDIAN_FLOAT32).tofile(payload["input_signals_path"])
            positions_per_frame.astype(_LITTLE_ENDIAN_FLOAT64).tofile(payload["source_positions_path"])
            report = self._post(sidecar_url, payload)
            stems = _read_float32_matrix(Path(payload["output_stems_path"]), len(trajectories), signals.shape[1])
            residual = _read_float32_matrix(Path(payload["output_residual_path"]), signals.shape[0], signals.shape[1])
        extraction_report = extraction_report_from_wire(report, node_id, source_ids, self._tuning)
        stem_objects = tuple(
            ExtractedStem(
                source_id=trajectory.source_id,
                track_id=trajectory.track_id,
                node_id=node_id,
                samples=stems[slot],
                sample_rate_hz=int(sample_rate_hz),
                start_time_ns=int(start_time_ns),
                covariance_tier=summary.covariance_tier,
                nulled_source_ids=summary.nulled_source_ids,
                dropped_nulls=summary.dropped_nulls,
                gain_notes=summary.gain_notes,
            )
            for slot, (trajectory, summary) in enumerate(zip(trajectories, extraction_report.stems))
        )
        return ExtractionResult(stem_objects, residual, extraction_report)

    def _post(self, sidecar_url: str, payload: dict) -> dict:
        timeout = httpx.Timeout(
            self._client_settings.request_timeout_seconds, connect=self._client_settings.connect_timeout_seconds
        )
        url = f"{sidecar_url.rstrip('/')}{OBJECT_EXTRACTION_SIDECAR_ENDPOINT}"
        try:
            with self._http_client_factory(timeout) as client:
                response = client.post(url, json=payload)
        except (httpx.ConnectError, httpx.ConnectTimeout) as error:
            raise RustSidecarUnavailableError(
                f"object_render_backend=rust_sidecar but the sidecar at {sidecar_url} is unreachable: {error}"
            ) from error
        except httpx.HTTPError as error:
            raise RustSidecarExtractionError(f"sidecar object extraction request failed: {error}") from error
        if response.status_code == 404:
            raise RustSidecarUnavailableError(
                f"sidecar at {sidecar_url} has no {OBJECT_EXTRACTION_SIDECAR_ENDPOINT} (older build?)"
            )
        if response.status_code != 200:
            raise RustSidecarExtractionError(
                f"sidecar object extraction failed with HTTP {response.status_code}: {response.text[:500]}"
            )
        body = response.json()
        report = body.get("report") if isinstance(body, dict) else None
        if not isinstance(report, dict) or len(report.get("stems", ())) != len(payload["sources"]):
            raise RustSidecarExtractionError(f"sidecar returned a malformed extraction report: {str(body)[:500]}")
        return report


def _read_float32_matrix(path: Path, rows: int, columns: int) -> NDArray[np.float32]:
    expected = rows * columns
    if not path.exists():
        raise RustSidecarExtractionError(f"sidecar did not write {path.name}")
    values = np.fromfile(path, dtype=_LITTLE_ENDIAN_FLOAT32)
    if values.size != expected:
        raise RustSidecarExtractionError(f"{path.name} holds {values.size} samples, expected {rows}x{columns}")
    return values.astype(np.float32).reshape(rows, columns)


def _validate_inputs(node_id: str, signals: np.ndarray, positions: np.ndarray, trajectories: tuple[SourceTrajectory, ...]) -> None:
    centred = centroid_relative_microphone_positions(positions)
    if signals.ndim != 2 or signals.shape[0] != centred.shape[0]:
        raise ValueError(f"microphone_signals must be ({centred.shape[0]}, samples), got {signals.shape}")
    source_ids = [trajectory.source_id for trajectory in trajectories]
    if len(set(source_ids)) != len(source_ids):
        raise ValueError(f"duplicate source ids in trajectories: {source_ids}")
    foreign = [trajectory.source_id for trajectory in trajectories if trajectory.node_id != node_id]
    if foreign:
        raise ValueError(f"trajectories {foreign} are not in node {node_id!r}'s local frame")


def multi_source_extractor_for_backend(
    render_backend: str,
    config: ObjectExtractionConfig,
    *,
    sidecar_url: str | None,
    tuning: LcmvExtractorTuning | None = None,
) -> MultiSourceExtractor:
    """The extractor ``object_render_backend`` names; unknown names raise."""
    if render_backend == OBJECT_RENDER_BACKEND_PYTHON:
        return LcmvMultiSourceExtractor(config, tuning)
    if render_backend == OBJECT_RENDER_BACKEND_RUST_SIDECAR:
        return RustSidecarMultiSourceExtractor(config, RustSidecarExtractorClientSettings(sidecar_url=sidecar_url), tuning)
    raise ValueError(f"object_render_backend {render_backend!r} is not one of {sorted(OBJECT_RENDER_BACKENDS)}")
