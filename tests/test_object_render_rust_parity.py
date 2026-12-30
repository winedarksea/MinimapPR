"""R16: Rust object extractor parity goldens + the ``rust_sidecar`` backend seam.

* The checked-in goldens (``tests/fixtures/object_render_parity``) must still be
  what the Python reference produces; the Rust side asserts parity against
  them in ``cargo test -p minimappr-core object_render``.
* The client turns a sidecar report back into the exact Python ``ExtractionReport``.
* ``rust_sidecar`` never falls back to Python: missing / unreachable / failing
  sidecar raises.
* End to end against the real sidecar binary (skipped without cargo).
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import httpx
import numpy as np
import pytest

from minimappr.core.object_recording_config import (
    OBJECT_RENDER_BACKEND_PYTHON,
    OBJECT_RENDER_BACKEND_RUST_SIDECAR,
    OBJECT_RENDER_BACKENDS,
    object_recording_setting_errors,
)
from minimappr.object_render.multi_source_extractor import LcmvMultiSourceExtractor
from minimappr.object_render.rust_sidecar_extractor_client import (
    OBJECT_EXTRACTION_SIDECAR_ENDPOINT,
    RustSidecarExtractionError,
    RustSidecarExtractorClientSettings,
    RustSidecarMultiSourceExtractor,
    RustSidecarUnavailableError,
    multi_source_extractor_for_backend,
)
from minimappr.object_render.types import ExtractionReport
from minimappr.spatial_audio.geometry import SIRITH_MIC_POSITIONS_M
from tests.object_render_rust_parity_fixtures import (
    FIXTURE_DIRECTORY,
    SCENE_METADATA_FILE,
    SCENE_NODE_ID,
    SCENE_RESIDUAL_FILE,
    SCENE_SAMPLE_RATE_HZ,
    SCENE_START_TIME_NS,
    SCENE_STEMS_FILE,
    build_parity_fixtures,
    scene_extraction_inputs,
)

pytestmark = pytest.mark.parity

# Regenerated goldens may differ from the checked-in ones only by BLAS/libm rounding.
GOLDEN_FLOAT_RELATIVE_TOLERANCE = 1e-9
GOLDEN_SIGNAL_ERROR_TOLERANCE_DB = -100.0
# Same bound the Rust parity test applies to the full extractor.
STEM_PARITY_ERROR_TOLERANCE_DB = -60.0


def _error_to_signal_db(actual: np.ndarray, expected: np.ndarray) -> float:
    error = float(np.sum((np.asarray(actual, np.float64) - np.asarray(expected, np.float64)) ** 2))
    signal = float(np.sum(np.asarray(expected, np.float64) ** 2))
    return 10.0 * np.log10(max(error, 1e-300) / max(signal, 1e-300))


def _assert_json_close(actual, expected, path: str = "") -> None:
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and actual.keys() == expected.keys(), path
        for key in expected:
            _assert_json_close(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), path
        for index, (first, second) in enumerate(zip(actual, expected)):
            _assert_json_close(first, second, f"{path}[{index}]")
    elif isinstance(expected, float) and not isinstance(expected, bool):
        assert actual == pytest.approx(expected, rel=GOLDEN_FLOAT_RELATIVE_TOLERANCE, abs=1e-12), path
    else:
        assert actual == expected, path


def _scene_metadata() -> dict:
    return json.loads((FIXTURE_DIRECTORY / SCENE_METADATA_FILE).read_text())


def _golden_rows(file_name: str, rows: int) -> np.ndarray:
    return np.fromfile(FIXTURE_DIRECTORY / file_name, dtype="<f4").reshape(rows, -1)


def test_checked_in_goldens_match_the_python_reference():
    json_files, binary_files = build_parity_fixtures()
    for name, content in json_files.items():
        _assert_json_close(json.loads(json.dumps(content)), json.loads((FIXTURE_DIRECTORY / name).read_text()), name)
    for name, array in binary_files.items():
        stored = np.fromfile(FIXTURE_DIRECTORY / name, dtype="<f4").reshape(array.shape)
        assert _error_to_signal_db(array, stored) < GOLDEN_SIGNAL_ERROR_TOLERANCE_DB, name


def test_golden_scene_exercises_nulls_and_the_post_filter():
    report = _scene_metadata()["expected_report"]
    assert [stem["nulled_source_indices"] for stem in report["stems"]] == [[1], [0]]
    assert all(stem["postfilter_disabled_reason"] is None for stem in report["stems"])
    assert all(stem["postfilter_floor_limited_cell_count"] > 0 for stem in report["stems"])


def _python_reference_result():
    signals, trajectories, config, tuning = scene_extraction_inputs()
    result = LcmvMultiSourceExtractor(config, tuning).extract(
        node_id=SCENE_NODE_ID,
        microphone_signals=signals,
        sample_rate_hz=SCENE_SAMPLE_RATE_HZ,
        start_time_ns=SCENE_START_TIME_NS,
        microphone_positions_node_local_m=SIRITH_MIC_POSITIONS_M,
        trajectories=trajectories,
    )
    return result, signals, trajectories, config, tuning


def _as_reported_by_the_sidecar(report: ExtractionReport) -> ExtractionReport:
    """The sidecar does not report every-frame nulls, so its client must claim none (all else is equal)."""
    stems = tuple(
        replace(stem, every_output_frame_nulled_source_ids=(), contributing_output_frame_count=None) for stem in report.stems
    )
    return replace(report, stems=stems)


def _golden_sidecar_transport(requests: list[dict]) -> httpx.MockTransport:
    """Answers like the sidecar with the golden report/stems (Python-produced, Rust-verified)."""
    metadata = _scene_metadata()

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        requests.append(payload)
        assert request.url.path == OBJECT_EXTRACTION_SIDECAR_ENDPOINT
        _golden_rows(SCENE_STEMS_FILE, len(payload["sources"])).tofile(payload["output_stems_path"])
        _golden_rows(SCENE_RESIDUAL_FILE, payload["channel_count"]).tofile(payload["output_residual_path"])
        return httpx.Response(200, json={"report": metadata["expected_report"]})

    return httpx.MockTransport(handler)


def _rust_extractor(config, tuning, transport: httpx.BaseTransport | None, url: str | None = "http://sidecar.test"):
    factory = None if transport is None else (lambda timeout: httpx.Client(transport=transport, timeout=timeout))
    return RustSidecarMultiSourceExtractor(config, RustSidecarExtractorClientSettings(sidecar_url=url), tuning, factory)


def _extract(extractor, signals, trajectories):
    return extractor.extract(
        node_id=SCENE_NODE_ID,
        microphone_signals=signals,
        sample_rate_hz=SCENE_SAMPLE_RATE_HZ,
        start_time_ns=SCENE_START_TIME_NS,
        microphone_positions_node_local_m=SIRITH_MIC_POSITIONS_M,
        trajectories=trajectories,
    )


def test_client_sends_the_golden_inputs_and_rebuilds_the_python_report():
    reference, signals, trajectories, config, tuning = _python_reference_result()
    requests: list[dict] = []
    result = _extract(_rust_extractor(config, tuning, _golden_sidecar_transport(requests)), signals, trajectories)
    metadata = _scene_metadata()
    (payload,) = requests
    assert payload["parameters"] == metadata["parameters"]
    assert payload["sources"] == [
        {"source_id": source["source_id"], "sample_spans": source["sample_spans"]} for source in metadata["sources"]
    ]
    assert result.report == _as_reported_by_the_sidecar(reference.report)
    for stem, reference_stem in zip(result.stems, reference.stems):
        assert (stem.source_id, stem.covariance_tier, stem.nulled_source_ids, stem.dropped_nulls, stem.gain_notes) == (
            reference_stem.source_id,
            reference_stem.covariance_tier,
            reference_stem.nulled_source_ids,
            reference_stem.dropped_nulls,
            reference_stem.gain_notes,
        )
        assert _error_to_signal_db(stem.samples, reference_stem.samples) < GOLDEN_SIGNAL_ERROR_TOLERANCE_DB
    assert result.residual_microphone_signals.shape == reference.residual_microphone_signals.shape


def test_rust_sidecar_without_a_url_raises_instead_of_falling_back():
    _, signals, trajectories, config, tuning = _python_reference_result()
    with pytest.raises(RustSidecarUnavailableError, match="no sidecar URL"):
        _extract(_rust_extractor(config, tuning, None, url=None), signals, trajectories)


def test_unreachable_sidecar_raises_unavailable():
    _, signals, trajectories, config, tuning = _python_reference_result()

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(RustSidecarUnavailableError, match="unreachable"):
        _extract(_rust_extractor(config, tuning, httpx.MockTransport(refuse)), signals, trajectories)


@pytest.mark.parametrize(
    ("status", "error_type"), [(404, RustSidecarUnavailableError), (422, RustSidecarExtractionError), (500, RustSidecarExtractionError)]
)
def test_sidecar_error_statuses_raise(status, error_type):
    _, signals, trajectories, config, tuning = _python_reference_result()
    transport = httpx.MockTransport(lambda request: httpx.Response(status, json={"detail": "boom"}))
    with pytest.raises(error_type):
        _extract(_rust_extractor(config, tuning, transport), signals, trajectories)


def test_backend_key_selects_the_extractor_and_accepts_rust_sidecar():
    _, _, _, config, tuning = _python_reference_result()
    assert OBJECT_RENDER_BACKENDS == {OBJECT_RENDER_BACKEND_PYTHON, OBJECT_RENDER_BACKEND_RUST_SIDECAR}
    assert isinstance(multi_source_extractor_for_backend("python", config, sidecar_url=None), LcmvMultiSourceExtractor)
    assert isinstance(
        multi_source_extractor_for_backend("rust_sidecar", config, sidecar_url="http://x", tuning=tuning),
        RustSidecarMultiSourceExtractor,
    )
    with pytest.raises(ValueError, match="not one of"):
        multi_source_extractor_for_backend("gpu", config, sidecar_url=None)
    from minimappr.config import Settings

    settings = Settings(object_render_backend="rust_sidecar")
    assert not [error for error in object_recording_setting_errors(settings) if "object_render_backend" in error]
    assert settings.object_recording_config().render_backend == OBJECT_RENDER_BACKEND_RUST_SIDECAR


def test_real_sidecar_matches_the_python_extractor(tmp_path: Path):
    from tests.rust_sidecar_e2e_helpers import running_rust_sidecar

    reference, signals, trajectories, config, tuning = _python_reference_result()
    with running_rust_sidecar(tmp_path) as (port, _spool_dir):
        result = _extract(_rust_extractor(config, tuning, None, url=f"http://127.0.0.1:{port}"), signals, trajectories)
    assert result.report == _as_reported_by_the_sidecar(reference.report)
    for stem, reference_stem in zip(result.stems, reference.stems):
        assert stem.gain_notes == reference_stem.gain_notes
        assert _error_to_signal_db(stem.samples, reference_stem.samples) < STEM_PARITY_ERROR_TOLERANCE_DB
    assert _error_to_signal_db(result.residual_microphone_signals, reference.residual_microphone_signals) < (
        STEM_PARITY_ERROR_TOLERANCE_DB
    )
