"""Classification backlog of a replay (Wave 2 integration: the continuous-
source flip bar "helper backlog not worse").

A ``ReplayObserver`` that samples the app's own status surfaces while the
bundle is posted (at most once per ``sample_interval_seconds`` of wall time)
and once at the end:
- Python pipeline (``GET /api/v1/fusion/status``): the classification queue
  depth (peak over the samples), classification stage in/out and drops;
- Rust sidecar (its ``/api/v1/dsp/status``, ingest backend ``rust`` only):
  pending manifests (peak) and classifier helper attempts / renders / drops.
Status reads are best effort (a failed read is skipped and counted), so the
recorder can never fail a replay.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from minimappr.sim.use_case_replay_bridge import ReplayObserver

DEFAULT_SAMPLE_INTERVAL_SECONDS = 1.0
FUSION_STATUS_PATH = "/api/v1/fusion/status"
SIDECAR_DSP_STATUS_PATH = "/api/v1/dsp/status"


@dataclass
class PipelineLoad:
    peak_classification_queue_depth: int = 0
    peak_sidecar_pending_manifest_count: int = 0
    classification_stage_in: int = 0
    classification_stage_out: int = 0
    classification_drops: int = 0
    # Python direct ingest: solves the pipeline ran (event + cadence fixes).
    localization_stage_in: int = 0
    sidecar_localization_results: int = 0
    sidecar_classification_attempts: int = 0
    sidecar_classifier_renders: int = 0
    sidecar_classification_drops: int = 0
    samples: int = 0
    failed_reads: int = 0
    metrics_prefix: str = "pipeline_load"
    errors: list[str] = field(default_factory=list)
    # Last-sampled FusionMetrics counters of the position-observation (tracker
    # feed) stage: where a solve stopped short of a track.
    position_observation_counters: dict[str, float] = field(default_factory=dict)

    def as_metrics(self) -> dict[str, float]:
        names = (
            "peak_classification_queue_depth",
            "peak_sidecar_pending_manifest_count",
            "classification_stage_in",
            "classification_stage_out",
            "classification_drops",
            "localization_stage_in",
            "sidecar_localization_results",
            "sidecar_classification_attempts",
            "sidecar_classifier_renders",
            "sidecar_classification_drops",
        )
        load_metrics = {f"{self.metrics_prefix}_{name}": float(getattr(self, name)) for name in names}
        load_metrics.update(
            {f"{self.metrics_prefix}_{name}": value for name, value in self.position_observation_counters.items()}
        )
        return load_metrics


class PipelineLoadRecorder(ReplayObserver):
    def __init__(self, sample_interval_seconds: float = DEFAULT_SAMPLE_INTERVAL_SECONDS) -> None:
        self._sample_interval_ns = int(sample_interval_seconds * 1_000_000_000)
        self._last_sample_ns = 0
        self._client: Any = None
        self._sidecar_base_url: str | None = None
        self.load = PipelineLoad()

    def on_app_started(self, client: Any, request: Any) -> None:
        self._client = client
        settings = client.app.state.settings
        if getattr(settings, "ingest_backend", "python") == "rust":
            self._sidecar_base_url = settings.ingest_base_url.rstrip("/")

    def on_upload_posted(self, upload: Any, receipt: Any) -> None:
        now_ns = time.monotonic_ns()
        if now_ns - self._last_sample_ns < self._sample_interval_ns:
            return
        self._last_sample_ns = now_ns
        self._sample()

    def on_replay_finished(self, client: Any) -> None:
        self._sample()

    def _sample(self) -> None:
        self.load.samples += 1
        fusion_status = self._read_fusion_status()
        if fusion_status is not None:
            queue = fusion_status.get("queue") or {}
            metrics = fusion_status.get("metrics") or {}
            self.load.peak_classification_queue_depth = max(
                self.load.peak_classification_queue_depth, int(queue.get("classification_depth") or 0)
            )
            self.load.classification_stage_in = int(metrics.get("classification_stage_in") or 0)
            self.load.classification_stage_out = int(metrics.get("classification_stage_out") or 0)
            self.load.localization_stage_in = int(metrics.get("localization_stage_in") or 0)
            self.load.classification_drops = int(sum((metrics.get("classification_drops_by_reason") or {}).values()))
            self.load.position_observation_counters = {
                name: float(value)
                for name, value in metrics.items()
                if name.startswith("position_observation") and isinstance(value, (int, float)) and not isinstance(value, bool)
            }
        if self._sidecar_base_url is not None:
            dsp_status = self._read_sidecar_status()
            if dsp_status:
                self.load.peak_sidecar_pending_manifest_count = max(
                    self.load.peak_sidecar_pending_manifest_count, int(dsp_status.get("pending_manifest_count") or 0)
                )
                self.load.sidecar_classification_attempts = int(dsp_status.get("total_classification_attempts") or 0)
                self.load.sidecar_classifier_renders = int(dsp_status.get("total_classifier_renders") or 0)
                self.load.sidecar_localization_results = int(dsp_status.get("total_localization_results") or 0)
                self.load.sidecar_classification_drops = int(dsp_status.get("total_classification_drops") or 0)

    def _read_fusion_status(self) -> dict | None:
        try:
            response = self._client.get(FUSION_STATUS_PATH)
        except Exception as exc:  # noqa: BLE001 - observability only, never fails the replay
            self._record_failure(f"fusion status: {type(exc).__name__}: {exc}")
            return None
        if response.status_code != 200:
            self._record_failure(f"fusion status HTTP {response.status_code}")
            return None
        return response.json()

    def _read_sidecar_status(self) -> dict:
        from minimappr.main import _fetch_json_from_sidecar

        status = _fetch_json_from_sidecar(self._sidecar_base_url, SIDECAR_DSP_STATUS_PATH)
        if not status:
            self._record_failure("sidecar dsp status unavailable")
        return status

    def _record_failure(self, text: str) -> None:
        self.load.failed_reads += 1
        if len(self.load.errors) < 10:
            self.load.errors.append(text)
