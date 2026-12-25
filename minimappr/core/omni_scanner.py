"""Continuous omni scanner — periodic site-wide classification of ambient audio.

The scanner is the "BirdNET always runs on continuous omni batches (~30s)" half of
the classifier overhaul. It runs one asyncio task, started/stopped with the
FusionNode. Each tick it pulls a recent window per registered node from the ring
buffers, skips what it has already read (``omni_scan_new_audio``), RMS-gates it, runs the ``omni_continuous`` routing-context classifier in
a worker thread, and hands the result to a sink callback (the FusionNode's
``ingest_continuous_scan_result``) which routes it through the normal omni
assembly + site-wide dedupe path.

Scheduling is deadline-based with skip-if-behind backpressure: if a scan cycle
overruns the interval the next deadline is reset to "now" (a scan is skipped) and
an overrun is counted, so a slow classifier can never make the scanner spiral.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Awaitable, Callable

import numpy as np

from minimappr.classifiers.base import AudioClassifier, NewAudioClip
from minimappr.core.classifier_high_band_reference import (
    UnsteeredBandSplitRenderConfig,
    render_unsteered_band_split,
)
from minimappr.core.listener_gap_concealment import conceal_listener_gaps
from minimappr.core.node_registry import NodeRegistry
from minimappr.core.omni_scan_new_audio import (
    OmniScanNewAudioTracker,
    OmniScanReadKind,
    OmniScanReadPlan,
    OmniScanReadPolicy,
)
from minimappr.core.omni_scan_noise_floor_gate import OmniScanNoiseFloorGate, OmniScanNoiseFloorGateConfig
from minimappr.core.recent_sensor_windows import RecentSensorWindows
from minimappr.models import ClassificationResult, NodeSpec

logger = logging.getLogger(__name__)

NANOSECONDS_PER_SECOND = 1_000_000_000
# The minimum of new audio is capped at this share of the interval and the
# window: a node streaming without a break brings one interval of audio per scan,
# so even with half of it lost it is not cut short.
MAX_MINIMUM_NEW_AUDIO_SHARE = 0.5


@dataclass(slots=True)
class OmniScanResult:
    """One node's continuous-scan classification, handed to the sink."""

    node: NodeSpec
    sensor_id: str
    audio: np.ndarray
    sample_rate_hz: int
    end_time_ns: int
    classification: ClassificationResult
    rms: float
    # ``audio`` with lost packets concealed like the sidecar's listenable
    # windows, for playback and snippets. ``audio`` itself (what was classified)
    # keeps the zero fill. The same array as ``audio`` when the window had no gap.
    listening_audio: np.ndarray | None = None


ScanSink = Callable[[OmniScanResult], Awaitable[None]]


def _rms(signal: np.ndarray) -> float:
    if signal.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(signal, dtype=np.float64))))


def _planned_read(
    recent: RecentSensorWindows, plan: OmniScanReadPlan
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], int]:
    """(windows, coverage, end time) of the part of ``recent`` the plan reads."""
    part = slice(plan.start_offset, plan.end_offset)
    window_samples = next(iter(recent.windows.values())).size
    unread_tail_ns = round((window_samples - plan.end_offset) * NANOSECONDS_PER_SECOND / recent.sample_rate_hz)
    return (
        {sensor_id: samples[part] for sensor_id, samples in recent.windows.items()},
        {sensor_id: mask[part] for sensor_id, mask in recent.coverage.items()},
        recent.latest_end_ns - unread_tail_ns,
    )


def _clearest_channel_and_common_length(
    aligned: dict[str, np.ndarray],
) -> tuple[str, np.ndarray, int]:
    """(sensor id, samples) of the loudest channel, and the shortest channel length."""
    sensor_id, clearest_channel = max(aligned.items(), key=lambda kv: _rms(kv[1]))
    common_sample_count = min(channel.size for channel in aligned.values())
    return sensor_id, clearest_channel, common_sample_count


def _render_unsteered_window(
    aligned: dict[str, np.ndarray],
    sensor_ids: list[str],
    common_sample_count: int,
    sample_rate_hz: int,
    sensor_positions_m: np.ndarray | None,
    render_config: UnsteeredBandSplitRenderConfig,
) -> np.ndarray:
    """Band-split render when geometry is given, else the plain channel mean."""
    stacked = np.stack(
        [np.asarray(aligned[sid][:common_sample_count], dtype=np.float32) for sid in sensor_ids]
    )
    if sensor_positions_m is not None:
        return render_unsteered_band_split(stacked, sensor_positions_m, int(sample_rate_hz), render_config).samples
    return np.mean(stacked, axis=0, dtype=np.float32)


class ContinuousOmniScanner:
    def __init__(
        self,
        *,
        settings,
        classifier: AudioClassifier,
        registry: NodeRegistry,
        buffer,
        sink: ScanSink,
        clock: Callable[[], float] = time.monotonic,
        high_band_reference_mic_enabled: bool = False,
        unsteered_render_config: UnsteeredBandSplitRenderConfig | None = None,
        noise_floor_gate_config: OmniScanNoiseFloorGateConfig | None = None,
        new_audio_tracker: OmniScanNewAudioTracker | None = None,
    ) -> None:
        self._settings = settings
        self._classifier = classifier
        self._registry = registry
        self._buffer = buffer
        self._sink = sink
        self._clock = clock

        self._interval_seconds = max(1.0, float(settings.omni_scan_interval_seconds))
        self._window_seconds = max(0.5, float(settings.omni_scan_window_seconds))
        self._read_policy = OmniScanReadPolicy(
            minimum_new_audio_seconds=min(
                max(0.0, float(settings.omni_scan_min_new_audio_seconds)),
                MAX_MINIMUM_NEW_AUDIO_SHARE * min(self._interval_seconds, self._window_seconds),
            ),
            normal_overlap_seconds=max(0.0, self._window_seconds - self._interval_seconds),
        )
        # The owner passes one that outlives this scanner's restarts.
        self._new_audio_tracker = new_audio_tracker or OmniScanNewAudioTracker()
        self._min_rms = max(0.0, float(settings.omni_scan_min_rms))
        self._clearest_channel_gate_enabled = bool(settings.omni_scan_clearest_channel_gate_enabled)
        # Reference-mic high band flag (render contract §2a, default off);
        # the integrator passes the classifier_render_high_band_reference_mic_enabled setting.
        self._high_band_reference_mic_enabled = bool(high_band_reference_mic_enabled)
        self._unsteered_render_config = unsteered_render_config or UnsteeredBandSplitRenderConfig()
        # Plan 2E (default on): a window also passes when it stands over the
        # node's tracked floor, so a faint far call is not lost to min_rms.
        # The integrator passes the omni_scan_noise_floor_relative_* projection.
        noise_floor_gate_config = noise_floor_gate_config or OmniScanNoiseFloorGateConfig()
        self._noise_floor_gate = (
            OmniScanNoiseFloorGate(noise_floor_gate_config) if noise_floor_gate_config.enabled else None
        )

        self._task: asyncio.Task | None = None
        self._stop_event = asyncio.Event()
        self._overrun_log_last_s = 0.0

        # Telemetry surfaced in FusionNode.status().
        self._scans_completed = 0
        self._scans_skipped_rms = 0
        self._scans_skipped_no_audio = 0
        self._scans_skipped_no_new_audio = 0
        self._scans_new_part_only = 0
        self._scans_skipped_node_position_missing = 0
        self._overruns = 0
        self._last_scan_monotonic: float | None = None
        self._errors = 0
        self._high_band_reference_renders = 0
        self._high_band_reference_skipped_no_geometry = 0
        self._scans_admitted_noise_floor_relative = 0
        self._last_noise_floor_peak_excess_db: float | None = None
        self._scans_listening_concealed = 0

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    async def start(self) -> None:
        if self._task is not None:
            return
        if not self._settings.omni_scan_enabled:
            logger.info("Continuous omni scanner disabled (omni_scan_enabled=False); idle.")
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._run_loop(), name="omni-scanner")

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
            self._task = None
        try:
            await asyncio.wait_for(asyncio.to_thread(self._classifier.close), timeout=10.0)
        except Exception:  # noqa: BLE001
            logger.warning("Omni scanner classifier close failed or timed out", exc_info=True)

    # ------------------------------------------------------------------ #
    # Loop
    # ------------------------------------------------------------------ #
    async def _run_loop(self) -> None:
        deadline = self._clock() + self._interval_seconds
        while not self._stop_event.is_set():
            now = self._clock()
            wait = deadline - now
            if wait > 0:
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=wait)
                    return  # stop requested
                except asyncio.TimeoutError:
                    pass
            start = self._clock()
            try:
                await self.scan_once()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 — one bad tick must not kill the loop
                self._errors += 1
                logger.exception("Continuous omni scan tick failed")
            elapsed = self._clock() - start
            if elapsed > self._interval_seconds:
                # Skip-if-behind: reset deadline to now so we don't spiral.
                self._overruns += 1
                self._maybe_log_overrun(elapsed)
                deadline = self._clock()
            else:
                deadline += self._interval_seconds

    def _maybe_log_overrun(self, elapsed: float) -> None:
        now = self._clock()
        if now - self._overrun_log_last_s >= 30.0:
            self._overrun_log_last_s = now
            logger.warning(
                "Omni scan overran interval (%.1fs > %.1fs); skipping ahead.",
                elapsed,
                self._interval_seconds,
            )

    # ------------------------------------------------------------------ #
    # One scan
    # ------------------------------------------------------------------ #
    async def scan_once(self) -> None:
        nodes = await self._registry.list_nodes()
        self._new_audio_tracker.retain_nodes({runtime.spec.id for runtime in nodes})
        for runtime in nodes:
            if self._stop_event.is_set():
                return
            await self._scan_node(runtime.spec, runtime.sensor_ids)

    async def _scan_node(self, node: NodeSpec, sensor_ids: list[str]) -> None:
        if not sensor_ids:
            return
        if node.position_m is None:
            # Counted: an unplaced node (e.g. GPS dropout) is otherwise invisible here.
            self._scans_skipped_node_position_missing += 1
            return
        recent = await self._buffer.get_recent_windows_with_positions_for_sensors(
            sensor_ids, self._window_seconds
        )
        if recent is None:
            self._scans_skipped_no_audio += 1
            return
        read_plan = await asyncio.to_thread(self._new_audio_tracker.plan_read, node.id, recent, self._read_policy)
        if not read_plan.reads_audio:
            self._scans_skipped_no_new_audio += 1
            return
        if read_plan.kind is OmniScanReadKind.NEW_PART_ONLY:
            self._scans_new_part_only += 1
        sample_rate_hz = recent.sample_rate_hz
        aligned, coverage, end_time_ns = _planned_read(recent, read_plan)
        # A ~15 s multi-channel window: per-channel RMS, stack, mean and RMS all
        # run in worker threads. ``aligned`` holds buffer copies the loop never
        # touches again, so handing them to a thread is race-free.
        sensor_id, clearest_channel, common_sample_count = await asyncio.to_thread(
            _clearest_channel_and_common_length, aligned
        )
        if common_sample_count == 0:
            self._scans_skipped_no_audio += 1
            return
        if self._clearest_channel_gate_enabled:
            # Candidate (default off): the channel mean can phase-cancel a
            # narrowband call that one microphone hears clearly.
            audio = np.asarray(clearest_channel, dtype=np.float32)
        else:
            audio = await self._unsteered_audio(aligned, common_sample_count, sample_rate_hz)
        rms = await asyncio.to_thread(_rms, audio)
        stands_over_floor = await self._stands_over_noise_floor(node.id, audio, sample_rate_hz)
        if rms < self._min_rms:
            if not stands_over_floor:
                self._scans_skipped_rms += 1
                await asyncio.to_thread(self._new_audio_tracker.mark_read, node.id, recent, read_plan)
                return
            self._scans_admitted_noise_floor_relative += 1

        classification = await self._classification(audio, recent, read_plan)
        # Only now: a failed classification leaves the audio new for the next tick.
        await asyncio.to_thread(self._new_audio_tracker.mark_read, node.id, recent, read_plan)
        listening_audio = await self._listening_audio(
            aligned, coverage, sensor_id, common_sample_count, sample_rate_hz, audio
        )
        self._scans_completed += 1
        self._last_scan_monotonic = self._clock()
        await self._sink(
            OmniScanResult(
                node=node,
                sensor_id=sensor_id,
                audio=audio,
                sample_rate_hz=sample_rate_hz,
                end_time_ns=end_time_ns,
                classification=classification,
                rms=rms,
                listening_audio=listening_audio,
            )
        )

    async def _classification(
        self, audio: np.ndarray, recent: RecentSensorWindows, plan: OmniScanReadPlan
    ) -> ClassificationResult:
        if plan.kind is OmniScanReadKind.FULL_WINDOW:
            return await asyncio.to_thread(self._classifier.classify, audio, recent.sample_rate_hz)
        # A clip can be too short for an alarm cadence; that member gets the window.
        _, clearest_channel, sample_count = await asyncio.to_thread(
            _clearest_channel_and_common_length, recent.windows
        )
        if self._clearest_channel_gate_enabled:
            window = np.asarray(clearest_channel, dtype=np.float32)
        else:
            window = await self._unsteered_audio(
                recent.windows, sample_count, recent.sample_rate_hz, count_render_telemetry=False
            )
        new_audio = NewAudioClip(clip=audio, window=window, window_sample_is_new=plan.window_sample_is_new)
        return await asyncio.to_thread(self._classifier.classify_new_audio, new_audio, recent.sample_rate_hz)

    async def _listening_audio(
        self,
        aligned: dict[str, np.ndarray],
        coverage: dict[str, np.ndarray],
        sensor_id: str,
        common_sample_count: int,
        sample_rate_hz: int,
        classified_audio: np.ndarray,
    ) -> np.ndarray:
        """``classified_audio`` re-rendered from per-channel concealed copies.

        Concealment runs per channel before the mix, as in the sidecar: a gap on
        one channel only dents the mix, so concealing the mix would overwrite
        the other channels' real audio. Gap-free windows reuse the classified array.
        """
        if all(bool(np.all(mask)) for mask in coverage.values()):
            return classified_audio
        concealed_aligned: dict[str, np.ndarray] = {}
        for channel_sensor_id, samples in aligned.items():
            concealed_aligned[channel_sensor_id], _ = await asyncio.to_thread(
                conceal_listener_gaps, samples, coverage[channel_sensor_id], int(sample_rate_hz)
            )
        self._scans_listening_concealed += 1
        if self._clearest_channel_gate_enabled:
            return concealed_aligned[sensor_id]
        # The listening re-render is not a second scan render: telemetry counts once.
        return await self._unsteered_audio(
            concealed_aligned, common_sample_count, sample_rate_hz, count_render_telemetry=False
        )

    async def _stands_over_noise_floor(self, node_id: str, audio: np.ndarray, sample_rate_hz: int) -> bool:
        """Relative gate decision; evaluated on every window (not only those the
        absolute gate rejects) so the node's floor keeps tracking loud sites too."""
        if self._noise_floor_gate is None:
            return False
        # One rFFT pass over the whole window: off the event loop.
        decision = await asyncio.to_thread(
            self._noise_floor_gate.evaluate, node_id, audio, int(sample_rate_hz), self._clock()
        )
        self._last_noise_floor_peak_excess_db = decision.peak_excess_db
        return decision.passed

    async def _unsteered_audio(
        self,
        aligned: dict[str, np.ndarray],
        common_sample_count: int,
        sample_rate_hz: int,
        *,
        count_render_telemetry: bool = True,
    ) -> np.ndarray:
        """Normalized channel sum, with the band above half the alias cutoff
        taken from one reference mic (contract §2a).

        The sum keeps its incoherent-noise reduction where it is coherent for
        any direction; above that the mics' relative phase combs a call, so a
        single mic is used instead. Without registered geometry the cutoff is
        unknown and the plain sum is kept.
        """
        sensor_ids = list(aligned)
        sensor_positions_m: np.ndarray | None = None
        if self._high_band_reference_mic_enabled and len(sensor_ids) > 1:
            positions = await self._registry.sensor_positions()
            if all(sid in positions for sid in sensor_ids):
                sensor_positions_m = np.vstack([positions[sid] for sid in sensor_ids])
            elif count_render_telemetry:
                self._high_band_reference_skipped_no_geometry += 1
        audio = await asyncio.to_thread(
            _render_unsteered_window,
            aligned,
            sensor_ids,
            common_sample_count,
            sample_rate_hz,
            sensor_positions_m,
            self._unsteered_render_config,
        )
        if sensor_positions_m is not None and count_render_telemetry:
            self._high_band_reference_renders += 1
        return audio

    # ------------------------------------------------------------------ #
    # Telemetry
    # ------------------------------------------------------------------ #
    def stats(self) -> dict[str, object]:
        return {
            "enabled": bool(self._settings.omni_scan_enabled),
            "running": self._task is not None and not self._task.done(),
            "interval_seconds": self._interval_seconds,
            "window_seconds": self._window_seconds,
            "min_rms": self._min_rms,
            "min_new_audio_seconds": self._read_policy.minimum_new_audio_seconds,
            "clearest_channel_gate_enabled": self._clearest_channel_gate_enabled,
            "noise_floor_relative_gate_enabled": self._noise_floor_gate is not None,
            "noise_floor_relative_db": (
                self._noise_floor_gate.config.relative_db if self._noise_floor_gate is not None else None
            ),
            "scans_admitted_noise_floor_relative": self._scans_admitted_noise_floor_relative,
            "last_noise_floor_peak_excess_db": self._last_noise_floor_peak_excess_db,
            "scans_completed": self._scans_completed,
            "scans_skipped_rms": self._scans_skipped_rms,
            "scans_skipped_no_audio": self._scans_skipped_no_audio,
            "scans_skipped_no_new_audio": self._scans_skipped_no_new_audio,
            "scans_new_part_only": self._scans_new_part_only,
            "scans_skipped_node_position_missing": self._scans_skipped_node_position_missing,
            "scans_listening_concealed": self._scans_listening_concealed,
            "overruns": self._overruns,
            "errors": self._errors,
            "high_band_reference_mic_enabled": self._high_band_reference_mic_enabled,
            "high_band_reference_renders": self._high_band_reference_renders,
            "high_band_reference_skipped_no_geometry": self._high_band_reference_skipped_no_geometry,
        }


__all__ = ["ContinuousOmniScanner", "OmniScanResult", "ScanSink"]
