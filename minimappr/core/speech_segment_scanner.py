"""Continuous per-node speech scanner (S1): polls the live buffer, runs the VAD
segmenter off the event loop, hands :class:`SpeechUtterance` objects to a sink.

Never on the ingest path: one asyncio task polls ``MultiSensorBuffer`` every
``speech_vad_poll_interval_seconds`` (probe E: poll, never hook ``append``;
combined process role only - the api role has no live buffer). Each node keeps
an audio-time cursor; each poll reads ``[cursor, buffer_end - holdback)`` from
the node's VAD reference channel (first sensor id in sorted order: one
microphone, since summing a tetra's capsules comb-filters speech above ~2 kHz)
and feeds it to the segmenter on a dedicated single-thread executor - not the
default executor, which the buffer's own appends use via ``asyncio.to_thread``.

Audio is pinned in the buffer at VAD onset (``onset - pre_roll``) so the
utterance's audio cannot be evicted before extraction; the pin id travels as
``SpeechUtterance.buffer_pin_id`` and the consumer must ``buffer.unpin`` it
when done. A run the segmenter discards releases its pin here.

Buffer trouble (missing node audio, overrun past the cursor, gaps, timeline
regressions, read errors) and inference/sink errors are caught and counted in
:meth:`status`; one bad node or tick never stops the loop.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Awaitable, Callable

import numpy as np

from minimappr.core.speech_config import SpeechVadConfig
from minimappr.core.speech_contracts import SpeechUtterance, VadSegment
from minimappr.core.speech_vad_segmenter import (
    NANOSECONDS_PER_MILLISECOND,
    NANOSECONDS_PER_SECOND,
    SileroSpeechVadSegmenter,
    SpeechVadThresholds,
)

logger = logging.getLogger(__name__)

UtteranceSink = Callable[[SpeechUtterance], Awaitable[None]]
NodeSensorIdsProvider = Callable[[], Awaitable[dict[str, tuple[str, ...]]]]
VadConfigProvider = Callable[[], SpeechVadConfig]

SPEECH_VAD_PIN_PREFIX = "speech-vad"


@dataclass(frozen=True, slots=True)
class SpeechSegmentScannerTuning:
    """Module-local constants not exposed as Settings keys."""

    # Read this far behind the buffer end so late packets fill their holes first.
    read_holdback_ms: float = 200.0
    # Longest span read in one poll; further behind than this the cursor skips
    # ahead (counted) instead of feeding a backlog that would delay every node.
    max_read_seconds: float = 5.0
    # A read shorter than requested by more than this is a buffer overrun.
    overrun_tolerance_ms: float = 5.0
    executor_worker_threads: int = 1
    pin_audio_at_onset: bool = True
    # A node whose audio stops advancing for this long (wall clock) while it
    # holds pins is flushed: waiting utterances go out with whatever post-roll
    # exists and the open run is dropped. Without it, a node going offline
    # mid-utterance keeps its pin until the buffer's 5 min TTL floor, and while
    # any pin is older than the ring the buffer grows for EVERY sensor, making
    # each ingest append O(buffer) (see ``MultiSensorBuffer.pin``).
    stalled_node_pin_release_seconds: float = 10.0


@dataclass(slots=True)
class NodeScanCounters:
    polls: int = 0
    reads: int = 0
    audio_seconds_scanned: float = 0.0
    inference_cpu_seconds: float = 0.0
    missing_node_audio: int = 0
    window_unavailable: int = 0
    buffer_overruns: int = 0
    gap_samples: int = 0
    timeline_regressions: int = 0
    catch_up_skips: int = 0
    buffer_read_errors: int = 0
    inference_errors: int = 0
    sink_errors: int = 0
    utterances_emitted: int = 0
    pins_released_discarded_run: int = 0
    stalled_node_flushes: int = 0

    def as_dict(self) -> dict[str, float | int]:
        values: dict[str, float | int] = {name: getattr(self, name) for name in self.__slots__}
        values["inference_cpu_ms_per_audio_second"] = (
            1000.0 * self.inference_cpu_seconds / self.audio_seconds_scanned if self.audio_seconds_scanned > 0 else 0.0
        )
        return values


@dataclass(slots=True)
class _NodeScanState:
    vad_sensor_id: str
    sensor_ids: tuple[str, ...]
    cursor_ns: int | None = None
    open_pin_id: str | None = None
    open_pin_onset_ns: int | None = None
    last_audio_progress_monotonic: float | None = None
    # Closed utterances waiting until their post-roll has been read.
    waiting_for_post_roll: list[SpeechUtterance] = field(default_factory=list)
    counters: NodeScanCounters = field(default_factory=NodeScanCounters)


def node_sensor_ids_from_registry(registry) -> NodeSensorIdsProvider:
    """Adapter for ``core.node_registry.NodeRegistry``."""

    async def provide() -> dict[str, tuple[str, ...]]:
        return {runtime.spec.id: tuple(runtime.sensor_ids) for runtime in await registry.list_nodes() if runtime.sensor_ids}

    return provide


class SpeechSegmentScanner:
    def __init__(
        self,
        *,
        buffer,
        segmenter: SileroSpeechVadSegmenter,
        node_sensor_ids_provider: NodeSensorIdsProvider,
        vad_config_provider: VadConfigProvider,
        sink: UtteranceSink,
        tuning: SpeechSegmentScannerTuning | None = None,
        model_description: dict[str, str] | None = None,
    ) -> None:
        self._buffer = buffer
        self._segmenter = segmenter
        self._node_sensor_ids_provider = node_sensor_ids_provider
        self._vad_config_provider = vad_config_provider
        self._sink = sink
        self._tuning = tuning or SpeechSegmentScannerTuning()
        self._model_description = dict(model_description or {})
        self._nodes: dict[str, _NodeScanState] = {}
        self._executor: ThreadPoolExecutor | None = None
        self._task: asyncio.Task | None = None
        self._stop_event = asyncio.Event()
        # Serializes polls: cursors and segmenter streams assume one poll at a time.
        self._scan_lock = asyncio.Lock()
        self._tick_errors = 0
        self._tick_overruns = 0
        self._node_list_errors = 0

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    async def start(self) -> None:
        if self._task is not None:
            return
        self._executor = ThreadPoolExecutor(max_workers=self._tuning.executor_worker_threads, thread_name_prefix="speech-vad")
        self._stop_event.clear()
        self._task = asyncio.create_task(self._run_loop(), name="speech-vad-scanner")

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        for node_id in list(self._nodes):
            self._forget_node(node_id)
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None

    async def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            interval_seconds = float(self._vad_config_provider().poll_interval_seconds)
            started = time.monotonic()
            try:
                await self.scan_once()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - one bad tick must not kill the loop
                self._tick_errors += 1
                logger.exception("speech VAD scan tick failed")
            remaining = interval_seconds - (time.monotonic() - started)
            if remaining <= 0:
                self._tick_overruns += 1
                remaining = 0.0
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=remaining)
                return
            except asyncio.TimeoutError:
                pass

    # ------------------------------------------------------------------ #
    # One poll
    # ------------------------------------------------------------------ #
    async def scan_once(self) -> None:
        async with self._scan_lock:
            await self._scan_all_nodes()

    async def _scan_all_nodes(self) -> None:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=self._tuning.executor_worker_threads, thread_name_prefix="speech-vad")
        try:
            node_sensor_ids = await self._node_sensor_ids_provider()
        except Exception:  # noqa: BLE001 - registry trouble: count, retry next tick
            self._node_list_errors += 1
            logger.exception("speech VAD scanner could not list nodes")
            return
        for node_id in [known for known in self._nodes if known not in node_sensor_ids]:
            self._forget_node(node_id)
        vad_config = self._vad_config_provider()
        self._segmenter.apply_thresholds(SpeechVadThresholds.from_vad_config(vad_config))
        for node_id, sensor_ids in node_sensor_ids.items():
            if self._stop_event.is_set():
                return
            if not sensor_ids:
                continue
            state = self._node_state(node_id, sensor_ids)
            await self._scan_node(node_id, state, vad_config)

    def _node_state(self, node_id: str, sensor_ids: tuple[str, ...]) -> _NodeScanState:
        vad_sensor_id = sorted(sensor_ids)[0]
        state = self._nodes.get(node_id)
        if state is None or state.vad_sensor_id != vad_sensor_id:
            if state is not None:
                self._forget_node(node_id)
            state = _NodeScanState(vad_sensor_id=vad_sensor_id, sensor_ids=tuple(sorted(sensor_ids)))
            self._nodes[node_id] = state
        state.sensor_ids = tuple(sorted(sensor_ids))
        return state

    async def _scan_node(self, node_id: str, state: _NodeScanState, vad_config: SpeechVadConfig) -> None:
        counters = state.counters
        counters.polls += 1
        read = await self._read_new_audio(state)
        if read is None:
            await self._flush_pins_if_node_stalled(node_id, state)
            return
        state.last_audio_progress_monotonic = time.monotonic()
        samples, sample_rate_hz, window_start_ns, read_end_ns = read
        loop = asyncio.get_running_loop()
        try:
            segments, cpu_seconds = await loop.run_in_executor(
                self._executor, self._feed_segmenter_measuring_cpu, node_id, samples, sample_rate_hz, window_start_ns
            )
        except Exception:  # noqa: BLE001 - model failure on one node: count, restart its stream
            counters.inference_errors += 1
            logger.exception("speech VAD inference failed for node %s", node_id)
            self._segmenter.reset(node_id)
            self._release_open_pin(state)
            return
        counters.reads += 1
        counters.inference_cpu_seconds += cpu_seconds
        counters.audio_seconds_scanned += samples.size / sample_rate_hz
        for segment in segments:
            state.waiting_for_post_roll.append(self._utterance_from_segment(node_id, state, segment, vad_config))
        self._track_onset_pin(node_id, state, vad_config)
        await self._emit_utterances_with_post_roll_read(state, read_end_ns)

    def _feed_segmenter_measuring_cpu(
        self, node_id: str, samples: np.ndarray, sample_rate_hz: int, window_start_ns: int
    ) -> tuple[tuple[VadSegment, ...], float]:
        cpu_started = time.thread_time()
        segments = self._segmenter.feed(node_id=node_id, samples=samples, sample_rate_hz=sample_rate_hz, window_start_ns=window_start_ns)
        return segments, time.thread_time() - cpu_started

    async def _read_new_audio(self, state: _NodeScanState) -> tuple[np.ndarray, int, int, int] | None:
        """``(samples, rate, window_start_ns, read_end_ns)`` of unread audio, or None (counted)."""
        counters = state.counters
        tuning = self._tuning
        try:
            snapshot = (await self._buffer.snapshot_state([state.vad_sensor_id]))[0]
        except Exception:  # noqa: BLE001 - buffer edge
            counters.buffer_read_errors += 1
            logger.exception("speech VAD buffer snapshot failed for %s", state.vad_sensor_id)
            return None
        if not snapshot.get("present") or snapshot.get("end_time_ns") is None:
            counters.missing_node_audio += 1
            return None
        sample_rate_hz = int(snapshot["sample_rate_hz"])
        read_end_ns = int(snapshot["end_time_ns"]) - int(tuning.read_holdback_ms * NANOSECONDS_PER_MILLISECOND)
        if state.cursor_ns is None:
            state.cursor_ns = read_end_ns
            return None
        if read_end_ns < state.cursor_ns - int(tuning.overrun_tolerance_ms * NANOSECONDS_PER_MILLISECOND):
            counters.timeline_regressions += 1
            state.cursor_ns = read_end_ns
            return None
        if read_end_ns <= state.cursor_ns:
            return None
        max_read_ns = int(tuning.max_read_seconds * NANOSECONDS_PER_SECOND)
        if read_end_ns - state.cursor_ns > max_read_ns:
            counters.catch_up_skips += 1
            state.cursor_ns = read_end_ns - max_read_ns
        requested_seconds = (read_end_ns - state.cursor_ns) / NANOSECONDS_PER_SECOND
        try:
            windows = await self._buffer.get_synchronized_window_ending_at_with_coverage(
                [state.vad_sensor_id], read_end_ns, requested_seconds, sample_rate_hz
            )
        except Exception:  # noqa: BLE001 - buffer edge
            counters.buffer_read_errors += 1
            logger.exception("speech VAD buffer read failed for %s", state.vad_sensor_id)
            return None
        window = windows.get(state.vad_sensor_id)
        if window is None or window[0].size == 0:
            counters.window_unavailable += 1
            return None
        samples, coverage = window
        requested_samples = int(round(requested_seconds * sample_rate_hz))
        overrun_tolerance_samples = int(tuning.overrun_tolerance_ms * sample_rate_hz / 1000.0)
        if samples.size < requested_samples - overrun_tolerance_samples:
            # The cursor fell off the ring buffer: the segmenter sees the jump and restarts.
            counters.buffer_overruns += 1
        counters.gap_samples += int(coverage.size - np.count_nonzero(coverage))
        window_start_ns = read_end_ns - int(round(samples.size * NANOSECONDS_PER_SECOND / sample_rate_hz))
        state.cursor_ns = read_end_ns
        return np.asarray(samples, dtype=np.float32), sample_rate_hz, window_start_ns, read_end_ns

    # ------------------------------------------------------------------ #
    # Utterances and pins
    # ------------------------------------------------------------------ #
    def _utterance_from_segment(
        self, node_id: str, state: _NodeScanState, segment: VadSegment, vad_config: SpeechVadConfig
    ) -> SpeechUtterance:
        pin_id = None
        if state.open_pin_id is not None and state.open_pin_onset_ns == segment.start_ns:
            pin_id = state.open_pin_id
            state.open_pin_id = None
            state.open_pin_onset_ns = None
        clip_start_ns = segment.start_ns - int(round(vad_config.pre_roll_ms * NANOSECONDS_PER_MILLISECOND))
        if pin_id is None and self._tuning.pin_audio_at_onset:
            # Run opened and closed within one read: pin now (its audio is recent).
            pin_id = self._pin(node_id, clip_start_ns)
        return SpeechUtterance(
            utterance_id=uuid.uuid4().hex,
            node_id=node_id,
            sensor_ids=state.sensor_ids,
            utterance_start_ns=segment.start_ns,
            utterance_end_ns=segment.end_ns,
            clip_start_ns=clip_start_ns,
            clip_end_ns=segment.end_ns + int(round(vad_config.post_roll_ms * NANOSECONDS_PER_MILLISECOND)),
            peak_speech_probability=segment.peak_speech_probability,
            buffer_pin_id=pin_id,
        )

    def _track_onset_pin(self, node_id: str, state: _NodeScanState, vad_config: SpeechVadConfig) -> None:
        open_onset_ns = self._segmenter.open_segment_start_ns(node_id)
        if state.open_pin_id is not None and state.open_pin_onset_ns != open_onset_ns:
            # The pinned run was discarded (too short) or cut by a stream restart without emitting.
            state.counters.pins_released_discarded_run += 1
            self._release_open_pin(state)
        if open_onset_ns is not None and state.open_pin_id is None and self._tuning.pin_audio_at_onset:
            pre_roll_ns = int(round(vad_config.pre_roll_ms * NANOSECONDS_PER_MILLISECOND))
            state.open_pin_id = self._pin(node_id, open_onset_ns - pre_roll_ns)
            state.open_pin_onset_ns = open_onset_ns

    def _pin(self, node_id: str, start_ns: int) -> str:
        pin_id = f"{SPEECH_VAD_PIN_PREFIX}:{node_id}:{uuid.uuid4().hex}"
        self._buffer.pin(pin_id, start_ns)
        return pin_id

    def _release_open_pin(self, state: _NodeScanState) -> None:
        if state.open_pin_id is not None:
            self._buffer.unpin(state.open_pin_id)
        state.open_pin_id = None
        state.open_pin_onset_ns = None

    async def _emit_utterances_with_post_roll_read(self, state: _NodeScanState, read_end_ns: int) -> None:
        ready = [utterance for utterance in state.waiting_for_post_roll if utterance.clip_end_ns <= read_end_ns]
        state.waiting_for_post_roll = [utterance for utterance in state.waiting_for_post_roll if utterance.clip_end_ns > read_end_ns]
        for utterance in ready:
            try:
                await self._sink(utterance)
            except Exception:  # noqa: BLE001 - consumer failure must not stop scanning
                state.counters.sink_errors += 1
                logger.exception("speech utterance sink failed for node %s", utterance.node_id)
                if utterance.buffer_pin_id is not None:
                    self._buffer.unpin(utterance.buffer_pin_id)
                continue
            state.counters.utterances_emitted += 1

    async def _flush_pins_if_node_stalled(self, node_id: str, state: _NodeScanState) -> None:
        if state.open_pin_id is None and not state.waiting_for_post_roll:
            return
        if state.last_audio_progress_monotonic is None:
            return
        if time.monotonic() - state.last_audio_progress_monotonic < self._tuning.stalled_node_pin_release_seconds:
            return
        state.counters.stalled_node_flushes += 1
        logger.info("speech VAD: node %s audio stalled; flushing its pinned utterances", node_id)
        # The open run cannot be closed without audio; drop it (counted) rather than hold its pin.
        self._segmenter.reset(node_id)
        self._release_open_pin(state)
        # Post-roll will never arrive: emit with the audio the buffer has (the sink owns the pins).
        if state.waiting_for_post_roll:
            latest_clip_end_ns = max(utterance.clip_end_ns for utterance in state.waiting_for_post_roll)
            await self._emit_utterances_with_post_roll_read(state, latest_clip_end_ns)

    def _forget_node(self, node_id: str) -> None:
        state = self._nodes.pop(node_id, None)
        self._segmenter.reset(node_id)
        if state is None:
            return
        self._release_open_pin(state)
        for utterance in state.waiting_for_post_roll:
            if utterance.buffer_pin_id is not None:
                self._buffer.unpin(utterance.buffer_pin_id)

    # ------------------------------------------------------------------ #
    # Status
    # ------------------------------------------------------------------ #
    def status(self) -> dict[str, object]:
        return {
            "running": self._task is not None and not self._task.done(),
            "model": dict(self._model_description),
            "tick_errors": self._tick_errors,
            "tick_overruns": self._tick_overruns,
            "node_list_errors": self._node_list_errors,
            "segmenter": self._segmenter.counters.as_dict(),
            "nodes": {
                node_id: {"vad_sensor_id": state.vad_sensor_id, "cursor_ns": state.cursor_ns, **state.counters.as_dict()}
                for node_id, state in self._nodes.items()
            },
        }


async def create_speech_segment_scanner(
    *,
    buffer,
    node_sensor_ids_provider: NodeSensorIdsProvider,
    vad_config_provider: VadConfigProvider,
    sink: UtteranceSink,
    tuning: SpeechSegmentScannerTuning | None = None,
) -> SpeechSegmentScanner:
    """Resolve and load the Silero model in a worker thread, then build the scanner.

    Raises :class:`~minimappr.classifiers.silero_vad.SileroVadModelUnavailableError`
    when no model file exists at any lookup tier (no VAD-less fallback).
    """
    from minimappr.classifiers.silero_vad import SileroVadModel, resolve_silero_vad_model_path

    vad_config = vad_config_provider()
    resolved = resolve_silero_vad_model_path(vad_config.model_path)
    model = await asyncio.to_thread(SileroVadModel, resolved.path)
    segmenter = SileroSpeechVadSegmenter(model, SpeechVadThresholds.from_vad_config(vad_config))
    return SpeechSegmentScanner(
        buffer=buffer,
        segmenter=segmenter,
        node_sensor_ids_provider=node_sensor_ids_provider,
        vad_config_provider=vad_config_provider,
        sink=sink,
        tuning=tuning,
        model_description={"path": str(resolved.path), "lookup_tier": resolved.lookup_tier},
    )
