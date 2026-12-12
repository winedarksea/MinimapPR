"""Hot-path work moved off the event loop keeps its outputs (unit A4)."""

from __future__ import annotations

import asyncio
import threading
import types
from dataclasses import replace

import numpy as np
import pytest
from scipy.signal import butter, sosfilt, sosfilt_zi

from minimappr.api import spool_consumer
from minimappr.api.spool_consumer import _read_and_decode_ingest_payload
from minimappr.audio_processing.chain import (
    AudioProcessingChain,
    NodePreprocessorFactory,
    create_localization_preprocessor,
)
from minimappr.audio_processing.stages import BandpassFilterStage, HighpassFilterStage, LowpassFilterStage
from minimappr.config import Settings
from minimappr.core.audio_buffer import MultiSensorBuffer, _bucketed_rms_history
from minimappr.core.fusion_node import FusionNode
from minimappr.core.localization_window_highpass_skip import (
    IngestChainEpochs,
    chain_highpass_floor_hz,
    ingest_highpassed_node_ids,
    node_id_from_sensor_id,
    sole_window_highpass_order,
)
from minimappr.models import NodeSpec, NodeType

SAMPLE_RATE_HZ = 16_000


def _noise(seed: int, size: int = 4096) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(size).astype(np.float32)


# --- cached filter design ----------------------------------------------------


def test_cached_highpass_window_matches_a_fresh_design() -> None:
    samples = _noise(1)
    sos = butter(4, 50.0, btype="highpass", fs=SAMPLE_RATE_HZ, output="sos")
    samples64 = samples.astype(np.float64)
    expected = sosfilt(sos, samples64, zi=sosfilt_zi(sos) * samples64[0])[0].astype(np.float32)
    stage = HighpassFilterStage(cutoff_hz=50.0)
    for _ in range(3):  # second and third calls hit the cache
        np.testing.assert_array_equal(stage.process_window(samples, SAMPLE_RATE_HZ), expected)


def test_cached_streaming_filters_match_fresh_designs() -> None:
    samples = _noise(2)
    lowpass = butter(4, 3000.0, btype="lowpass", fs=SAMPLE_RATE_HZ, output="sos")
    highpass = butter(4, 100.0, btype="highpass", fs=SAMPLE_RATE_HZ, output="sos")
    bandpass = np.vstack((highpass, lowpass))
    for stage, sos in (
        (LowpassFilterStage(cutoff_hz=3000.0), lowpass),
        (BandpassFilterStage(low_hz=100.0, high_hz=3000.0), bandpass),
    ):
        expected = sosfilt(sos, samples.astype(np.float64), zi=np.zeros((sos.shape[0], 2)))[0].astype(np.float32)
        HighpassFilterStage(cutoff_hz=100.0).process(samples, SAMPLE_RATE_HZ)  # warm the shared cache
        np.testing.assert_array_equal(stage.process(samples, SAMPLE_RATE_HZ), expected)


def test_a_caller_cannot_corrupt_the_cached_design() -> None:
    stage = HighpassFilterStage(cutoff_hz=75.0)
    design = stage._design_sos(SAMPLE_RATE_HZ)
    design[:] = 0.0
    np.testing.assert_array_equal(
        stage._design_sos(SAMPLE_RATE_HZ), butter(4, 75.0, btype="highpass", fs=SAMPLE_RATE_HZ, output="sos")
    )


# --- localization-window high-pass skip --------------------------------------


def test_chain_highpass_floor_reads_highpass_and_bandpass_corners() -> None:
    chain = AudioProcessingChain([HighpassFilterStage(cutoff_hz=40.0), BandpassFilterStage(low_hz=60.0)])
    assert chain_highpass_floor_hz(chain, min_order=4) == 60.0
    assert chain_highpass_floor_hz(chain, min_order=6) == 0.0
    assert chain_highpass_floor_hz(AudioProcessingChain([LowpassFilterStage(cutoff_hz=900.0)]), min_order=4) == 0.0


def test_only_a_sole_highpass_window_chain_is_skippable() -> None:
    assert sole_window_highpass_order(AudioProcessingChain([HighpassFilterStage(cutoff_hz=50.0)])) == 4
    two_stage = AudioProcessingChain([HighpassFilterStage(cutoff_hz=50.0), LowpassFilterStage(cutoff_hz=900.0)])
    assert sole_window_highpass_order(two_stage) is None


def test_node_id_from_sensor_id() -> None:
    assert node_id_from_sensor_id("tetra-1:ch3") == "tetra-1"
    assert node_id_from_sensor_id("mono-node") == "mono-node"


def _factory_with_live_chains(*, override_node_highpass_hz: float) -> NodePreprocessorFactory:
    settings = Settings(audio_highpass_hz=50.0, preprocess_enabled=True)
    factory = NodePreprocessorFactory(settings)
    factory.set_node_override("override-node", {"hp_hz": override_node_highpass_hz})
    for node_id in ("default-node", "override-node"):
        factory.for_node(NodeSpec(id=node_id, node_type=NodeType.SIRITH_TETRA, position_m=(0.0, 0.0, 0.0)))
    return factory


NODE_IDS = ("default-node", "override-node", "rust-ingested-node")
SECOND_NS = 1_000_000_000


async def _buffer_with_one_second_per_node(start_ns: int) -> MultiSensorBuffer:
    buffer = MultiSensorBuffer(max_duration_seconds=30.0)
    for index, node_id in enumerate(NODE_IDS):
        await buffer.append(f"{node_id}:ch0", SAMPLE_RATE_HZ, start_ns, _noise(10 + index, size=SAMPLE_RATE_HZ))
    return buffer


def _covered(factory, epochs, buffer, window_start_ns: int) -> set[str]:
    return asyncio.run(
        ingest_highpassed_node_ids(
            factory,
            epochs,
            buffer,
            {node_id: [f"{node_id}:ch0"] for node_id in NODE_IDS},
            window_start_ns=window_start_ns,
            band_min_hz=50.0,
            window_highpass_order=4,
        )
    )


def test_only_nodes_whose_live_ingest_chain_covers_the_floor_are_skipped() -> None:
    factory = _factory_with_live_chains(override_node_highpass_hz=20.0)
    buffer = asyncio.run(_buffer_with_one_second_per_node(10 * SECOND_NS))
    epochs = IngestChainEpochs()
    # The override lowers its ingest corner below the floor; the Rust-ingested
    # node has no Python chain at all. Both keep the window pass.
    assert _covered(factory, epochs, buffer, window_start_ns=20 * SECOND_NS) == {"default-node"}


def test_a_window_holding_audio_from_before_the_chain_was_seen_keeps_the_highpass() -> None:
    factory = _factory_with_live_chains(override_node_highpass_hz=20.0)
    buffer = asyncio.run(_buffer_with_one_second_per_node(10 * SECOND_NS))
    epochs = IngestChainEpochs()
    # Buffered audio ends at 11 s, so the chain's horizon is 11 s.
    assert _covered(factory, epochs, buffer, window_start_ns=10 * SECOND_NS + SECOND_NS // 2) == set()
    assert _covered(factory, epochs, buffer, window_start_ns=11 * SECOND_NS + 1) == {"default-node"}


def test_an_override_that_turns_ingest_highpass_on_does_not_cover_older_audio() -> None:
    factory = _factory_with_live_chains(override_node_highpass_hz=20.0)
    buffer = asyncio.run(_buffer_with_one_second_per_node(10 * SECOND_NS))
    epochs = IngestChainEpochs()
    assert _covered(factory, epochs, buffer, window_start_ns=20 * SECOND_NS) == {"default-node"}

    async def append_later_audio() -> None:
        for node_id in NODE_IDS:
            await buffer.append(f"{node_id}:ch0", SAMPLE_RATE_HZ, 11 * SECOND_NS, _noise(30, size=SAMPLE_RATE_HZ))

    asyncio.run(append_later_audio())  # buffered through 12 s under the 20 Hz chain
    factory.set_node_override("override-node", {"hp_hz": 80.0})
    factory.for_node(NodeSpec(id="override-node", node_type=NodeType.SIRITH_TETRA, position_m=(0.0, 0.0, 0.0)))
    # The rebuilt chain's horizon is 12 s: a window from 11.5 s still holds 20 Hz audio.
    assert _covered(factory, epochs, buffer, window_start_ns=11 * SECOND_NS + SECOND_NS // 2) == {"default-node"}
    assert _covered(factory, epochs, buffer, window_start_ns=12 * SECOND_NS + 1) == {"default-node", "override-node"}


def _conditioning_stub(*, skip_enabled: bool, factory: NodePreprocessorFactory, buffer: MultiSensorBuffer):
    config = replace(
        Settings().localization_config(),
        localization_band_min_hz=50.0,
        localization_skip_window_highpass_when_ingest_highpassed=skip_enabled,
    )
    stub = types.SimpleNamespace(
        localization_config=config,
        localization_preprocessor=create_localization_preprocessor(config),
        preprocessor_factory=factory,
        buffer=buffer,
        _ingest_chain_epochs=IngestChainEpochs(),
    )
    stub._ingest_highpassed_localization_node_ids = types.MethodType(
        FusionNode._ingest_highpassed_localization_node_ids, stub
    )
    return stub


@pytest.mark.parametrize("skip_enabled", [False, True])
def test_condition_localization_windows_skips_only_when_flagged_and_covered(skip_enabled: bool) -> None:
    factory = _factory_with_live_chains(override_node_highpass_hz=20.0)
    buffer = asyncio.run(_buffer_with_one_second_per_node(10 * SECOND_NS))
    stub = _conditioning_stub(skip_enabled=skip_enabled, factory=factory, buffer=buffer)
    windows = {"default-node:ch0": _noise(3), "override-node:ch0": _noise(4)}
    covered = asyncio.run(stub._ingest_highpassed_localization_node_ids(sorted(windows), 20 * SECOND_NS))
    conditioned = FusionNode._condition_localization_windows(
        stub, windows, SAMPLE_RATE_HZ, ingest_highpassed_node_ids=covered
    )
    window_highpass = HighpassFilterStage(cutoff_hz=50.0)
    np.testing.assert_array_equal(
        conditioned["override-node:ch0"], window_highpass.process_window(windows["override-node:ch0"], SAMPLE_RATE_HZ)
    )
    default_expected = (
        windows["default-node:ch0"]
        if skip_enabled
        else window_highpass.process_window(windows["default-node:ch0"], SAMPLE_RATE_HZ)
    )
    np.testing.assert_array_equal(conditioned["default-node:ch0"], default_expected)


def test_skip_flag_defaults_off() -> None:
    assert Settings().localization_skip_window_highpass_when_ingest_highpassed is False
    assert Settings().localization_config().localization_skip_window_highpass_when_ingest_highpassed is False


# --- RMS history --------------------------------------------------------------


def test_rms_history_runs_off_the_loop_with_the_same_buckets() -> None:
    samples = _noise(5, size=SAMPLE_RATE_HZ)

    async def scenario() -> list[float]:
        buffer = MultiSensorBuffer(max_duration_seconds=5.0)
        await buffer.append("node:ch0", SAMPLE_RATE_HZ, 1_000_000_000, samples)
        return await buffer.get_sensor_rms_history("node:ch0", n_buckets=7)

    history = asyncio.run(scenario())
    assert history == _bucketed_rms_history(samples, 7)
    assert len(history) == 7
    assert history[0] == pytest.approx(float(np.sqrt(np.mean(np.square(samples[: SAMPLE_RATE_HZ // 7])) + 1e-12)))


# --- spool decode -------------------------------------------------------------


class _FakeClaimedItem:
    def __init__(self, endpoint: str, body: bytes) -> None:
        self.endpoint = endpoint
        self._body = body
        self.read_thread: threading.Thread | None = None

    def read_payload_bytes(self) -> bytes:
        self.read_thread = threading.current_thread()
        return self._body


def test_spool_decode_rejects_bad_store_forward_and_unknown_endpoints() -> None:
    with pytest.raises(ValueError, match="Invalid store-forward spool payload"):
        _read_and_decode_ingest_payload(_FakeClaimedItem("/api/v1/ingest/store-forward", b"{not json"))
    with pytest.raises(ValueError, match="Unsupported ingest spool endpoint"):
        _read_and_decode_ingest_payload(_FakeClaimedItem("/api/v1/ingest/other", b""))


def test_spool_payload_is_read_and_decoded_in_a_worker_thread(monkeypatch) -> None:
    decoded_in: list[threading.Thread] = []

    def fake_parse(raw: bytes):
        decoded_in.append(threading.current_thread())
        return {"raw": raw}

    monkeypatch.setattr(spool_consumer, "parse_binary_ingest_payload", fake_parse)
    delivered: list[object] = []

    class _Transport:
        async def deliver_binary(self, payload) -> None:
            delivered.append(payload)

    consumer = spool_consumer.IngestSpoolConsumer.__new__(spool_consumer.IngestSpoolConsumer)
    consumer._ingest_transport = _Transport()
    item = _FakeClaimedItem("/api/v1/ingest/binary", b"abc")

    async def scenario() -> threading.Thread:
        await consumer._deliver_item(item)
        return threading.current_thread()

    loop_thread = asyncio.run(scenario())
    assert delivered == [{"raw": b"abc"}]
    assert item.read_thread is not loop_thread
    assert decoded_in == [item.read_thread]


# --- camera discovery ---------------------------------------------------------


def test_v4l2_label_timeout_tolerates_a_process_that_already_exited(monkeypatch) -> None:
    from minimappr.core import camera_discovery

    class _ExitedProcess:
        async def communicate(self):
            await asyncio.sleep(10)

        def kill(self) -> None:
            raise ProcessLookupError

        async def wait(self) -> int:
            return 0

    async def fake_exec(*args, **kwargs):
        return _ExitedProcess()

    monkeypatch.setattr(camera_discovery.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(camera_discovery, "V4L2_LABEL_QUERY_TIMEOUT_SECONDS", 0.01)
    assert asyncio.run(camera_discovery._v4l2_device_label("/dev/video0")) is None
