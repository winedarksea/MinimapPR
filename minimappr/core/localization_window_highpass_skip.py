"""Which localization windows already carry the band-floor high-pass from ingest.

The localization preprocessor high-passes every window at
``localization_band_min_hz``. When the Python ingest chain that wrote a node's
buffered audio already high-passes at or above that floor (same or higher
order), the window pass is redundant work on the hot path. The skip is decided
per node from the chain ingest actually applied, never from settings alone: a
per-node override can disable the ingest high-pass, and audio ingested by the
Rust sidecar has no Python chain at all (both keep the window pass). A window
that may hold audio from before the chain was (re)built keeps the pass too.
"""

from __future__ import annotations

from collections.abc import Mapping

from minimappr.audio_processing.chain import AudioProcessingChain, NodePreprocessorFactory
from minimappr.audio_processing.stages import BandpassFilterStage, HighpassFilterStage
from minimappr.core.audio_buffer import MultiSensorBuffer


def node_id_from_sensor_id(sensor_id: str) -> str:
    # Sensor ids are "<node_id>:ch<index>"; a bare id is a single-channel node.
    parsed_node_id, separator, _channel = sensor_id.rpartition(":ch")
    return parsed_node_id if separator else sensor_id


def chain_highpass_floor_hz(chain: AudioProcessingChain, *, min_order: int) -> float:
    """Highest high-pass corner in ``chain`` of at least ``min_order``; 0 if none."""
    floor_hz = 0.0
    for stage in chain.stages:
        if isinstance(stage, HighpassFilterStage) and stage.order >= min_order:
            floor_hz = max(floor_hz, float(stage.cutoff_hz))
        elif isinstance(stage, BandpassFilterStage) and stage.order >= min_order:
            floor_hz = max(floor_hz, float(stage.low_hz))
    return floor_hz


def sole_window_highpass_order(window_preprocessor: AudioProcessingChain) -> int | None:
    """Order of the window chain's high-pass when that is its only stage.

    Skipping is all-or-nothing per window, so a chain with any other stage is
    never skipped (returns None).
    """
    stages = window_preprocessor.stages
    if len(stages) == 1 and isinstance(stages[0], HighpassFilterStage):
        return int(stages[0].order)
    return None


class IngestChainEpochs:
    """Buffer-time horizon after which each node's current ingest chain is in force.

    The factory records no build time (``chain.py`` is not ours to change), so a
    chain's horizon is taken when this tracker first sees it: the newest sample
    already buffered for the node at that moment. All audio filtered by an
    earlier chain was buffered before the rebuild, so it lies at or before the
    horizon; a window starting after it holds only current-chain audio. A
    replaced chain (override change) is a new object and gets a new horizon.
    """

    __slots__ = ("_chain_and_horizon_by_node",)

    def __init__(self) -> None:
        self._chain_and_horizon_by_node: dict[str, tuple[AudioProcessingChain, int]] = {}

    def horizon_ns(self, node_id: str, chain: AudioProcessingChain) -> int | None:
        recorded = self._chain_and_horizon_by_node.get(node_id)
        if recorded is None or recorded[0] is not chain:
            return None
        return recorded[1]

    def record(self, node_id: str, chain: AudioProcessingChain, horizon_ns: int) -> None:
        self._chain_and_horizon_by_node[node_id] = (chain, horizon_ns)


async def ingest_highpassed_node_ids(
    preprocessor_factory: NodePreprocessorFactory,
    chain_epochs: IngestChainEpochs,
    buffer: MultiSensorBuffer,
    sensor_ids_by_node: Mapping[str, list[str]],
    *,
    window_start_ns: int,
    band_min_hz: float,
    window_highpass_order: int,
) -> set[str]:
    """Nodes whose ingest chain high-passes at >= ``band_min_hz`` and already
    filtered every sample of a window starting at ``window_start_ns``."""
    # The factory exposes no public read-only accessor; for_node() would rebuild
    # (and reset) a chain whose signature changed, disturbing ingest filter state.
    live_chains: Mapping[str, AudioProcessingChain] = preprocessor_factory._chain_cache
    covered: set[str] = set()
    for node_id, sensor_ids in sensor_ids_by_node.items():
        chain = live_chains.get(node_id)
        if chain is None or chain_highpass_floor_hz(chain, min_order=window_highpass_order) < band_min_hz:
            continue
        horizon_ns = chain_epochs.horizon_ns(node_id, chain)
        if horizon_ns is None:
            buffered_end_times_ns = [
                end_ns for end_ns in [await buffer.sensor_end_time_ns(sid) for sid in sensor_ids] if end_ns is not None
            ]
            if not buffered_end_times_ns:
                continue  # nothing buffered yet: take the horizon on a later window
            horizon_ns = max(buffered_end_times_ns)
            chain_epochs.record(node_id, chain, horizon_ns)
        if window_start_ns > horizon_ns:
            covered.add(node_id)
    return covered
