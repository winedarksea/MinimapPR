"""Which localization windows already carry the band-floor high-pass from ingest.

The localization preprocessor high-passes every window at
``localization_band_min_hz``. When the Python ingest chain that wrote a node's
buffered audio already high-passes at or above that floor (same or higher
order), the window pass is redundant work on the hot path. The skip is decided
per node from the chain ingest actually applied, never from settings alone: a
per-node override can disable the ingest high-pass, and audio ingested by the
Rust sidecar has no Python chain at all (both keep the window pass).
"""

from __future__ import annotations

from collections.abc import Mapping

from minimappr.audio_processing.chain import AudioProcessingChain, NodePreprocessorFactory
from minimappr.audio_processing.stages import BandpassFilterStage, HighpassFilterStage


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


def ingest_highpassed_node_ids(
    preprocessor_factory: NodePreprocessorFactory,
    node_ids: set[str],
    *,
    band_min_hz: float,
    window_highpass_order: int,
) -> set[str]:
    """Nodes whose live ingest chain already high-passes at >= ``band_min_hz``."""
    # The factory exposes no public read-only accessor; for_node() would rebuild
    # (and reset) a chain whose signature changed, disturbing ingest filter state.
    live_chains: Mapping[str, AudioProcessingChain] = preprocessor_factory._chain_cache
    covered: set[str] = set()
    for node_id in node_ids:
        chain = live_chains.get(node_id)
        if chain is None:
            continue
        if chain_highpass_floor_hz(chain, min_order=window_highpass_order) >= band_min_hz:
            covered.add(node_id)
    return covered
