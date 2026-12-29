"""Filters a bundle's audio already went through, so a replay does not apply them again.

A capture records the ingest filter chain of each node
(``audio_processing.stages``) and stores the audio after it. Replaying that WAV
through the default chain would filter it twice. A bundle that does not say what
was applied (older ones, ``stages: null``) is replayed through the replaying
server's own chain, as before.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from minimappr.audio_processing.chain import (
    AudioProcessingChain,
    NodePreprocessorFactory,
    build_chain_from_rust_stages,
)
from minimappr.config import LocalizationConfig, Settings
from minimappr.core.captured_node_report import CaptureIngestPath
from minimappr.models import NodeSpec

# An empty stage list can mean "back to the default chain", so say it explicitly.
UNFILTERED_NODE_AUDIO_OVERRIDE: dict[str, Any] = {"stages": [{"type": "passthrough"}]}


def recorded_audio_processing_by_node_id(nodes: Iterable[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    """``audio_processing`` of every node whose applied filters are known (``[]`` = none)."""
    return {
        node["node_id"]: processing
        for node in nodes
        if (processing := node.get("audio_processing")) and processing.get("stages") is not None
    }


def node_audio_overrides_for_recorded_audio(nodes: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """``Settings.node_audio_overrides`` entries that switch ingest filtering off for those nodes."""
    return {node_id: UNFILTERED_NODE_AUDIO_OVERRIDE for node_id in recorded_audio_processing_by_node_id(nodes)}


class _AlreadyAppliedChain(AudioProcessingChain):
    """Stages the audio carries: readable like a live chain's, but not run again."""

    def process(self, samples, sample_rate_hz, *, node_id=None, channel_idx=0):
        del sample_rate_hz, node_id, channel_idx
        return samples


class RecordedAudioPreprocessorFactory(NodePreprocessorFactory):
    """Live factory, except that recorded nodes keep their audio as captured.

    Their stages stay visible: the received level subtracts the recorded gain,
    and a window that ingest already high-passed is not high-passed again.
    """

    def __init__(self, settings: Settings | LocalizationConfig, nodes: Iterable[Mapping[str, Any]]) -> None:
        super().__init__(settings)
        self._recorded_by_node_id = recorded_audio_processing_by_node_id(nodes)

    def _effective_stage_specs(self, node_id: str, node_config: dict[str, Any]) -> list[dict[str, Any]]:
        recorded = self._recorded_by_node_id.get(node_id)
        if recorded is None:
            return super()._effective_stage_specs(node_id, node_config)
        return [dict(stage) for stage in recorded["stages"]]

    def _build(self, node: NodeSpec) -> AudioProcessingChain:
        recorded = self._recorded_by_node_id.get(node.id)
        if recorded is None:
            return super()._build(node)
        # Live solves high-pass the windows of sidecar audio in any case
        # (core/localization_window_highpass_skip.py), so its stages stay hidden.
        applied_by_python = recorded.get("ingest_path") == CaptureIngestPath.PYTHON.value
        return _AlreadyAppliedChain(
            build_chain_from_rust_stages([dict(stage) for stage in recorded["stages"]]).stages
            if applied_by_python
            else []
        )
