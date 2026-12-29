"""What a node said about itself while a capture session ran, as it said it.

The stored node row holds the filtered position, overwrites its metadata on
JSON heartbeats and lags the frames, so a capture keeps the report that came
with its own audio, plus the filters already applied to that audio.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any

from minimappr.core.reported_position_fix import POSITION_FIX_METADATA_KEY
from minimappr.models import NodeSpec


class CaptureIngestPath(StrEnum):
    PYTHON = "python"
    RUST_SIDECAR = "rust_sidecar"


@dataclass(frozen=True, slots=True)
class AppliedAudioProcessing:
    """Done to the audio before it was captured; None = the ingest path did not say."""

    ingest_path: CaptureIngestPath
    # Ordered stages in the ``NodeAudioOverride.stages`` shape; () = unfiltered.
    stages: tuple[Mapping[str, Any], ...] | None
    # Channels the operator's polarity override inverted.
    inverted_channel_indices: tuple[int, ...] | None


@dataclass(frozen=True, slots=True)
class CapturedNodeReport:
    # As reported: raw position, raw offsets, before any operator override.
    node: NodeSpec
    audio_processing: AppliedAudioProcessing
    # The last position-fix section seen: not every upload has to carry one.
    position_fix_section: Mapping[str, Any] | None = None
    audio_processing_changed: bool = False

    @classmethod
    def from_upload(
        cls,
        node: NodeSpec,
        *,
        ingest_path: CaptureIngestPath,
        stages: Sequence[Mapping[str, Any]] | None,
        inverted_channel_indices: Sequence[int] | None,
    ) -> CapturedNodeReport:
        section = node.metadata.get(POSITION_FIX_METADATA_KEY)
        return cls(
            node=node,
            audio_processing=AppliedAudioProcessing(
                ingest_path=ingest_path,
                stages=None if stages is None else tuple(stages),
                inverted_channel_indices=None if inverted_channel_indices is None else tuple(inverted_channel_indices),
            ),
            position_fix_section=section if isinstance(section, Mapping) else None,
        )

    def following(self, previous: CapturedNodeReport | None) -> CapturedNodeReport:
        """This report as the session's latest, keeping what only ``previous`` knows."""
        if previous is None:
            return self
        return replace(
            self,
            position_fix_section=self.position_fix_section or previous.position_fix_section,
            audio_processing_changed=previous.audio_processing_changed
            or previous.audio_processing != self.audio_processing,
        )
