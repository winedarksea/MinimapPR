"""Findings for audio the capture itself says it lost (``node_audio_loss_record.py``)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from minimappr.calibration.bundle_validation_findings import BundleFindingCode as Code
from minimappr.calibration.bundle_validation_findings import BundleValidationFinding as Finding


def _nonzero_losses(entry: Mapping[str, Any]) -> dict[str, Any]:
    losses = entry.get("audio_losses")
    return {name: count for name, count in losses.items() if count} if isinstance(losses, Mapping) else {}


def check_node_audio_losses(node: Mapping[str, Any]) -> list[Finding]:
    losses = _nonzero_losses(node)
    if not losses:
        return []
    listed = ", ".join(f"{name} {count}" for name, count in losses.items())
    return [
        Finding(
            Code.NODE_AUDIO_LOST,
            f"the capture lost part of this node's audio ({listed}); the rest is in the bundle",
            node_id=str(node.get("node_id")),
            details=losses,
        )
    ]


def check_nodes_without_audio(manifest: Mapping[str, Any]) -> list[Finding]:
    entries = manifest.get("nodes_without_audio")
    if not isinstance(entries, list):
        return []
    return [
        Finding(
            Code.NODE_WITHOUT_AUDIO,
            f"selected for the capture but has no audio in the bundle: {entry.get('reason')}",
            node_id=str(entry.get("node_id")),
            details={"reason": entry.get("reason"), **_nonzero_losses(entry)},
        )
        for entry in entries
        if isinstance(entry, Mapping)
    ]
