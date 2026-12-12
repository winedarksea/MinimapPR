"""Parse a sidecar manifest's ``audio_coverage`` block into ``AudioCoverageStats``.

A per-channel block reports the worst channel (largest missing ratio, then
longest gap): the solve is only as complete as its gappiest input.
"""

from __future__ import annotations

from typing import Any

from minimappr.core.audio_buffer import AudioCoverageStats


def load_audio_coverage_stats(payload: Any) -> AudioCoverageStats | None:
    if not isinstance(payload, dict):
        return None
    per_channel = payload.get("per_channel")
    if isinstance(per_channel, list):
        stats = [
            audio_coverage_stats_from_mapping(item)
            for item in per_channel
            if isinstance(item, dict)
        ]
        stats = [item for item in stats if item is not None]
        if stats:
            return max(stats, key=lambda item: (item.missing_ratio, item.max_gap_seconds))
    return audio_coverage_stats_from_mapping(payload)


def audio_coverage_stats_from_mapping(payload: dict[str, Any]) -> AudioCoverageStats | None:
    try:
        sample_count = int(payload.get("sample_count") or 0)
        covered_samples = int(payload.get("covered_samples") or 0)
        missing_samples = int(payload.get("missing_samples") or 0)
        coverage_ratio = float(payload.get("coverage_ratio") or 0.0)
        missing_ratio = float(payload.get("missing_ratio") or 0.0)
        max_gap_samples = int(payload.get("max_gap_samples") or 0)
        max_gap_seconds = float(payload.get("max_gap_seconds") or 0.0)
    except (TypeError, ValueError):
        return None
    return AudioCoverageStats(
        sample_count=sample_count,
        covered_samples=covered_samples,
        missing_samples=missing_samples,
        coverage_ratio=coverage_ratio,
        missing_ratio=missing_ratio,
        max_gap_samples=max_gap_samples,
        max_gap_seconds=max_gap_seconds,
        warning=bool(payload.get("warning")),
        degraded=bool(payload.get("degraded")),
    )
