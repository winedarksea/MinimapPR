"""How many sibling clusters of one onset analysis window are reported, and
their report windows (use-case plan 1G).

Replaces, for onset-SRP products with per-event clips, the pre-render cap of
3 localized emissions per (node, 30 s report window)
(`report_window_localized_emission_cap`). That cap assumed one trigger yields
near-duplicate candidates; an onset window's siblings are distinct birds (the
stage's consumed-onset memory stops re-surfacing), so the cap skipped real
birds and onset products were exempted from it with no bound at all. The bound
here is per analysis window instead: the strongest siblings are classified,
accepted clusters before persistence-promoted tentative ones.

Report windows: a sibling with an event clip reports over that clip's own
bounds instead of the floor-aligned `reporting_window_seconds` bucket. In the
30 s bucket two same-species birds heard loudest by one node in one window
collapsed into one detection (`report_window_duplicate`); per-clip windows
keep them apart and time-bind each label to its call. Survey-clip products keep
the bucket.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

# Feature key carrying a product's report window; read back with
# `sibling_report_window_bounds_from_features`.
SIBLING_REPORT_WINDOW_FEATURE_KEY = "sibling_report_window"
SILENT_DROP_REASON_SIBLING_REPORT_CAP = "onset_sibling_report_cap"
# Settings `onset_sibling_report_max_per_analysis_window` default (see the config below).
DEFAULT_MAX_REPORTED_SIBLINGS_PER_ANALYSIS_WINDOW = 6


@dataclass(frozen=True, slots=True)
class ReportWindowSiblingClusterPolicyConfig:
    # Each reported sibling costs one classifier call. 6 = the default
    # `onset_cluster_max_count` (4) plus room for two band-distinct promoted
    # tentatives, so with defaults no accepted cluster is ever withheld; it
    # bounds the classifier lane in a dense chorus when the cluster count is raised.
    max_reported_siblings_per_analysis_window: int = DEFAULT_MAX_REPORTED_SIBLINGS_PER_ANALYSIS_WINDOW

    def __post_init__(self) -> None:
        if self.max_reported_siblings_per_analysis_window < 1:
            raise ValueError("max_reported_siblings_per_analysis_window must be >= 1")


@dataclass(frozen=True, slots=True)
class SiblingClusterCandidate:
    window_cluster_index: int
    # Persistence-held single-array cluster promoted by attribution (weaker evidence).
    promoted_tentative: bool
    confidence: float


@dataclass(frozen=True, slots=True)
class SiblingClusterReportSelection:
    # Both in ascending window-cluster index order.
    reported_window_cluster_indices: tuple[int, ...]
    withheld_window_cluster_indices: tuple[int, ...]


def select_reported_sibling_clusters(
    candidates: Sequence[SiblingClusterCandidate], config: ReportWindowSiblingClusterPolicyConfig
) -> SiblingClusterReportSelection:
    ranked = sorted(
        candidates,
        key=lambda candidate: (candidate.promoted_tentative, -candidate.confidence, candidate.window_cluster_index),
    )
    limit = config.max_reported_siblings_per_analysis_window
    reported = sorted(candidate.window_cluster_index for candidate in ranked[:limit])
    withheld = sorted(candidate.window_cluster_index for candidate in ranked[limit:])
    return SiblingClusterReportSelection(tuple(reported), tuple(withheld))


@dataclass(frozen=True, slots=True)
class SiblingClusterReportWindow:
    start_ns: int
    end_ns: int

    def __post_init__(self) -> None:
        if self.end_ns <= self.start_ns:
            raise ValueError(f"report window must end after it starts ({self.start_ns}..{self.end_ns})")

    def as_feature(self) -> dict[str, int]:
        return {"start_ns": self.start_ns, "end_ns": self.end_ns}


def sibling_report_window_for_event_clip(clip_start_ns: int, clip_end_ns: int) -> SiblingClusterReportWindow:
    return SiblingClusterReportWindow(start_ns=clip_start_ns, end_ns=clip_end_ns)


def sibling_report_window_bounds_from_features(features: Mapping[str, Any]) -> tuple[int, int] | None:
    """`(start_ns, end_ns)` for the reporting policy, or None = use the report bucket."""
    window = features.get(SIBLING_REPORT_WINDOW_FEATURE_KEY)
    if window is None:
        return None
    return int(window["start_ns"]), int(window["end_ns"])
