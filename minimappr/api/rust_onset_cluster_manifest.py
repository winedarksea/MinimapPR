"""Sidecar onset-cluster solves (provenance v2 ``onset_cluster{...}``) and their analysis windows.

With onset clustering on, the sidecar publishes one event-only
``localization_result`` per onset cluster (``SolveAttemptKind.ONSET_CLUSTER``,
contract in ``api/rust_localization_solve_contract.py`` and
``docs/localization_solve_contract.md``). Sibling clusters of one analysis
window share ``analysis_window_id``. A later survey render covers the window's
audio but repeats none of their solve ids, so Python has to remember the
clusters to give the render's labels back to them
(``core/sidecar_onset_cluster_attribution.py``). This module only parses and
remembers; it decides nothing.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

from minimappr.api.rust_dsp_manifests import LocalizedClassifierRenderRequest
from minimappr.api.rust_event_localization_manifest import load_event_localization_request
from minimappr.api.rust_localization_solve_contract import OnsetClusterProvenance, OnsetClusterStatus


@dataclass(frozen=True, slots=True)
class OnsetClusterSolve:
    """One onset cluster's event-only solve request and its ``onset_cluster`` provenance."""

    request: LocalizedClassifierRenderRequest
    onset_cluster: OnsetClusterProvenance

    @property
    def solve_id(self) -> str:
        return self.request.localization_solve.provenance.solve_id

    @property
    def analysis_window_id(self) -> str:
        return self.onset_cluster.analysis_window_id

    @property
    def onset_time_ns(self) -> int:
        return self.onset_cluster.onset_time_ns

    @property
    def is_echo(self) -> bool:
        return self.onset_cluster.status is OnsetClusterStatus.ECHO

    @property
    def classifying_node_id(self) -> str:
        """The node whose audio labels this cluster: its loudest node, as on the
        Python direct path (``ClusterAttributionContext.classifying_node_id``),
        else the solve's reporter."""
        return self.onset_cluster.loudest_node_id or self.request.localization_solve.provenance.reporting_node_id


def onset_cluster_solve_from_request(request: LocalizedClassifierRenderRequest) -> OnsetClusterSolve | None:
    """``None`` unless the request's solve carries provenance v2 ``onset_cluster``."""
    solve = request.localization_solve
    if solve is None or solve.provenance.onset_cluster is None:
        return None
    return OnsetClusterSolve(request=request, onset_cluster=solve.provenance.onset_cluster)


def load_onset_cluster_solve(manifest_payload: dict[str, Any]) -> OnsetClusterSolve | None:
    """The onset-cluster solve of an event-only ``localization_result`` manifest, or ``None``."""
    request = load_event_localization_request(manifest_payload)
    return None if request is None else onset_cluster_solve_from_request(request)


@dataclass(slots=True)
class OnsetClusterAnalysisWindow:
    analysis_window_id: str
    start_ns: int
    end_ns: int
    sibling_cluster_count: int
    clusters_by_index: dict[int, OnsetClusterSolve] = field(default_factory=dict)

    @property
    def is_complete(self) -> bool:
        return len(self.clusters_by_index) >= self.sibling_cluster_count


class OnsetClusterWindowRegistry:
    """Recent onset-cluster solves grouped by analysis window (bounded, oldest window evicted)."""

    def __init__(self, max_windows: int) -> None:
        if max_windows < 1:
            raise ValueError("OnsetClusterWindowRegistry needs max_windows >= 1")
        self._max_windows = int(max_windows)
        self._windows: OrderedDict[str, OnsetClusterAnalysisWindow] = OrderedDict()

    def __len__(self) -> int:
        return len(self._windows)

    def record(self, cluster: OnsetClusterSolve) -> OnsetClusterAnalysisWindow:
        provenance = cluster.onset_cluster
        window = self._windows.get(cluster.analysis_window_id)
        if window is None:
            window = OnsetClusterAnalysisWindow(
                analysis_window_id=cluster.analysis_window_id,
                start_ns=provenance.analysis_window_start_ns,
                end_ns=provenance.analysis_window_end_ns,
                sibling_cluster_count=provenance.sibling_cluster_count,
            )
            self._windows[cluster.analysis_window_id] = window
            while len(self._windows) > self._max_windows:
                self._windows.popitem(last=False)
        window.clusters_by_index[provenance.cluster_index] = cluster
        return window

    def window(self, analysis_window_id: str) -> OnsetClusterAnalysisWindow | None:
        return self._windows.get(analysis_window_id)

    def clusters_with_onset_in(
        self, start_ns: int, end_ns: int, *, classifying_node_id: str | None = None
    ) -> list[OnsetClusterSolve]:
        """Non-echo clusters whose onset lies in ``[start_ns, end_ns]``, by onset time.

        ``classifying_node_id`` keeps only clusters that node labels, so each
        node's render claims only its own clusters (no duplicate per render).
        """
        clusters = [
            cluster
            for window in self._windows.values()
            if window.end_ns >= start_ns and window.start_ns <= end_ns
            for cluster in window.clusters_by_index.values()
            if not cluster.is_echo
            and start_ns <= cluster.onset_time_ns <= end_ns
            and (classifying_node_id is None or cluster.classifying_node_id == classifying_node_id)
        ]
        return sorted(clusters, key=lambda cluster: (cluster.onset_time_ns, cluster.onset_cluster.cluster_index))
