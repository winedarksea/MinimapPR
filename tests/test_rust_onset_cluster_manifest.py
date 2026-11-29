"""Sidecar onset-cluster solves and their analysis windows (api/rust_onset_cluster_manifest.py)."""

from __future__ import annotations

import pytest

from minimappr.api.rust_onset_cluster_manifest import (
    OnsetClusterWindowRegistry,
    load_onset_cluster_solve,
)
from tests.localization_solve_manifest_fixtures import POINT_NODE_ID
from tests.onset_cluster_manifest_fixtures import (
    ANALYSIS_WINDOW_ID,
    clip_time_ns,
    onset_cluster_event_manifest,
    onset_cluster_provenance,
    survey_render_manifest,
)

FRAME_ID = "site-frame"
SOURCE_M = (40.0, 30.0, 5.0)


def _cluster(solve_id: str, index: int, onset_s: float, **provenance_kwargs):
    manifest = onset_cluster_event_manifest(
        frame_id=FRAME_ID,
        source_position_m=SOURCE_M,
        solve_id=solve_id,
        onset_cluster=onset_cluster_provenance(cluster_index=index, onset_offset_seconds=onset_s, **provenance_kwargs),
    )
    cluster = load_onset_cluster_solve(manifest)
    assert cluster is not None
    return cluster


def test_event_manifest_with_onset_cluster_provenance_parses() -> None:
    cluster = _cluster("solve-a", 1, 2.0)
    assert cluster.solve_id == "solve-a"
    assert cluster.analysis_window_id == ANALYSIS_WINDOW_ID
    assert cluster.onset_time_ns == clip_time_ns(2.0)
    assert cluster.request.event_time_ns == clip_time_ns(2.0)
    assert cluster.classifying_node_id == "planar-a"
    assert not cluster.is_echo


def test_classifying_node_falls_back_to_the_reporter_without_a_loudest_node() -> None:
    assert _cluster("solve-a", 0, 1.0, loudest_node_id=None).classifying_node_id == "planar-a"


def test_a_solve_without_onset_cluster_provenance_is_not_an_onset_cluster() -> None:
    render = survey_render_manifest(frame_id=FRAME_ID, source_position_m=SOURCE_M, label="robin", confidence=0.5)
    render.pop("classifier_render")
    assert load_onset_cluster_solve(render) is None


def test_registry_groups_siblings_and_filters_by_time_node_and_echo() -> None:
    registry = OnsetClusterWindowRegistry(max_windows=4)
    first = registry.record(_cluster("solve-a", 0, 1.0))
    assert not first.is_complete
    window = registry.record(_cluster("solve-b", 1, 4.0, loudest_node_id=POINT_NODE_ID))
    assert window is first and window.is_complete
    registry.record(_cluster("solve-e", 2, 2.0, status="echo", sibling_cluster_count=3))

    in_clip = registry.clusters_with_onset_in(clip_time_ns(0.0), clip_time_ns(6.0))
    assert [c.solve_id for c in in_clip] == ["solve-a", "solve-b"]
    planar_only = registry.clusters_with_onset_in(clip_time_ns(0.0), clip_time_ns(6.0), classifying_node_id="planar-a")
    assert [c.solve_id for c in planar_only] == ["solve-a"]
    assert registry.clusters_with_onset_in(clip_time_ns(1.5), clip_time_ns(3.0)) == []


def test_registry_evicts_the_oldest_window() -> None:
    registry = OnsetClusterWindowRegistry(max_windows=1)
    registry.record(_cluster("solve-a", 0, 1.0, analysis_window_id="w1"))
    registry.record(_cluster("solve-b", 0, 1.0, analysis_window_id="w2"))
    assert len(registry) == 1 and registry.window("w1") is None and registry.window("w2") is not None
    with pytest.raises(ValueError):
        OnsetClusterWindowRegistry(max_windows=0)
