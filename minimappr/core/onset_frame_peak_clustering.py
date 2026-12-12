"""Greedy clustering of onset-frame SRP peaks and the classification node of a cluster.

Split from ``onset_srp_clustering`` (which re-exports ``cluster_frame_peaks``).
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from minimappr.core.onset_srp_grid import CandidateGrid, angular_separation_deg, spatial_cluster_radius_m
from minimappr.core.onset_srp_types import FramePeak, OnsetCluster


def _peak_belongs(peak: FramePeak, cluster: OnsetCluster, grid: CandidateGrid, config) -> bool:
    if grid.is_direction_grid or peak.range_m >= grid.ranges_m.max():
        return angular_separation_deg(peak.direction, cluster.weighted_direction()) <= config.cluster_angle_deg
    centroid = cluster.weighted_position_m()
    radius = spatial_cluster_radius_m(
        min(peak.range_m, float(np.linalg.norm(centroid - grid.centroid_m))),
        config.cluster_radius_m,
        config.cluster_range_fraction,
    )
    return float(np.linalg.norm(peak.position_m - centroid)) <= radius


def cluster_frame_peaks(peaks: list[FramePeak], grid: CandidateGrid, config) -> list[OnsetCluster]:
    """Greedy weighted clustering, heaviest peak first; strongest cluster first."""
    clusters: list[OnsetCluster] = []
    for peak in sorted(peaks, key=lambda item: -item.weight):
        home = next((cluster for cluster in clusters if _peak_belongs(peak, cluster, grid, config)), None)
        if home is None:
            clusters.append(OnsetCluster(peaks=[peak]))
        else:
            home.peaks.append(peak)
    clusters.sort(key=lambda cluster: -cluster.weight)
    if not clusters:
        return []
    floor = config.cluster_min_weight_fraction * clusters[0].weight
    return [cluster for cluster in clusters if cluster.weight >= floor][: config.cluster_max_count]


def classification_node_for_cluster(led_frames, node_centroids, position_m, bearing_only) -> str:
    """Node to classify from: nearest the fix when range is known, else the most
    frequent template node (the one whose onsets led the cluster)."""
    if not bearing_only and len(node_centroids) > 1:
        return min(node_centroids, key=lambda node: float(np.linalg.norm(node_centroids[node] - position_m)))
    counts: dict[str, int] = defaultdict(int)
    for frame in led_frames:
        counts[frame.template_node_id] += 1
    return max(counts, key=counts.get)


__all__ = ["classification_node_for_cluster", "cluster_frame_peaks"]
