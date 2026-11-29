"""Shared parity cases for the sidecar onset-cluster fan-out (use-case plan 1B).

The sidecar publishes one ``localization_result`` per reported onset cluster
(``minimappr-ingest-sidecar/src/onset_cluster_manifest_fanout.rs``). Which
clusters are reported, in what order, and each one's event time must match the
Python reference ``OnsetSrpLocalizationStage.localize_candidate``. The cluster
lists come from the onset-clustering parity goldens (Python
``localize_onset_clusters`` output, already pinned against the Rust core by
``tests/test_onset_clustering_cross_language_parity.py``) plus hand-made lists
that exercise the band-distinct tentative promotion.

Executed as ``python -m tests.onset_cluster_fanout_cases`` it rewrites
``tests/fixtures/onset_cluster_fanout_cases.json``; the Python test checks the
file equals a fresh build, the Rust test reads it.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from minimappr.config import Settings
from minimappr.core.onset_srp_localization_stage import NANOSECONDS_PER_SECOND, OnsetSrpLocalizationStage
from minimappr.core.onset_srp_types import CLUSTER_STATUS_ACCEPTED
from tests.onset_clustering_parity_cases import GOLDEN_PATH, SAMPLE_RATE_HZ

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "onset_cluster_fanout_cases.json"
# Realistic epoch-ns span starts: the onset offset must survive i64 arithmetic.
GOLDEN_SPAN_START_NS = 1_764_000_000_016_000_000
SYNTHETIC_SPAN_START_NS = 1_764_000_123_456_789_011
SYNTHETIC_SAMPLE_RATE_HZ = 48_000
PERSISTENCE_HOLD = "not_persistent"
CLUSTER_FIELDS = (
    "status", "status_reasons", "onset_samples", "band_min_hz", "band_max_hz", "frame_count",
    "independent_onset_count", "loudest_node_id", "position_m",
)


def _synthetic_cluster(status, reasons, onset_samples, band_hz, position_m, loudest_node_id="node-a"):
    return {
        "status": status,
        "status_reasons": list(reasons),
        "onset_samples": list(onset_samples),
        "band_min_hz": band_hz[0],
        "band_max_hz": band_hz[1],
        "frame_count": len(onset_samples),
        "independent_onset_count": len(onset_samples),
        "loudest_node_id": loudest_node_id,
        "position_m": list(position_m),
    }


SYNTHETIC_CASES = {
    # Odd onset samples at 48 kHz exercise the ns truncation.
    "promotion_mix": [
        _synthetic_cluster("tentative", [PERSISTENCE_HOLD], [48_007, 48_011], (5_000.0, 6_000.0), (3.0, 4.0, 1.0)),
        _synthetic_cluster("accepted", [], [7, 48_001, 3], (2_000.0, 3_000.0), (10.0, -2.0, 1.5), "node-b"),
        _synthetic_cluster("tentative", [PERSISTENCE_HOLD], [9_999], (2_200.0, 2_900.0), (1.0, 1.0, 1.0)),
        _synthetic_cluster("tentative", [PERSISTENCE_HOLD, "weak_peak"], [12_345], (7_000.0, 8_000.0), (2.0, 2.0, 2.0)),
        _synthetic_cluster("echo", ["no_independent_onsets"], [5], (2_000.0, 3_000.0), (9.0, -2.0, 1.5)),
        _synthetic_cluster("accepted", [], [96_001], (900.0, 1_400.0), (-5.0, 6.0, 0.5), "node-c"),
    ],
    "tentative_only": [
        _synthetic_cluster("tentative", [PERSISTENCE_HOLD], [1], (3_000.0, 4_000.0), (0.5, 0.5, 0.5)),
    ],
}


def _golden_cluster_lists() -> dict[str, list[dict]]:
    with np.load(GOLDEN_PATH) as archive:
        descriptor_count = len(archive["case_descriptors_json"])
        results = [json.loads(str(archive[f"case{index}_result_json"])) for index in range(descriptor_count)]
    return {
        f"golden_case{index}": [{field: cluster[field] for field in CLUSTER_FIELDS} for cluster in result["clusters"]]
        for index, result in enumerate(results)
    }


def _stage(promote_band_distinct_tentative: bool) -> OnsetSrpLocalizationStage:
    attribution = Settings().onset_cluster_attribution_config()
    attribution.enabled = True
    attribution.promote_band_distinct_tentative = promote_band_distinct_tentative
    return OnsetSrpLocalizationStage(Settings().onset_srp_clustering_config(), attribution_config=attribution)


def expected_reports(clusters: list[dict], span_start_ns: int, sample_rate_hz: int, promote: bool) -> list[dict]:
    """The Python stage's products for this cluster list, in product order."""
    result = SimpleNamespace(
        clusters=[
            SimpleNamespace(
                status=cluster["status"],
                status_reasons=tuple(cluster["status_reasons"]),
                band_min_hz=cluster["band_min_hz"],
                band_max_hz=cluster["band_max_hz"],
            )
            for cluster in clusters
        ]
    )
    # Same selection as OnsetSrpLocalizationStage.localize_candidate.
    accepted = [(i, c) for i, c in enumerate(result.clusters) if c.status == CLUSTER_STATUS_ACCEPTED]
    metrics = SimpleNamespace(onset_attribution_promoted_tentative_count=0)
    accepted += _stage(promote)._band_distinct_tentative_clusters(result, accepted, metrics)
    reports = []
    for cluster_index, (window_cluster_index, _) in enumerate(accepted):
        cluster = clusters[window_cluster_index]
        # Same arithmetic as OnsetSrpLocalizationStage._product_for_cluster.
        onset_ns = span_start_ns + int(min(cluster["onset_samples"]) * NANOSECONDS_PER_SECOND / sample_rate_hz)
        reports.append(
            {
                "window_cluster_index": window_cluster_index,
                "cluster_index": cluster_index,
                "sibling_cluster_count": len(accepted),
                "status": cluster["status"],
                "onset_time_ns": onset_ns,
                "member_count": cluster["frame_count"],
                "independent_onset_count": cluster["independent_onset_count"],
                "band_min_hz": cluster["band_min_hz"],
                "band_max_hz": cluster["band_max_hz"],
                "loudest_node_id": cluster["loudest_node_id"],
                "position_m": cluster["position_m"],
            }
        )
    return reports


def build_cases() -> dict:
    cases = []
    sources = [(name, clusters, GOLDEN_SPAN_START_NS, SAMPLE_RATE_HZ) for name, clusters in _golden_cluster_lists().items()]
    sources += [
        (name, clusters, SYNTHETIC_SPAN_START_NS, SYNTHETIC_SAMPLE_RATE_HZ) for name, clusters in SYNTHETIC_CASES.items()
    ]
    for name, clusters, span_start_ns, sample_rate_hz in sources:
        cases.append(
            {
                "name": name,
                "span_start_ns": span_start_ns,
                "sample_rate_hz": sample_rate_hz,
                "clusters": clusters,
                "expected_accepted_only": expected_reports(clusters, span_start_ns, sample_rate_hz, promote=False),
                "expected_with_promotion": expected_reports(clusters, span_start_ns, sample_rate_hz, promote=True),
            }
        )
    return {"cases": cases}


if __name__ == "__main__":
    FIXTURE_PATH.write_text(json.dumps(build_cases(), indent=1) + "\n")
    print(f"wrote {FIXTURE_PATH}")
