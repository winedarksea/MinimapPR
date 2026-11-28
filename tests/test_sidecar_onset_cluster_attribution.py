"""Sidecar render labels to onset clusters (core/sidecar_onset_cluster_attribution.py, plan 1F)."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np

from minimappr.api.rust_dsp_manifests import load_localized_render_manifest_bundle
from minimappr.api.rust_event_localization_manifest import load_event_localization_request
from minimappr.core.classification import ClassifiedResult
from minimappr.core.onset_cluster_attribution import ATTRIBUTION_TIER_LOCO, ATTRIBUTION_TIER_SNR_GRADIENT
from minimappr.core.onset_window_label_reconciliation import RECONCILED_DROPPED_LABELS_KEY
from minimappr.core.sidecar_onset_cluster_attribution import (
    ONSET_CLUSTER_FEATURE_KEY,
    REPORT_WINDOW_DISCRIMINATOR_FEATURE_KEY,
    SidecarAttributionSettings,
    SidecarOnsetClusterAttribution,
)
from minimappr.models import ClassificationResult
from tests.localization_solve_manifest_fixtures import MIXED_SAMPLE_RATE_HZ
from tests.onset_cluster_manifest_fixtures import (
    onset_cluster_event_manifest,
    onset_cluster_provenance,
    segment_row,
    survey_render_manifest,
)

FRAME_ID = "site-frame"
SETTINGS = SidecarAttributionSettings(
    attribution_enabled=True,
    window_reconciliation_enabled=False,
    min_secondary_label_confidence=0.4,
    max_remembered_solves=64,
    subband_count=16,
    subband_hop_seconds=0.01,
    subband_band_min_hz=500.0,
    subband_band_max_hz=7000.0,
    snr_frame_seconds=0.08,
    shared_onset_max_lag_seconds=0.03,
    loco_lookback_seconds=1.0,
)


async def _relabel(classified, classification, *, event_time_ns):
    return dataclasses.replace(classified, classification=classification)


class RecordingAttributor:
    def __init__(self, tiers_by_target_index=None) -> None:
        self.contexts = []
        self._tiers = tiers_by_target_index or {}

    async def attribute(self, classified, context, *, event_time_ns):
        self.contexts.append(context)
        tier = self._tiers.get(context.target_index)
        if tier is not None:
            classified.classification.features["onset_attribution"] = {"tier": tier}
        return classified


def _attribution(settings=SETTINGS, attributor=None) -> SidecarOnsetClusterAttribution:
    return SidecarOnsetClusterAttribution(settings, attributor_provider=lambda: attributor, relabel=_relabel)


def _note_cluster(attribution, solve_id: str, index: int, onset_s: float, position_m) -> None:
    request = load_event_localization_request(
        onset_cluster_event_manifest(
            frame_id=FRAME_ID,
            source_position_m=position_m,
            solve_id=solve_id,
            onset_cluster=onset_cluster_provenance(cluster_index=index, onset_offset_seconds=onset_s),
        )
    )
    product = SimpleNamespace(
        localization_branch=SimpleNamespace(localization_position_m=position_m),
        candidate=SimpleNamespace(event_time_ns=request.event_time_ns),
    )
    assert attribution.note_placed_event_solve(
        payload=request, node=request.node, geometry=None, localized_product=product,
        capability_tier="tier", rust_extra_features={},
    )


def _render(label: str, confidence: float, rows=None, clip_kind=None):
    manifest = survey_render_manifest(
        frame_id=FRAME_ID, source_position_m=(30.0, 30.0, 4.0), label=label, confidence=confidence,
        segment_rows=rows, clip_kind=clip_kind,
    )
    request = load_localized_render_manifest_bundle(manifest_payload=manifest).request
    classification = request.authoritative_classification
    classified = ClassifiedResult(
        classification=classification,
        omni_classification=classification,
        beamformed_classification=None,
        classification_path="rust_manifest",
        classification_signal=request.decoded_audio,
        beamforming_error=None,
        label_category="bird",
        iff_category="unknown",
        label_id=None,
    )
    return request, classified


async def test_flag_off_or_event_clip_or_no_cluster_reports_as_before() -> None:
    off = _attribution(dataclasses.replace(SETTINGS, attribution_enabled=False))
    request, classified = _render("robin", 0.8)
    assert await off.assign_render_labels(request, classified, request.decoded_audio) is None

    on = _attribution()
    assert await on.assign_render_labels(request, classified, request.decoded_audio) is None
    _note_cluster(on, "solve-a", 0, 1.0, (40.0, 30.0, 5.0))
    event_request, event_classified = _render("robin", 0.8, clip_kind="event")
    assert await on.assign_render_labels(event_request, event_classified, event_request.decoded_audio) is None


async def test_contested_single_label_runs_attribution_with_the_sibling_as_masked_evidence() -> None:
    attributor = RecordingAttributor()
    attribution = _attribution(attributor=attributor)
    _note_cluster(attribution, "solve-a", 0, 1.0, (40.0, 30.0, 5.0))
    _note_cluster(attribution, "solve-b", 1, 4.0, (20.0, 45.0, 5.0))
    request, classified = _render("robin", 0.8)

    assignments = await attribution.assign_render_labels(request, classified, request.decoded_audio)

    assert [a.placed.solve_id for a in assignments] == ["solve-a", "solve-b"]
    first = attributor.contexts[0]
    assert first.classifying_node_id == request.node.id
    assert first.classification_end_sample == request.decoded_audio.size
    sibling = first.cluster_evidence[1]
    assert sibling.node_onset_arrivals[request.node.id][0].span_sample == 4 * MIXED_SAMPLE_RATE_HZ
    assert request.node.id in sibling.node_band_snr_db  # measured on the render audio
    for assignment in assignments:
        features = assignment.classified.classification.features
        assert assignment.classified.classification.label == "robin"
        assert features[REPORT_WINDOW_DISCRIMINATOR_FEATURE_KEY] == features[ONSET_CLUSTER_FEATURE_KEY]["cluster_id"]


async def test_time_bound_labels_split_by_span_and_an_unbound_top_label_keeps_the_render_detection() -> None:
    attributor = RecordingAttributor()
    attribution = _attribution(attributor=attributor)
    _note_cluster(attribution, "solve-a", 0, 1.0, (40.0, 30.0, 5.0))
    _note_cluster(attribution, "solve-b", 1, 4.0, (20.0, 45.0, 5.0))
    rows = [segment_row("jay", 0.9, 1.5, 3.0), segment_row("robin", 0.6, 0.0, 1.5), segment_row("wren", 0.7, 3.0, 6.0)]
    request, classified = _render("jay", 0.9, rows)

    assignments = await attribution.assign_render_labels(request, classified, request.decoded_audio)

    labels = [(a.placed.solve_id if a.placed else None, a.classified.classification.label) for a in assignments]
    assert labels == [("solve-a", "robin"), ("solve-b", "wren"), (None, "jay")]
    cut = assignments[0].classified.classification_signal
    assert cut.size == int(1.5 * MIXED_SAMPLE_RATE_HZ)
    assert np.array_equal(cut, request.decoded_audio[: cut.size])
    # Uncontested spans: no sibling onset inside, so no history was measured.
    assert all(not context.cluster_evidence[0].node_band_snr_db for context in attributor.contexts)


async def test_a_cluster_is_labelled_by_the_first_covering_render_only() -> None:
    attribution = _attribution()
    _note_cluster(attribution, "solve-a", 0, 1.0, (40.0, 30.0, 5.0))
    request, classified = _render("robin", 0.8)
    assert len(await attribution.assign_render_labels(request, classified, request.decoded_audio)) == 1
    assert await attribution.assign_render_labels(request, classified, request.decoded_audio) == []


async def test_window_reconciliation_drops_a_siblings_top_label_from_a_gradient_settled_cluster() -> None:
    attributor = RecordingAttributor({0: ATTRIBUTION_TIER_SNR_GRADIENT, 1: ATTRIBUTION_TIER_LOCO})
    attribution = _attribution(dataclasses.replace(SETTINGS, window_reconciliation_enabled=True), attributor)
    _note_cluster(attribution, "solve-a", 0, 1.0, (40.0, 30.0, 5.0))
    _note_cluster(attribution, "solve-b", 1, 4.0, (20.0, 45.0, 5.0))
    rows = [segment_row("robin", 0.8, 0.0, 3.0), segment_row("wren", 0.7, 3.0, 6.0)]
    request, classified = _render("robin", 0.8, rows)
    classified.classification.scores["wren"] = 0.7

    assignments = await attribution.assign_render_labels(request, classified, request.decoded_audio)

    first = assignments[0].classified.classification
    assert first.label == "robin" and "wren" not in first.scores
    assert first.features["onset_attribution"][RECONCILED_DROPPED_LABELS_KEY] == ["wren"]
    assert assignments[1].classified.classification.label == "wren"


def test_settings_projection_reads_the_existing_flags() -> None:
    from minimappr.config import Settings

    settings = Settings(onset_attribution_enabled=True, onset_window_label_reconciliation_enabled=True)
    projected = SidecarAttributionSettings.from_settings(settings)
    assert projected.attribution_enabled and projected.window_reconciliation_enabled
    assert projected.min_secondary_label_confidence == settings.detection_min_confidence
    default = SidecarAttributionSettings.from_settings(Settings())
    assert not default.attribution_enabled and not default.window_reconciliation_enabled
