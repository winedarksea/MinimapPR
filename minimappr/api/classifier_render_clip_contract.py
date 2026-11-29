"""``classifier_render.{clip_kind, detector_family, clip_start_ns}`` on a
sidecar classifier-render manifest (use-case plan 0A).

Mirrors ``ClassifierRenderManifestPayload`` in
``minimappr-ingest-sidecar/src/manifests.rs`` and
``minimappr-core/src/detector_families/classifier_clip_kind.rs``. All three
are omitted by renders from before the event clips, which read as a
``survey`` render of a ``broadband`` solve (``clip_start_ns`` ``None``: the
clip starts at ``render_start_ns``).
An unknown value raises: a render whose audio Python cannot place in time
must not be attributed to an event.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from minimappr.core.detector_family_config import DetectorFamily


class ClassifierClipKind(StrEnum):
    # The scheduled long render (classification_window_seconds).
    SURVEY = "survey"
    # A short clip around one triggered event's onset.
    EVENT = "event"
    # A short clip on a continuous-source cadence solve.
    CONTINUOUS = "continuous"


@dataclass(frozen=True, slots=True)
class ClassifierRenderClipFields:
    clip_kind: ClassifierClipKind
    detector_family: DetectorFamily
    # Packet-derived time of the clip's first sample; None = the render's render_start_ns.
    clip_start_ns: int | None


def parse_classifier_render_clip_fields(classifier_render_payload: dict[str, Any]) -> ClassifierRenderClipFields:
    clip_kind_value = classifier_render_payload.get("clip_kind")
    detector_family_value = classifier_render_payload.get("detector_family")
    try:
        clip_kind = ClassifierClipKind.SURVEY if clip_kind_value is None else ClassifierClipKind(clip_kind_value)
        detector_family = (
            DetectorFamily.BROADBAND if detector_family_value is None else DetectorFamily(detector_family_value)
        )
    except ValueError as exc:
        raise ValueError(f"classifier_render clip fields are not understood: {exc}") from exc
    clip_start_ns = classifier_render_payload.get("clip_start_ns")
    if clip_start_ns is not None and (isinstance(clip_start_ns, bool) or not isinstance(clip_start_ns, int)):
        raise ValueError(f"classifier_render.clip_start_ns must be an integer, got {clip_start_ns!r}")
    return ClassifierRenderClipFields(
        clip_kind=clip_kind, detector_family=detector_family, clip_start_ns=clip_start_ns
    )
