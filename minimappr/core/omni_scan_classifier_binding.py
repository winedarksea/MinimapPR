"""Build the continuous omni scanner's ``omni_continuous`` classifier.

Two defects this module exists to prevent:

* The scanner used to build its own context classifier, so every member it
  shares with the runtime classifier (BirdNET in the default routing) was a
  second model copy in memory. Members are now borrowed from the runtime
  classifier by routing member id, the same sharing
  ``create_context_classifiers`` does for contexts built together.
* The classifier was built once from the startup site origin, so BirdNET's
  geographic species filter went stale after a GPS re-anchor. Callers build it
  from the *current* coordinate frame's origin and rebuild it on origin change.

Borrowed members belong to the runtime classifier (which the site-origin rebind
closes itself), so ``OmniScanClassifier.close`` releases only members it built.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from minimappr.classifiers.base import AudioClassifier, NewAudioClip
from minimappr.classifiers.composite import CompositeClassifier
from minimappr.classifiers.factory import create_context_classifier
from minimappr.classifiers.routing import CONTEXT_OMNI_CONTINUOUS, load_routing
from minimappr.models import ClassificationResult


class OmniScanClassifier(AudioClassifier):
    """The ``omni_continuous`` context classifier plus ownership of its members."""

    def __init__(
        self,
        context_classifier: AudioClassifier,
        *,
        owned_members: list[AudioClassifier],
        borrowed_member_ids: frozenset[str],
    ) -> None:
        self.context_classifier = context_classifier
        self.owned_members = owned_members
        self.borrowed_member_ids = borrowed_member_ids

    def classify(self, samples: np.ndarray, sample_rate_hz: int) -> ClassificationResult:
        return self.context_classifier.classify(samples, sample_rate_hz)

    def classify_new_audio(self, audio: NewAudioClip, sample_rate_hz: int) -> ClassificationResult:
        return self.context_classifier.classify_new_audio(audio, sample_rate_hz)

    def close(self) -> None:
        for member in self.owned_members:
            member.close()

    def cancel_pending(self) -> None:
        for member in self.owned_members:
            member.cancel_pending()


def runtime_members_by_id(runtime_classifier: Any) -> dict[str, AudioClassifier]:
    """Routing members reachable from the runtime classifier, keyed by member id.

    Only composites carry member ids; a single-member context returns its bare
    member, which cannot be matched and is simply not shared.
    """
    members_by_id: dict[str, AudioClassifier] = {}
    pending: list[Any] = [runtime_classifier]
    while pending:
        classifier = pending.pop()
        if isinstance(classifier, CompositeClassifier):
            for member in classifier.members:
                members_by_id.setdefault(member.member_id, member.classifier)
            continue
        default_classifier = getattr(classifier, "default_classifier", None)
        if isinstance(default_classifier, AudioClassifier):
            pending.append(default_classifier)
    return members_by_id


def settings_for_site_origin(settings: Any, origin: Any | None) -> Any:
    """``settings`` with the site origin of the live coordinate frame."""
    if origin is None:
        return settings
    return replace(
        settings,
        site_origin_lat=float(origin.lat),
        site_origin_lon=float(origin.lon),
        site_origin_alt_m=float(origin.alt_m),
    )


def build_omni_scan_classifier(
    settings: Any,
    *,
    runtime_classifier: Any,
    site_origin: Any | None,
) -> OmniScanClassifier:
    classifier_settings = settings_for_site_origin(settings, site_origin)
    borrowed_members = runtime_members_by_id(runtime_classifier)
    built_members_by_id: dict[str, AudioClassifier | None] = dict(borrowed_members)
    try:
        context_classifier = create_context_classifier(
            classifier_settings,
            CONTEXT_OMNI_CONTINUOUS,
            load_routing(classifier_settings),
            built_members_by_id=built_members_by_id,
        )
    except BaseException:
        # A later member failed to build: release the ones already built here.
        for member_id, member in built_members_by_id.items():
            if member is not None and member_id not in borrowed_members:
                member.close()
        raise
    owned_members = [
        member
        for member_id, member in built_members_by_id.items()
        if member is not None and member_id not in borrowed_members
    ]
    routed_member_objects = [member for member in built_members_by_id.values() if member is not None]
    is_standalone_fallback = not isinstance(context_classifier, CompositeClassifier) and all(
        context_classifier is not member for member in routed_member_objects
    )
    if is_standalone_fallback:
        # Zero routed members resolved: the factory built a heuristic this wrapper owns.
        owned_members.append(context_classifier)
    return OmniScanClassifier(
        context_classifier,
        owned_members=owned_members,
        borrowed_member_ids=frozenset(
            member_id
            for member_id in _context_member_ids(context_classifier, borrowed_members)
            if member_id in borrowed_members
        ),
    )


def _context_member_ids(
    context_classifier: AudioClassifier, borrowed_members: dict[str, AudioClassifier]
) -> set[str]:
    if isinstance(context_classifier, CompositeClassifier):
        return {member.member_id for member in context_classifier.members}
    return {
        member_id for member_id, member in borrowed_members.items() if member is context_classifier
    }


__all__ = [
    "OmniScanClassifier",
    "build_omni_scan_classifier",
    "runtime_members_by_id",
    "settings_for_site_origin",
]
