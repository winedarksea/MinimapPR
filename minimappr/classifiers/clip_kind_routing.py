"""Route a classification to the routing context of its clip kind (plan 3E).

A continuous-source clip (``ClassifierClipKind.CONTINUOUS``, ~2 s) is
classified by the ``continuous_clip`` context (YAMNet + drone head) instead
of the ``localized_render`` composite that labels survey renders and event
clips. Both ingest paths hold one ``ClipKindRoutedClassifier`` and open a
``classifier_clip_kind_scope`` around a clip's classification: the sidecar
helper from the request's ``clip_kind`` (``sidecar_classifier_helper.py``),
Python direct ingest around a continuous-source cadence product's
classification.

The kind travels in a ``ContextVar`` for the same reason the score pooling
does (``score_pooling.py``): classifiers are wrapped several layers deep and
share the ``classify(samples, rate)`` signature; ``asyncio.to_thread`` copies
the context into the worker thread. Outside a scope a classification is a
survey render, as before.

A routing document without a ``continuous_clip`` context (an operator file
from before 3E) routes continuous clips to the default context, which is
what that operator configured for every render.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

from minimappr.api.classifier_render_clip_contract import ClassifierClipKind
from minimappr.classifiers.base import AudioClassifier
from minimappr.classifiers.routing import (
    CONTEXT_CONTINUOUS_CLIP,
    CONTEXT_LOCALIZED_RENDER,
    RoutingConfig,
    load_routing,
)
from minimappr.models import ClassificationResult

logger = logging.getLogger(__name__)

# Clip kinds with a routing context of their own; the rest use the default.
ROUTING_CONTEXT_BY_CLIP_KIND: dict[ClassifierClipKind, str] = {
    ClassifierClipKind.CONTINUOUS: CONTEXT_CONTINUOUS_CLIP,
}
# Stamped on every result classified by a clip kind's own context.
CLIP_ROUTING_CONTEXT_FEATURE_KEY = "classifier_routing_context"

_current_classifier_clip_kind: ContextVar[ClassifierClipKind] = ContextVar(
    "classifier_clip_kind", default=ClassifierClipKind.SURVEY
)


def current_classifier_clip_kind() -> ClassifierClipKind:
    return _current_classifier_clip_kind.get()


@contextmanager
def classifier_clip_kind_scope(clip_kind: ClassifierClipKind | None) -> Iterator[ClassifierClipKind]:
    """Classify everything inside the block as ``clip_kind`` (None = survey)."""
    effective_clip_kind = ClassifierClipKind.SURVEY if clip_kind is None else ClassifierClipKind(clip_kind)
    token = _current_classifier_clip_kind.set(effective_clip_kind)
    try:
        yield effective_clip_kind
    finally:
        _current_classifier_clip_kind.reset(token)


class ClipKindRoutedClassifier(AudioClassifier):
    """``default_classifier`` unless the current clip kind has its own context."""

    def __init__(
        self,
        default_classifier: AudioClassifier,
        classifiers_by_clip_kind: Mapping[ClassifierClipKind, tuple[str, AudioClassifier]] | None = None,
    ) -> None:
        self._default_classifier = default_classifier
        self._classifiers_by_clip_kind = dict(classifiers_by_clip_kind or {})

    @property
    def default_classifier(self) -> AudioClassifier:
        return self._default_classifier

    def routed_context_for(self, clip_kind: ClassifierClipKind) -> str | None:
        routed = self._classifiers_by_clip_kind.get(clip_kind)
        return None if routed is None else routed[0]

    def classify(self, samples: np.ndarray, sample_rate_hz: int) -> ClassificationResult:
        routed = self._classifiers_by_clip_kind.get(current_classifier_clip_kind())
        if routed is None:
            return self._default_classifier.classify(samples, sample_rate_hz)
        context_name, classifier = routed
        result = classifier.classify(samples, sample_rate_hz)
        result.features[CLIP_ROUTING_CONTEXT_FEATURE_KEY] = context_name
        return result

    def _distinct_classifiers(self) -> list[AudioClassifier]:
        distinct: list[AudioClassifier] = [self._default_classifier]
        for _context_name, classifier in self._classifiers_by_clip_kind.values():
            if all(classifier is not seen for seen in distinct):
                distinct.append(classifier)
        return distinct

    def close(self) -> None:
        # Contexts share member instances; every member's close is idempotent.
        for classifier in self._distinct_classifiers():
            classifier.close()

    def cancel_pending(self) -> None:
        for classifier in self._distinct_classifiers():
            classifier.cancel_pending()


def create_clip_kind_routed_classifier(
    settings,
    *,
    default_context: str = CONTEXT_LOCALIZED_RENDER,
    routing: RoutingConfig | None = None,
) -> ClipKindRoutedClassifier:
    """The default context's classifier plus one per clip-kind context the
    routing config declares, sharing member instances."""
    from minimappr.classifiers.factory import create_context_classifiers  # noqa: PLC0415 - factory imports routing

    if routing is None:
        routing = load_routing(settings)
    routed_contexts = {
        clip_kind: context_name
        for clip_kind, context_name in ROUTING_CONTEXT_BY_CLIP_KIND.items()
        if context_name in routing.contexts
    }
    for clip_kind, context_name in ROUTING_CONTEXT_BY_CLIP_KIND.items():
        if clip_kind not in routed_contexts:
            # Warning, not info: a routing file written before the context
            # existed drops it silently (e.g. no fast continuous-clip label).
            logger.warning(
                "Classifier routing has no %r context; %s clips use %r.",
                context_name,
                clip_kind.value,
                default_context,
            )
    classifiers = create_context_classifiers(
        settings, (default_context, *routed_contexts.values()), routing
    )
    return ClipKindRoutedClassifier(
        classifiers[default_context],
        {clip_kind: (context_name, classifiers[context_name]) for clip_kind, context_name in routed_contexts.items()},
    )


__all__ = [
    "CLIP_ROUTING_CONTEXT_FEATURE_KEY",
    "ROUTING_CONTEXT_BY_CLIP_KIND",
    "ClipKindRoutedClassifier",
    "classifier_clip_kind_scope",
    "create_clip_kind_routed_classifier",
    "current_classifier_clip_kind",
]
