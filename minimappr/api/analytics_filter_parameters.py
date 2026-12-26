"""The query parameters every counting route takes besides its period."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Query

from minimappr.storage.analytics_detection_filter import AnalyticsDetectionFilter, CountBasis


@dataclass(frozen=True, slots=True)
class AnalyticsFilterParameters:
    basis: CountBasis
    classifier: str | None
    min_label_confidence: float | None

    def over_period(self, start_ns: int, end_ns: int, *, label: str | None = None) -> AnalyticsDetectionFilter:
        return AnalyticsDetectionFilter(
            start_ns=start_ns,
            end_ns=end_ns,
            basis=self.basis,
            min_label_confidence=self.min_label_confidence,
            classifier=self.classifier,
            label=label,
        )


def _analytics_filter_parameters(
    basis: CountBasis = Query(
        default=CountBasis.CORRECTED,
        description=(
            "corrected: a person's label where there is one, rejected calls left out; "
            "model: the model's label for every call; confirmed: only calls a person confirmed or corrected"
        ),
    ),
    classifier: str | None = Query(default=None, description="restrict to this classifier's winning detections"),
    min_label_confidence: float | None = Query(
        default=None, ge=0.0, le=1.0, description="leave out calls with a lower ID score; by default none are"
    ),
) -> AnalyticsFilterParameters:
    return AnalyticsFilterParameters(basis=basis, classifier=classifier, min_label_confidence=min_label_confidence)


AnalyticsFilters = Annotated[AnalyticsFilterParameters, Depends(_analytics_filter_parameters)]
