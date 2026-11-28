"""Taxonomy provider utilities for label/category/IFF mapping."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from minimappr.core.aerial_track_category import AERIAL_LABEL_CATEGORY, is_aerial_label_name
from minimappr.interfaces import TaxonomyProvider

_logger = logging.getLogger(__name__)


# Sentinels a classifier emits to mean "nothing was recognised". They are not
# vocabulary entries, so nothing *learned* at runtime may pin them to a real
# category. Doing so once poisons every later abstention, because the pinned
# mapping then wins the ``category_for_label`` lookup ahead of the name
# heuristics — and, once written to the labels table, it is reloaded by
# ``merge_labels`` on every subsequent run. Explicit operator configuration
# passed to ``__init__`` is deliberately still honoured.
ABSTENTION_LABELS = frozenset({"unknown"})


DEFAULT_CATEGORY_TO_IFF = {
    "wildlife": "friendly",
    "security": "hostile",
    "human": "unknown",
    "vehicle": "unknown",
    AERIAL_LABEL_CATEGORY: "unknown",
    "unknown": "unknown",
}


def _heuristic_category_for_name(label: str, *, aerial_category_enabled: bool = False) -> str:
    value = label.strip().lower()
    # Ahead of the vehicle tokens: "aircraft engine" is aerial, not a ground vehicle.
    if aerial_category_enabled and is_aerial_label_name(value):
        return AERIAL_LABEL_CATEGORY
    if any(token in value for token in ("bird", "wild", "animal", "canid", "feline", "dog", "cat", "hawk", "coyote")):
        return "wildlife"
    if any(token in value for token in ("speech", "voice", "shout", "scream", "human", "talk")):
        return "human"
    if any(token in value for token in ("engine", "machine", "car", "truck", "vehicle", "drone", "aircraft")):
        return "vehicle"
    # "siren" spelled out: the former "sir" prefix matched any label containing
    # those three letters (e.g. a node named "sirith") and mislabelled it security.
    if any(token in value for token in ("gun", "glass", "alarm", "fire", "explosion", "impulse", "siren")):
        return "security"
    return "unknown"


class RuntimeTaxonomyProvider(TaxonomyProvider):
    def __init__(
        self,
        *,
        label_to_category: dict[str, str] | None = None,
        category_to_iff: dict[str, str] | None = None,
        label_aliases: dict[str, str] | None = None,
        aerial_category_enabled: bool = False,
    ) -> None:
        # ``tracking_aerial_category_enabled``: drone/aircraft labels file under
        # ``aerial`` instead of ``vehicle`` (core/aerial_track_category.py).
        self._aerial_category_enabled = bool(aerial_category_enabled)
        self._label_aliases = {
            str(key).strip().lower(): str(value).strip().lower()
            for key, value in (label_aliases or {}).items()
            if str(key).strip() and str(value).strip()
        }
        self._label_to_category = {
            str(key).strip().lower(): str(value).strip().lower()
            for key, value in (label_to_category or {}).items()
            if str(key).strip() and str(value).strip()
        }
        # Operator configuration only. ``_label_to_category`` also accumulates
        # *learned* entries (``register_label`` / ``merge_labels`` from the labels
        # table), which are past resolutions — including ones the name heuristics
        # got wrong — so they must not outrank a species model's provenance.
        self._configured_label_to_category = dict(self._label_to_category)
        self._category_to_iff = {
            str(key).strip().lower(): str(value).strip().lower()
            for key, value in (category_to_iff or DEFAULT_CATEGORY_TO_IFF).items()
            if str(key).strip() and str(value).strip()
        }

    @classmethod
    def from_config_file(
        cls, path: Path | None, *, aerial_category_enabled: bool = False
    ) -> "RuntimeTaxonomyProvider":
        """Load the taxonomy map, degrading loudly rather than silently.

        Every failure here downgrades the whole system's labels to ``unknown``
        (and therefore ``iff_category="unknown"``), which is invisible in the
        output — it looks exactly like a classifier that never recognises
        anything. Each degradation path is logged at WARNING so the cause is
        discoverable from the logs instead of by inspecting detections.
        """
        if path is None:
            return cls(aerial_category_enabled=aerial_category_enabled)
        if not path.exists():
            # Not the same degradation as the malformed cases below: with no
            # explicit map, categories still resolve through the built-in name
            # heuristics and DEFAULT_CATEGORY_TO_IFF, which is why live
            # detections still carry real categories (e.g. "wildlife" ->
            # "friendly"). Only site-specific overrides are missing.
            _logger.info(
                "taxonomy config not found at %s; using built-in category "
                "defaults and name heuristics. Create it to override them",
                path,
            )
            return cls(aerial_category_enabled=aerial_category_enabled)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            _logger.warning(
                "taxonomy config at %s could not be read (%s); all labels will "
                "resolve to category/IFF 'unknown'",
                path,
                exc,
            )
            return cls(aerial_category_enabled=aerial_category_enabled)
        if not isinstance(raw, dict):
            _logger.warning(
                "taxonomy config at %s must be a JSON object, got %s; all labels "
                "will resolve to category/IFF 'unknown'",
                path,
                type(raw).__name__,
            )
            return cls(aerial_category_enabled=aerial_category_enabled)
        label_to_category = _extract_map(raw.get("label_to_category"))
        if not label_to_category:
            _logger.warning(
                "taxonomy config at %s contains no usable 'label_to_category' "
                "entries; labels will fall back to name heuristics",
                path,
            )
        return cls(
            label_to_category=label_to_category,
            category_to_iff=_extract_map(raw.get("category_to_iff")),
            label_aliases=_extract_map(raw.get("label_aliases")),
            aerial_category_enabled=aerial_category_enabled,
        )

    def merge_labels(self, rows: list[dict[str, Any]]) -> None:
        for row in rows:
            name = str(row.get("name") or "").strip().lower()
            category = str(row.get("category") or "").strip().lower()
            if not name or not category or name in ABSTENTION_LABELS:
                continue
            self._label_to_category[name] = category

    def register_label(self, label: str, category: str) -> None:
        key = label.strip().lower()
        if not key or key in ABSTENTION_LABELS:
            return
        self._label_to_category[key] = category.strip().lower() or "unknown"

    # --- Field Mode W3-birdnet-cutover ---
    def label_category_items(self) -> list[tuple[str, str]]:
        """Configured (label, category) pairs; used to migrate them to V3 names."""
        return list(self._label_to_category.items())
    # --- end Field Mode W3-birdnet-cutover ---

    def canonical_label(self, label: str) -> str:
        """Resolve alias labels to their canonical form (identity when unmapped).

        Matching is label-level: canonicalization normalizes the *incoming*
        label before dedupe queries; rows already stored under a different
        alias are not re-keyed.
        """
        return self._label_aliases.get(label.strip().lower(), label)

    def configured_category_for_label(self, label: str) -> str | None:
        """Operator-configured category, or None (ignores learned rows and heuristics)."""
        return self._configured_label_to_category.get(label.strip().lower())

    def category_for_label(self, label: str) -> str:
        key = label.strip().lower()
        if (
            self._aerial_category_enabled
            and key not in self._configured_label_to_category
            and is_aerial_label_name(key)
        ):
            # Beats learned rows: a labels table from before the flag holds
            # ("drone", "vehicle") and would otherwise re-impose it on every start.
            return AERIAL_LABEL_CATEGORY
        learned_or_configured = self._label_to_category.get(key)
        if learned_or_configured == AERIAL_LABEL_CATEGORY and not self._aerial_category_enabled:
            if key in self._configured_label_to_category:
                return learned_or_configured
            # A row learned while the flag was on must not outlive it.
            return _heuristic_category_for_name(label)
        if learned_or_configured is not None:
            return learned_or_configured
        return _heuristic_category_for_name(label, aerial_category_enabled=self._aerial_category_enabled)

    def iff_for_category(self, category: str) -> str:
        key = category.strip().lower() or "unknown"
        return self._category_to_iff.get(key, "unknown")


def _extract_map(value: Any) -> dict[str, str]:
    if not isinstance(value, dict):
        return {}
    output: dict[str, str] = {}
    for key, item in value.items():
        name = str(key).strip().lower()
        mapped = str(item).strip().lower()
        if name and mapped:
            output[name] = mapped
    return output


_default_provider = RuntimeTaxonomyProvider()


def label_category_for_name(label: str) -> str:
    """Backward-compatible helper."""
    return _default_provider.category_for_label(label)


def iff_for_category(category: str) -> str:
    """Backward-compatible helper."""
    return _default_provider.iff_for_category(category)
