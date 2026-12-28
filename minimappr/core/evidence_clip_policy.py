"""What the operator's retention policy file says about evidence clips.

Evidence has its own age limits, so of the file's rules these count:
- A lifetime of zero for a call as such (no alert considered): its audio is never kept, as
  a detection's is not.
- For clips of alerts, any limit that outranks the builtin rule for alerts, exactly the ones
  that also shorten the life of an alerting detection's audio.
"""

from __future__ import annotations

import json
from typing import Any

from minimappr.cleanup_policy import CleanupPolicy, RetentionActions
from minimappr.core.evidence_clip_config import NANOSECONDS_PER_SECOND, EvidenceClipConfig

BUILTIN_ALERT_RULE_ID = "builtin-alert"
# Longer than any category keeps its clips.
NO_LIMIT_SECONDS = 2**62
# In a clip's details: classifier, tier and so on, which the row has no columns for.
RETENTION_CONTEXT_KEY = "retention_context"


class EvidenceRetentionPolicy:
    def __init__(self, policy: CleanupPolicy, config: EvidenceClipConfig) -> None:
        self._policy = policy
        self._config = config
        for rule in policy.rules:
            if rule.rule_id == BUILTIN_ALERT_RULE_ID:
                # Its own number is about detection audio; evidence has the limit of its category instead.
                rule.actions = RetentionActions(snippet_max_age_seconds=NO_LIMIT_SECONDS)

    @classmethod
    def load(cls, settings: Any) -> "EvidenceRetentionPolicy":
        """Blocking. Reads the file each time, so an edit counts at once; raises when it is malformed.

        For saving: unknown keys are ignored."""
        from minimappr.cleanup_service import load_cleanup_policy  # it imports the evidence housekeeping

        return cls(load_cleanup_policy(settings), settings.evidence_clip_config())

    @classmethod
    def load_for_deletion(cls, settings: Any) -> "EvidenceRetentionPolicy":
        """As ``load``, but raises for unknown keys too: they may protect a clip."""
        loaded = cls.load(settings)
        loaded._policy.require_no_ignored_keys(settings.retention_policy_path)
        return loaded

    def lifetime_seconds(self, category: str, context: dict[str, Any]) -> float | None:
        """0 = keep nothing; None = nothing shorter than the category's own limit."""
        as_heard = self._policy.resolve_for_context({"review_state": "unreviewed", **context, "trigger_source": None})
        if as_heard.snippet_max_age_seconds == 0:
            return 0
        category_policy = self._config.categories.get(category)
        if category_policy is None or not category_policy.owned_by_alerts:
            return None
        limit_seconds = self._policy.resolve_for_context(
            {"review_state": "unreviewed", **context, "trigger_source": "alert"}
        ).snippet_max_age_seconds
        is_shorter = limit_seconds is not None and limit_seconds < category_policy.max_age_seconds
        return limit_seconds if is_shorter else None

    def expired_clip_ids(self, rows: list[dict[str, Any]], now_ns: int) -> list[str]:
        """Blocking: for a page of ``evidence_policy_page``."""
        return [str(row["id"]) for row in rows if self._is_expired(row, now_ns)]

    def _is_expired(self, row: dict[str, Any], now_ns: int) -> bool:
        details = json.loads(row["details_json"])
        context = {
            **(details.get(RETENTION_CONTEXT_KEY) or {}),
            "label": row["label"],
            "confidence": row["label_confidence"],
            "review_state": row["review_state"] or "unreviewed",
            "review_label": row["review_label"],
        }
        lifetime_seconds = self.lifetime_seconds(row["category"], context)
        if lifetime_seconds is None:
            return False
        return int(row["created_ns"]) <= now_ns - int(lifetime_seconds * NANOSECONDS_PER_SECOND)
