"""Forward the Python ``onset_*`` Settings to the ingest sidecar as ONE JSON
env var, ``MINIMAPPR_ONSET_CLUSTERING_CONFIG_JSON``.

The value is ``Settings.onset_srp_clustering_config()`` as a dict, so its keys
are the ``OnsetSrpClusteringConfig`` field names: the clustering tunables match
``minimappr_core::onset_clustering::OnsetClusteringConfig`` and the rest
(``enabled``, analysis span, buffer wait, dedupe TTL) match
``minimappr-ingest-sidecar/src/onset_clustering_launch_config.rs``. One variable
instead of ~55 keeps the two sides from drifting key by key.

One derived key is added: ``buffer_wait_total_cap_seconds``, the hard cap the
Python onset stage puts on its span wait (``max(buffer_wait_max_seconds,
SPAN_WAIT_STAGE_TIMEOUT_FRACTION * classifier_stage_timeout_seconds)``), so the
sidecar's per-buffer window wait stops at the same point. A second derived key,
``promote_band_distinct_tentative``, is the attribution report policy
(``onset_attribution_enabled and onset_attribution_promote_band_distinct_tentative``).

The dict is validated before launch (``onset_clustering_sidecar_config_validation``);
the sidecar re-validates with the same rule table. Parity:
``tests/test_onset_clustering_sidecar_forwarding.py`` and the sidecar's
``onset_clustering_launch_config_tests.rs`` read
``tests/fixtures/onset_clustering_forwarding_cases.json``.
"""

from __future__ import annotations

import dataclasses
import json

from minimappr.core.onset_clustering_sidecar_config_validation import validate_onset_clustering_forwarded_config
from minimappr.core.onset_srp_localization_stage import SPAN_WAIT_STAGE_TIMEOUT_FRACTION

ONSET_CLUSTERING_CONFIG_ENVIRONMENT_VARIABLE = "MINIMAPPR_ONSET_CLUSTERING_CONFIG_JSON"


def onset_buffer_wait_total_cap_seconds(settings) -> float:
    """Mirror of the cap in ``OnsetSrpLocalizationStage._await_span``."""
    stall_budget_seconds = max(0.0, settings.onset_buffer_wait_max_seconds)
    return max(stall_budget_seconds, SPAN_WAIT_STAGE_TIMEOUT_FRACTION * settings.classifier_stage_timeout_seconds)


def onset_promote_band_distinct_tentative(settings) -> bool:
    """Which clusters the sidecar reports: Python's onset stage promotes
    band-distinct tentative clusters only with attribution on."""
    return bool(settings.onset_attribution_enabled and settings.onset_attribution_promote_band_distinct_tentative)


def onset_clustering_sidecar_config(settings) -> dict[str, object]:
    config = dataclasses.asdict(settings.onset_srp_clustering_config())
    config["buffer_wait_total_cap_seconds"] = onset_buffer_wait_total_cap_seconds(settings)
    config["promote_band_distinct_tentative"] = onset_promote_band_distinct_tentative(settings)
    validate_onset_clustering_forwarded_config(config)
    return config


def onset_clustering_sidecar_environment(settings) -> dict[str, str]:
    """Empty for a settings object without the onset config (test doubles):
    the sidecar then runs its defaults, which equal the Settings defaults."""
    if not hasattr(settings, "onset_srp_clustering_config"):
        return {}
    return {
        ONSET_CLUSTERING_CONFIG_ENVIRONMENT_VARIABLE: json.dumps(
            onset_clustering_sidecar_config(settings), separators=(",", ":"), sort_keys=True
        )
    }
