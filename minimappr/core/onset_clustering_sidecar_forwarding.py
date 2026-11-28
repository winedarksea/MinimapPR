"""Forward the Python ``onset_*`` Settings to the ingest sidecar as ONE JSON
env var, ``MINIMAPPR_ONSET_CLUSTERING_CONFIG_JSON``.

The value is ``Settings.onset_srp_clustering_config()`` as a dict, so its keys
are the ``OnsetSrpClusteringConfig`` field names: the clustering tunables match
``minimappr_core::onset_clustering::OnsetClusteringConfig`` and the rest
(``enabled``, analysis span, buffer wait, dedupe TTL) match
``minimappr-ingest-sidecar/src/onset_clustering_launch_config.rs``. One variable
instead of ~55 keeps the two sides from drifting key by key. Pre-declared by
0A; plan package 1C owns validation and the field-by-field parity test.
"""

from __future__ import annotations

import dataclasses
import json

ONSET_CLUSTERING_CONFIG_ENVIRONMENT_VARIABLE = "MINIMAPPR_ONSET_CLUSTERING_CONFIG_JSON"


def onset_clustering_sidecar_config(settings) -> dict[str, object]:
    return dataclasses.asdict(settings.onset_srp_clustering_config())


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
