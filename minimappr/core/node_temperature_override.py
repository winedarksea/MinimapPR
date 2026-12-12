"""Per-node air temperature override (``NodeOverrides.temperature_c``) for a solve.

An indoor array sits in air the site's weather sensors never see, and a 20 K
error moves c by ~12 m/s (3.5 %), which scales every intra-array range and
bearing-derived distance by the same fraction.

Rule (the solver takes ONE speed of sound per solve, so a per-pair speed is not
available on the Python path):

- every sensor in the solve belongs to a node with an override: the solve uses
  the mean of those nodes' overrides (one node: exactly its override);
- otherwise (any sensor's node has none): the environment provider's reading,
  unchanged. A mixed solve's cross-node paths run through outdoor air the
  provider describes; letting one indoor node's room temperature set c for a
  km baseline would bias the long pairs that dominate the range error.

Humidity always comes from the provider: there is no per-node humidity override.

Rust mirror: ``minimappr-core/src/node_temperature_override.rs`` (the sidecar
applies it over a solve layout's eligible sensors); both run
``tests/fixtures/node_temperature_override_cases.json``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace

from minimappr.interfaces import EnvironmentReading

TEMPERATURE_SOURCE_METADATA_KEY = "temperature_source"
TEMPERATURE_SOURCE_NODE_OVERRIDE = "node_override"
OVERRIDE_NODE_IDS_METADATA_KEY = "temperature_override_node_ids"
PROVIDER_TEMPERATURE_METADATA_KEY = "provider_temperature_c"


def solve_temperature_override_c(
    sensor_ids: Iterable[str],
    sensor_node_ids: Mapping[str, str],
    node_temperature_override_c: Mapping[str, float],
) -> tuple[float, tuple[str, ...]] | None:
    """The override temperature for these sensors and the nodes it came from, or None (use the provider).

    A sensor without a known node counts as not overridden: its air is unknown,
    so the provider's reading stays authoritative.
    """
    override_node_ids: set[str] = set()
    sensor_count = 0
    for sensor_id in sensor_ids:
        sensor_count += 1
        node_id = sensor_node_ids.get(sensor_id)
        if node_id is None or node_id not in node_temperature_override_c:
            return None
        override_node_ids.add(node_id)
    if sensor_count == 0:
        return None
    ordered_node_ids = tuple(sorted(override_node_ids))
    # Plain left fold in node-id order, not sum(): Python 3.12's sum() compensates
    # float rounding and would drift from the Rust mirror's last bit
    # (minimappr-core/src/node_temperature_override.rs, shared fixture
    # tests/fixtures/node_temperature_override_cases.json).
    total_temperature_c = 0.0
    for node_id in ordered_node_ids:
        total_temperature_c += node_temperature_override_c[node_id]
    return total_temperature_c / len(ordered_node_ids), ordered_node_ids


def apply_node_temperature_override(
    provider_conditions: EnvironmentReading,
    sensor_ids: Iterable[str],
    sensor_node_ids: Mapping[str, str],
    node_temperature_override_c: Mapping[str, float],
) -> EnvironmentReading:
    """``provider_conditions`` with the override temperature when the rule above applies.

    The provider's own temperature is kept in metadata so a stored detection
    shows what the override replaced.
    """
    resolved = solve_temperature_override_c(sensor_ids, sensor_node_ids, node_temperature_override_c)
    if resolved is None:
        return provider_conditions
    temperature_c, override_node_ids = resolved
    metadata = dict(provider_conditions.metadata or {})
    metadata[TEMPERATURE_SOURCE_METADATA_KEY] = TEMPERATURE_SOURCE_NODE_OVERRIDE
    metadata[OVERRIDE_NODE_IDS_METADATA_KEY] = list(override_node_ids)
    metadata[PROVIDER_TEMPERATURE_METADATA_KEY] = provider_conditions.temperature_c
    return replace(provider_conditions, temperature_c=temperature_c, metadata=metadata)
