"""``GET /api/v1/zones/{zone_id}/usage`` (``zone_usage_router``): what depends on a zone.

Zones are referred to by id from rules, camera safety and speech settings, and
nothing there changes when a zone is moved or deleted. A deleted no-go zone opens
its area to the camera, so the person is told first. Ids are compared as each
user of them compares them.
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from minimappr.api.request_state import require_state
from minimappr.core.rules import ConfigRuleEngine
from minimappr.core.speech_config import SPEECH_CAPTURE_POLICY_ALLOW_LISTED_ZONES_ONLY, speech_config_from_settings
from minimappr.core.zones import normalized_names
from minimappr.models import NodeSafetyConfig, ZoneType

zone_usage_router = APIRouter()


class RuleUsingZone(BaseModel):
    id: str
    enabled: bool


class ZoneUsage(BaseModel):
    zone_id: str
    # Cameras that may not aim into the zone.
    no_go_node_ids: list[str]
    # None: no speech setting that is in force names the zone.
    speech_capture: Literal["denied", "allowed"] | None
    rules: list[RuleUsingZone]
    # Sounds located in the zone that are thrown away, by its type or properties.
    discards_sounds: Literal["all", "some", "none"]
    # Its properties keep some sounds from being reported anywhere else.
    has_sounds_reported_only_inside: bool


def _discarded_sounds(zone: dict[str, Any]) -> Literal["all", "some", "none"]:
    """As ``ZoneMatcher.loaded_detection_policies`` decides."""
    properties = zone["properties"]
    if normalized_names(properties.get("suppress_labels")) or normalized_names(
        properties.get("suppress_label_categories")
    ):
        return "some"
    return "all" if zone["zone_type"] == ZoneType.EXCLUSION.value else "none"


def _speech_capture(settings: Any, zone_id: str) -> Literal["denied", "allowed"] | None:
    policy = speech_config_from_settings(settings).capture_policy
    if zone_id in policy.deny_zone_ids:
        return "denied"
    allow_list_applies = policy.policy == SPEECH_CAPTURE_POLICY_ALLOW_LISTED_ZONES_ONLY
    return "allowed" if allow_list_applies and zone_id in policy.allow_zone_ids else None


@zone_usage_router.get("/api/v1/zones/{zone_id}/usage", response_model=ZoneUsage)
async def get_zone_usage(zone_id: str, request: Request) -> ZoneUsage:
    state = require_state(request)
    zone = next((zone for zone in await state.storage.list_zones() if zone["id"] == zone_id), None)
    if zone is None:
        raise HTTPException(status_code=404, detail="Zone not found")
    comparable_id = zone_id.strip().lower()
    no_go_node_ids = [
        node["id"]
        for node in await state.storage.list_nodes()
        if comparable_id in normalized_names(NodeSafetyConfig.model_validate(node.get("safety") or {}).no_go_zone_ids)
    ]
    rules = ConfigRuleEngine(state.settings.rules_config_path).rules()
    properties = zone["properties"]
    return ZoneUsage(
        zone_id=zone_id,
        no_go_node_ids=no_go_node_ids,
        speech_capture=_speech_capture(state.settings, zone_id),
        rules=[
            RuleUsingZone(id=rule.rule_id, enabled=rule.enabled) for rule in rules if comparable_id in rule.condition.zone_ids
        ],
        discards_sounds=_discarded_sounds(zone),
        has_sounds_reported_only_inside=bool(
            normalized_names(properties.get("only_in_zone_labels"))
            or normalized_names(properties.get("only_in_zone_label_categories"))
        ),
    )
