"""Shared stand-ins for the split-mode registry sync tests."""

from __future__ import annotations

from minimappr.core.node_registry import NodeRegistry


class RecordingNodeLifecycle:
    """``IngestNodeLifecycle`` that applies deletes to a real registry and records every call."""

    def __init__(self, registry: NodeRegistry) -> None:
        self._registry = registry
        self.forgotten_node_ids: list[str] = []
        self.reset_node_ids: list[str] = []

    async def forget_deleted_node(self, node_id: str) -> None:
        self.forgotten_node_ids.append(node_id)
        await self._registry.delete_node(node_id)

    async def reset_node_position_estimator(self, node_id: str) -> None:
        self.reset_node_ids.append(node_id)
