"""Which up/down half-space a node's coplanar-array solve uses.

A planar array's TDOAs are mirror-symmetric across its plane; a half-space
picks the side. First of these that is set wins:

1. the operator's placement of the node (``NodeOverrides.mount_height``), for a
   SIRITH_PLANAR node only;
2. the node's own ``NodeSpec.half_space`` (firmware packets never declare one);
3. ``Settings.localization_planar_half_space``, for a SIRITH_PLANAR node only.

Any other node has none. An elevated board therefore needs its placement set:
without it the default ``upper`` puts what it hears above it. "upper" / "lower" are
above / below the horizontal through the array, however the board is tilted
(``core/array_half_space_fold.py``). The sidecar applies the same rule
(``dsp_node_array_geometry_gate.rs``).
"""

from __future__ import annotations

from minimappr.models import NodeOverrides, NodeSpec, NodeType

DEFAULT_PLANAR_HALF_SPACE = "upper"
PLANAR_HALF_SPACE_VALUES = frozenset({"upper", "lower", "none"})
# A node near the ground hears what is above it, one up high what is below.
HALF_SPACE_BY_MOUNT_HEIGHT = {"near_ground": "upper", "elevated": "lower"}


def applicable_mount_height(override: NodeOverrides | None, node_type: NodeType | str | None) -> str | None:
    """The operator's placement when this node type's solves use one, else None."""
    if override is None or node_type != NodeType.SIRITH_PLANAR:
        return None
    return override.mount_height


def resolve_node_half_space(spec: NodeSpec, planar_default: str) -> str:
    """Side for an effective spec, whose ``half_space`` already carries any operator placement."""
    if spec.half_space is not None:
        return spec.half_space
    return planar_default if spec.node_type == NodeType.SIRITH_PLANAR else "none"
