"""Parse ``<node_id>:ch<N>`` sensor identifiers."""

from __future__ import annotations


def _node_id_from_sensor_id(sensor_id: str) -> str:
    return sensor_id.split(":", 1)[0]


def _sensor_channel_sort_key(sensor_id: str) -> tuple[int, str]:
    index = _sensor_channel_index(sensor_id)
    return (index if index is not None else 10_000, sensor_id)


def _sensor_channel_index(sensor_id: str) -> int | None:
    suffix = sensor_id.rsplit(":", 1)[-1]
    if suffix.startswith("ch") and suffix[2:].isdigit():
        return int(suffix[2:])
    return None
