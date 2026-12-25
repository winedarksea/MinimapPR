"""Cheap memory figures for this process, for the diagnostics endpoint (Linux only)."""

from __future__ import annotations

from pathlib import Path

_PROCESS_STATUS_PATH = Path("/proc/self/status")
_PROCESS_MEMORY_MAPS_PATH = Path("/proc/self/maps")
_BYTES_PER_KIB = 1024
_STATUS_FIELD_TO_REPORT_KEY = {
    "VmRSS": "resident_bytes",
    "RssAnon": "resident_anonymous_bytes",
    "VmSwap": "swapped_bytes",
}
# address range, permissions, offset, device, inode; a sixth column names the file or special region.
_MAPS_COLUMNS_OF_AN_UNNAMED_REGION = 5
_NAMED_ANONYMOUS_REGION_PREFIX = b"[anon"


def read_process_memory() -> dict[str, int] | None:
    """Return this process's memory use in bytes, or None where /proc is missing.

    ``anonymous_executable_mapped_bytes`` is code generated at run time, such as
    TensorFlow's oneDNN kernels. It counts address space, so it is an upper
    limit on the memory held; with transparent huge pages set to ``always``
    nearly all of it is resident. The exact resident figure needs
    /proc/self/smaps, which walks every page (about 80 ms for 6 GB), too slow
    for an endpoint the Server page polls. /proc/self/maps takes about 2 ms.
    """
    try:
        status_text = _PROCESS_STATUS_PATH.read_text(encoding="utf-8", errors="replace")
        memory_maps = _PROCESS_MEMORY_MAPS_PATH.read_bytes()
    except OSError:
        return None
    return {
        **parse_process_status(status_text),
        "anonymous_executable_mapped_bytes": sum_anonymous_executable_bytes(memory_maps),
    }


def parse_process_status(status_text: str) -> dict[str, int]:
    figures: dict[str, int] = {}
    for line in status_text.splitlines():
        field_name, _, value = line.partition(":")
        report_key = _STATUS_FIELD_TO_REPORT_KEY.get(field_name)
        if report_key is not None:
            figures[report_key] = int(value.split()[0]) * _BYTES_PER_KIB
    return figures


def sum_anonymous_executable_bytes(memory_maps: bytes) -> int:
    total_bytes = 0
    for line in memory_maps.splitlines():
        columns = line.split(maxsplit=_MAPS_COLUMNS_OF_AN_UNNAMED_REGION)
        if len(columns) < _MAPS_COLUMNS_OF_AN_UNNAMED_REGION or b"x" not in columns[1]:
            continue
        region_is_named = len(columns) > _MAPS_COLUMNS_OF_AN_UNNAMED_REGION
        if region_is_named and not columns[-1].startswith(_NAMED_ANONYMOUS_REGION_PREFIX):
            continue
        start_address, _, end_address = columns[0].partition(b"-")
        total_bytes += int(end_address, 16) - int(start_address, 16)
    return total_bytes


__all__ = ["parse_process_status", "read_process_memory", "sum_anonymous_executable_bytes"]
