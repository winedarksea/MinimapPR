"""The one-line summary of what a housekeeping cycle removed."""

from __future__ import annotations

from typing import Any, Iterator

_REMOVED_COUNT_SUFFIXES = ("_deleted", "_cleared", "_removed")
_ERROR_COUNT_SUFFIX = "_errors"
# Sections whose count names do not say what they are about.
_LABEL_PREFIX_BY_SECTION = {
    "snippet_orphan_sweep": "snippet_",
    "speech_audio_orphan_sweep": "speech_",
    "effector_snapshots": "effector_snapshot_",
}


def describe_removed_data(cleanup_summary: dict[str, Any]) -> str | None:
    """``"track_updates=40 snippet_files=3"``, or None when the cycle removed nothing.

    Failed deletes are added to a line but do not cause one: they repeat every
    cycle until fixed, and each failed file already logs its own warning.
    """
    removed: dict[str, int] = {}
    errors = 0
    for section, name, count in _nonzero_counts(cleanup_summary, section=""):
        if name.endswith(_ERROR_COUNT_SUFFIX):
            errors += count
            continue
        suffix = next((suffix for suffix in _REMOVED_COUNT_SUFFIXES if name.endswith(suffix)), None)
        if section == "retention_cleanup":
            label = name  # plain table names
        elif suffix is None:
            continue  # scanned, found, cutoff_ns, ...
        else:
            label = _LABEL_PREFIX_BY_SECTION.get(section, "") + name.removesuffix(suffix)
        removed[label] = removed.get(label, 0) + count
    if not removed:
        return None
    if errors:
        removed["delete_errors"] = errors
    return " ".join(f"{label}={count}" for label, count in removed.items())


def _nonzero_counts(summary: dict[str, Any], *, section: str) -> Iterator[tuple[str, str, int]]:
    for name, value in summary.items():
        if isinstance(value, dict):
            yield from _nonzero_counts(value, section=name)
        elif isinstance(value, int) and not isinstance(value, bool) and value > 0:
            yield section, name, value
