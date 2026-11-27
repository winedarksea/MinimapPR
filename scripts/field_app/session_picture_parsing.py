"""Parse the ``SESSION_PICTURE <json>`` dumpsys line into plain records.

This is the only module that knows the JSON shape, so a contract change on
the phone side (FFI ``FieldSessionPicture`` -> Phase D dumpsys line) is a
one-file edit here. Every lookup is defensive: snake_case or camelCase keys,
missing optional fields become ``None``, and session times are accepted in
ns, ms or s. The expected shape is documented in
``docs/field_mode_progress/app_skeleton_C.md``.

Session time is the host phone's CLOCK_MONOTONIC (``System.nanoTime``), the
clock every ``FieldMeshDevice`` call takes; joiners run the host's clock via
``SessionClockAlignment``. It shares no epoch with any wall clock.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

SESSION_PICTURE_PREFIX = "SESSION_PICTURE"
SYNC_STATUS_PREFIX = "SYNC_STATUS"
DUMPSYS_STATUS_LINE_PATTERN = re.compile(r"^(SESSION_PICTURE|SYNC_STATUS) (\{.*\})\s*$")
NANOSECONDS_PER_SECOND = 1e9
MILLISECONDS_PER_SECOND = 1e3
# Accepted spellings of a session timestamp, by unit divisor to seconds.
SESSION_TIME_KEYS_WITH_DIVISOR = (
    ("session_time_ns", NANOSECONDS_PER_SECOND),
    ("session_ns", NANOSECONDS_PER_SECOND),
    ("session_time_ms", MILLISECONDS_PER_SECOND),
    ("session_ms", MILLISECONDS_PER_SECOND),
    ("session_time_s", 1.0),
)


def _camel_case(snake_name: str) -> str:
    head, *rest = snake_name.split("_")
    return head + "".join(part.capitalize() for part in rest)


def lookup(record: dict, *names: str, default=None):
    """First present key among ``names`` and their camelCase spellings."""
    for name in names:
        for key in (name, _camel_case(name)):
            if key in record and record[key] is not None:
                return record[key]
    return default


def _optional_float(value) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _optional_int(value) -> int | None:
    try:
        return None if value is None else int(value)
    except (TypeError, ValueError):
        return None


def session_time_s(record: dict, keys_with_divisor=SESSION_TIME_KEYS_WITH_DIVISOR) -> float | None:
    for name, divisor in keys_with_divisor:
        value = _optional_float(lookup(record, name))
        if value is not None:
            return value / divisor
    return None


@dataclass(frozen=True)
class PictureNode:
    node_id: int
    east_m: float | None
    north_m: float | None


# Session times are re-derived on every pull from refitted clock models, and
# host and joiner can disagree by a few ms, so no time may be part of an
# identity key: the same detection or bearing would split across pulls.


@dataclass(frozen=True)
class PictureDetection:
    node_id: int | None
    local_sequence: int | None
    label_id: int | None
    score: float | None
    common_name: str | None
    scientific_name: str | None
    session_time_s: float | None  # first sample of the classified window

    def deduplication_key(self) -> tuple:
        # One detection appears in every pull until it ages out of the rolling
        # list, and in both phones' mirrored pictures; (node, sequence) is the
        # identity the originating phone assigned it.
        return (self.node_id, self.local_sequence)


@dataclass(frozen=True)
class PictureCoupleBearing:
    call_id: int | None
    host_node_id: int | None  # call ids are allocated per host session
    node_a: int | None
    node_b: int | None
    tdoa_s: float | None
    tdoa_sigma_s: float | None
    baseline_m: float | None
    cone_angle_rad: float | None
    cone_sigma_rad: float | None
    nearer_node: int | None
    label_id: int | None
    session_time_s: float | None  # centre of the call, not a window start

    def deduplication_key(self) -> tuple:
        return (self.host_node_id, self.call_id)


@dataclass(frozen=True)
class ClassifierHealth:
    state: str | None
    model_loaded: bool | None
    windows_accepted: int | None
    windows_classified: int | None
    windows_dropped: int | None
    windows_skipped_unavailable: int | None
    windows_failed: int | None
    latency_ms_last: float | None
    latency_ms_mean: float | None
    latency_ms_max: float | None


@dataclass(frozen=True)
class SessionPicture:
    self_node_id: int | None
    session_time_s: float | None
    nodes: list[PictureNode] = field(default_factory=list)
    entity_count: int = 0
    couple_bearings: list[PictureCoupleBearing] = field(default_factory=list)
    recent_detections: list[PictureDetection] = field(default_factory=list)
    classifier: ClassifierHealth | None = None
    seam: SeamCounters | None = None
    host_node_id: int | None = None


def parse_detection(record: dict) -> PictureDetection:
    return PictureDetection(
        node_id=_optional_int(lookup(record, "node_id", "node")),
        local_sequence=_optional_int(lookup(record, "local_sequence")),
        label_id=_optional_int(lookup(record, "label_id", "label_index")),
        score=_optional_float(lookup(record, "score", "confidence")),
        common_name=lookup(record, "common_name", "label", "label_name", "species"),
        scientific_name=lookup(record, "scientific_name"),
        session_time_s=session_time_s(record),
    )


def parse_couple_bearing(record: dict, host_node_id: int | None = None) -> PictureCoupleBearing:
    return PictureCoupleBearing(
        call_id=_optional_int(lookup(record, "call_id")),
        host_node_id=host_node_id,
        node_a=_optional_int(lookup(record, "node_a")),
        node_b=_optional_int(lookup(record, "node_b")),
        tdoa_s=_optional_float(lookup(record, "tdoa_s")),
        tdoa_sigma_s=_optional_float(lookup(record, "tdoa_sigma_s")),
        baseline_m=_optional_float(lookup(record, "baseline_m")),
        cone_angle_rad=_optional_float(lookup(record, "cone_angle_rad")),
        cone_sigma_rad=_optional_float(lookup(record, "cone_sigma_rad")),
        nearer_node=_optional_int(lookup(record, "nearer_node", "nearer_node_id")),
        label_id=_optional_int(lookup(record, "label_id")),
        session_time_s=session_time_s(record),
    )


def parse_classifier_health(record: dict | None) -> ClassifierHealth | None:
    if not isinstance(record, dict):
        return None
    return ClassifierHealth(
        state=lookup(record, "state"),
        model_loaded=lookup(record, "model_loaded"),
        windows_accepted=_optional_int(lookup(record, "windows_accepted")),
        windows_classified=_optional_int(lookup(record, "windows_classified")),
        windows_dropped=_optional_int(lookup(record, "windows_dropped", "dropped_windows")),
        windows_skipped_unavailable=_optional_int(lookup(record, "windows_skipped_unavailable")),
        windows_failed=_optional_int(lookup(record, "windows_failed")),
        latency_ms_last=_optional_float(lookup(record, "latency_ms_last", "last_latency_ms")),
        latency_ms_mean=_optional_float(lookup(record, "latency_ms_mean", "mean_latency_ms")),
        latency_ms_max=_optional_float(lookup(record, "latency_ms_max", "max_latency_ms")),
    )


@dataclass(frozen=True)
class SeamCounters:
    """This phone's Stage-1 → classification seam: separates "nothing
    triggered" from "classified, nothing found"."""

    stage1_triggers_opened: int | None
    stage1_onsets: int | None
    windows_announced: int | None
    windows_on_duty: int | None
    detections_reported: int | None
    reports_rejected_not_in_session: int | None


SEAM_COUNTER_NAMES = tuple(SeamCounters.__dataclass_fields__)


def parse_seam_counters(record: dict | None) -> SeamCounters | None:
    if not isinstance(record, dict):
        return None
    return SeamCounters(**{name: _optional_int(lookup(record, name)) for name in SEAM_COUNTER_NAMES})


def _records(container: dict, *names: str) -> list[dict]:
    value = lookup(container, *names, default=[])
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def parse_session_picture(payload: dict, sync_status: dict | None = None) -> SessionPicture:
    """``sync_status`` supplies ``node_id`` and a ``shell.classifier`` block
    when the picture itself lacks them."""
    sync_status = sync_status or {}
    shell_extras = sync_status.get("shell") if isinstance(sync_status.get("shell"), dict) else {}
    classifier_record = lookup(payload, "classifier") or shell_extras.get("classifier")
    self_node_id = _optional_int(lookup(payload, "self_node_id", "node_id"))
    if self_node_id is None:
        self_node_id = _optional_int(sync_status.get("node_id"))
    host_node_id = _optional_int(lookup(payload, "host_node_id"))
    return SessionPicture(
        self_node_id=self_node_id,
        host_node_id=host_node_id,
        session_time_s=session_time_s(payload),
        nodes=[
            PictureNode(
                node_id=_optional_int(lookup(node, "node_id")),
                east_m=_optional_float(lookup(node, "east_m")),
                north_m=_optional_float(lookup(node, "north_m")),
            )
            for node in _records(payload, "nodes")
        ],
        entity_count=len(_records(payload, "entities")),
        couple_bearings=[parse_couple_bearing(item, host_node_id) for item in _records(payload, "couple_bearings")],
        recent_detections=[parse_detection(item) for item in _records(payload, "recent_detections", "detections")],
        classifier=parse_classifier_health(classifier_record),
        seam=parse_seam_counters(lookup(payload, "seam")),
    )


def extract_status_lines(dumpsys_output: str) -> dict[str, dict]:
    """``{"SESSION_PICTURE": {...}, "SYNC_STATUS": {...}}`` from dumpsys text
    (mirrors chirp_lab_devices.service_status, plus SESSION_PICTURE)."""
    statuses: dict[str, dict] = {}
    for line in dumpsys_output.splitlines():
        match = DUMPSYS_STATUS_LINE_PATTERN.match(line.strip())
        if match:
            try:
                statuses[match.group(1)] = json.loads(match.group(2))
            except json.JSONDecodeError:
                continue
    return statuses
