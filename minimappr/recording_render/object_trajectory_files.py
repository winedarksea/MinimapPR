"""Per-object trajectory files (JSON) and their flattened CSV/JSON download views.

One file per source: listener-frame + node-local direction samples
(``SourceDirectionSample``), activity intervals and, when the source was
linked to a live track, the site-ENU solves it came from
(``SourceTrajectoryPoint``). The ``trajectories`` download aggregates these
files through the session manifest.
"""

from __future__ import annotations

import csv
import io
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable, Sequence

from minimappr.core.source_trajectory import SourceTrajectoryPoint
from minimappr.core.source_trajectory_query import trajectory_point_distance_observed
from minimappr.object_render.types import SourceTrajectory

OBJECT_TRAJECTORY_FILE_KIND = "minimappr_object_trajectory"
OBJECT_TRAJECTORY_FILE_SCHEMA_VERSION = 1

TRAJECTORY_FRAME_LISTENER = "listener"
TRAJECTORY_FRAME_NODE_LOCAL = "node_local"
TRAJECTORY_FRAME_SITE = "site"

TRAJECTORY_CSV_COLUMNS: tuple[str, ...] = (
    "source_id",
    "track_id",
    "frame",
    "time_ns",
    "azimuth_deg",
    "elevation_deg",
    "distance_m",
    "distance_observed",
    "x_m",
    "y_m",
    "z_m",
)


class ObjectTrajectoryFileError(ValueError):
    """A per-object trajectory file is missing fields or has the wrong kind/version."""


def object_trajectory_document(
    trajectory: SourceTrajectory,
    site_points: Sequence[SourceTrajectoryPoint] = (),
) -> dict[str, Any]:
    return {
        "kind": OBJECT_TRAJECTORY_FILE_KIND,
        "schema_version": OBJECT_TRAJECTORY_FILE_SCHEMA_VERSION,
        "source_id": trajectory.source_id,
        "track_id": trajectory.track_id,
        "node_id": trajectory.node_id,
        "origin": trajectory.origin.value,
        "label": trajectory.label,
        "label_category": trajectory.label_category,
        "activity_intervals": [
            {"start_ns": interval.start_ns, "end_ns": interval.end_ns}
            for interval in trajectory.activity_intervals
        ],
        "direction_samples": [asdict(sample) for sample in trajectory.samples],
        "site_points": [
            {
                "time_ns": point.time_ns,
                "x_m": point.x_m,
                "y_m": point.y_m,
                "z_m": point.z_m,
                "horizontal_major_std_m": point.horizontal_major_std_m,
                "vertical_std_m": point.vertical_std_m,
                "reporting_node_id": point.reporting_node_id,
                "solve_origin": point.solve_origin,
                "range_projection_mode": point.range_projection_mode,
                # A bearing-projected solve sits at a prior range: only its direction is real.
                "distance_observed": trajectory_point_distance_observed(point),
            }
            for point in site_points
        ],
    }


def write_object_trajectory_file(
    trajectory: SourceTrajectory,
    trajectories_dir: Path,
    site_points: Sequence[SourceTrajectoryPoint] = (),
) -> Path:
    trajectories_dir = Path(trajectories_dir)
    trajectories_dir.mkdir(parents=True, exist_ok=True)
    path = trajectories_dir / f"{_file_safe(trajectory.source_id)}.trajectory.json"
    path.write_text(json.dumps(object_trajectory_document(trajectory, site_points), indent=2), encoding="utf-8")
    return path


def load_object_trajectory_document(path: Path) -> dict[str, Any]:
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ObjectTrajectoryFileError(f"{path}: not valid JSON ({exc})") from exc
    if not isinstance(document, dict) or document.get("kind") != OBJECT_TRAJECTORY_FILE_KIND:
        raise ObjectTrajectoryFileError(f"{path}: not an object trajectory file")
    if document.get("schema_version") != OBJECT_TRAJECTORY_FILE_SCHEMA_VERSION:
        raise ObjectTrajectoryFileError(f"{path}: unsupported schema_version {document.get('schema_version')!r}")
    for key in ("source_id", "direction_samples", "site_points"):
        if key not in document:
            raise ObjectTrajectoryFileError(f"{path}: missing {key}")
    return document


def trajectory_csv_rows(documents: Iterable[dict[str, Any]]) -> Iterable[dict[str, Any]]:
    """One row per listener, node-local and site sample (unused columns empty)."""
    for document in documents:
        source_id, track_id = document["source_id"], document.get("track_id")
        for sample in document["direction_samples"]:
            yield _polar_row(source_id, track_id, TRAJECTORY_FRAME_LISTENER, sample, "listener")
            yield _polar_row(source_id, track_id, TRAJECTORY_FRAME_NODE_LOCAL, sample, "node_local")
        for point in document["site_points"]:
            yield {
                "source_id": source_id,
                "track_id": track_id or "",
                "frame": TRAJECTORY_FRAME_SITE,
                "time_ns": point["time_ns"],
                "azimuth_deg": "",
                "elevation_deg": "",
                "distance_m": "",
                "distance_observed": point["distance_observed"],
                "x_m": point["x_m"],
                "y_m": point["y_m"],
                "z_m": point["z_m"],
            }


def trajectory_csv_text(documents: Iterable[dict[str, Any]]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(TRAJECTORY_CSV_COLUMNS), lineterminator="\n")
    writer.writeheader()
    for row in trajectory_csv_rows(documents):
        writer.writerow(row)
    return buffer.getvalue()


def _polar_row(source_id: str, track_id: str | None, frame: str, sample: dict, prefix: str) -> dict[str, Any]:
    return {
        "source_id": source_id,
        "track_id": track_id or "",
        "frame": frame,
        "time_ns": sample["time_ns"],
        "azimuth_deg": sample[f"{prefix}_azimuth_deg"],
        "elevation_deg": sample[f"{prefix}_elevation_deg"],
        "distance_m": sample[f"{prefix}_distance_m"],
        "distance_observed": sample["distance_observed"],
        "x_m": "",
        "y_m": "",
        "z_m": "",
    }


def _file_safe(identifier: str) -> str:
    # Source ids become file names inside the artifact dir; keep them inert.
    return "".join(character if character.isalnum() or character in "-_." else "_" for character in identifier)
