#!/usr/bin/env python3
"""Count how long the clips given to YAMNet really were, from a server database (opened read-only).

Every localized detection stores ``drone_head:frame_count``: the drone head
runs on YAMNet's output, so this is the number of 0.96 s patches YAMNet scored.
The omni scanner and the smoke-alarm detector do not run YAMNet.

    python scripts/bench/yamnet_clip_length_weights.py live.db --days 30 > weights.json
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter
from pathlib import Path

PATCH_COUNT_FEATURE = "drone_head:frame_count"
NANOSECONDS_PER_DAY = 86_400 * 1_000_000_000


def count_clips_by_patch_count(database_path: Path, days: float) -> dict[str, int]:
    connection = sqlite3.connect(f"{database_path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        newest_ns = connection.execute("SELECT max(timestamp_ns) FROM detections").fetchone()[0] or 0
        rows = connection.execute(
            "SELECT feature_summary_json FROM detections WHERE timestamp_ns > ?",
            (newest_ns - int(days * NANOSECONDS_PER_DAY),),
        )
        counts: Counter[int] = Counter()
        for (feature_summary_json,) in rows:
            patch_count = json.loads(feature_summary_json or "{}").get(PATCH_COUNT_FEATURE)
            if patch_count:
                counts[int(patch_count)] += 1
    finally:
        connection.close()
    return {str(patch_count): count for patch_count, count in sorted(counts.items())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("database", type=Path)
    parser.add_argument("--days", type=float, default=30.0)
    args = parser.parse_args()
    print(json.dumps(count_clips_by_patch_count(args.database, args.days)))


if __name__ == "__main__":
    main()
