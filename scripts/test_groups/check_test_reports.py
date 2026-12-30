"""Fail a test group on a skip that is not listed with its reason.

A skipped test measures nothing and still reads as green, so every allowed skip
is written down in ``allowed_skips.txt``. Also fails when no test ran.
"""

from __future__ import annotations

import argparse
import fnmatch
import re
import sys
import xml.etree.ElementTree as ElementTree
from pathlib import Path

LIST_SEPARATOR = " | "
DATA_ABSENT_TAG = "data-absent"


def read_allowed_skips(path: Path) -> list[tuple[str, re.Pattern[str], bool]]:
    allowed = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        test_pattern, reason_pattern, *tags = (field.strip() for field in line.split(LIST_SEPARATOR))
        allowed.append((test_pattern, re.compile(reason_pattern), DATA_ABSENT_TAG in tags))
    return allowed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allowed-skips", type=Path, required=True)
    parser.add_argument("reports", type=Path, nargs="+")
    arguments = parser.parse_args()
    allowed = read_allowed_skips(arguments.allowed_skips)

    test_count = 0
    allowed_count = 0
    data_absent_count = 0
    unlisted: list[str] = []
    for report in arguments.reports:
        for case in ElementTree.parse(report).iter("testcase"):
            test_count += 1
            skipped = case.find("skipped")
            # An expected failure ran and is a recorded gap, not a skip.
            if skipped is None or skipped.get("type") == "pytest.xfail":
                continue
            test_id = f"{case.get('classname')}::{case.get('name')}"
            reason = skipped.get("message", "")
            matches = [
                data_absent
                for test_pattern, reason_pattern, data_absent in allowed
                if fnmatch.fnmatchcase(test_id, test_pattern) and reason_pattern.search(reason)
            ]
            if not matches:
                unlisted.append(f"{test_id}: {reason}")
                continue
            allowed_count += 1
            data_absent_count += any(matches)

    print(f"{test_count} tests, {allowed_count} listed skips, {len(unlisted)} unlisted skips")
    for line in unlisted:
        print(f"UNLISTED SKIP {line}")
    if data_absent_count:
        print(f"NOT A FULL RUN: {data_absent_count} tests skipped because recordings are not on this machine")
    if test_count == 0:
        print("no test ran")
    return 1 if unlisted or test_count == 0 else 0


if __name__ == "__main__":
    sys.exit(main())
