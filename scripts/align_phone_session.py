#!/usr/bin/env python3
"""Put phone chirp-lab recordings on tetra GPS time and write a merged calibration bundle.

    python scripts/align_phone_session.py day1/*/alignment_session.json --output-dir aligned/

Each session file names one tetra bundle and its phones; ``run_chirp_lab.py session``
writes it as ``alignment_session.json``
(``minimappr/calibration/phone_alignment/session_description.py``). Per session it
writes ``<name>_merged.zip`` and ``<name>_alignment.json``, where <name> is the
session file's folder. Sessions are independent: one that fails does not stop the rest.

A phone that cannot be aligned is left out with the reason; nothing is guessed.
"NOT CHECKED" marks a clock that one blocked direct sound or one wrong position
could shift unnoticed; its stated error allows for that.
In the merged bundle a phone that plays a sweep also hears it, at no distance, so
replay scores of "tetras plus phones" flatter; ``--phones-as-reference`` writes the
same truth with the phones left out of localization. The JSON report's
"tetras_and_other_phones" numbers never use the playing phone.

Exit status: 0 when every phone of every session was aligned, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from minimappr.calibration.phone_alignment.alignment_config import PhoneAlignmentConfig  # noqa: E402
from minimappr.calibration.phone_alignment.alignment_report import alignment_report, report_lines  # noqa: E402
from minimappr.calibration.phone_alignment.merged_bundle_writer import write_merged_bundle  # noqa: E402
from minimappr.calibration.phone_alignment.session_alignment import align_session  # noqa: E402
from minimappr.calibration.phone_alignment.session_description import load_session_file  # noqa: E402
from minimappr.calibration.phone_alignment.tetra_accuracy_report import tetra_accuracy_report  # noqa: E402
from minimappr.calibration.phone_alignment.tetra_receivers import load_tetra_bundle  # noqa: E402


def align_session_file(session_path: Path, output_directory: Path, *, phones_as_reference: bool) -> dict:
    """One session's report; raises ValueError or OSError with the reason when it cannot be aligned."""
    config = PhoneAlignmentConfig()
    name = session_path.resolve().parent.name
    merged_path, report_path = output_directory / f"{name}_merged.zip", output_directory / f"{name}_alignment.json"
    # An earlier run's result must not pass for this one's when this one fails.
    merged_path.unlink(missing_ok=True)
    report_path.unlink(missing_ok=True)
    bundle_path, entries = load_session_file(session_path)
    bundle = load_tetra_bundle(bundle_path)
    alignment = align_session(bundle, entries, config)
    merged = None
    if any(phone.clock_is_determined for phone in alignment.solution.phones.values()):
        merged = write_merged_bundle(bundle, alignment, merged_path, config, phones_as_reference=phones_as_reference)
    report = alignment_report(alignment, tetra_accuracy_report(alignment, config), merged)
    output_directory.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sessions", nargs="+", type=Path, help="alignment_session.json files")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--phones-as-reference", action="store_true", help="replay leaves the phones out of localization")
    arguments = parser.parse_args(argv)
    names = [path.resolve().parent.name for path in arguments.sessions]
    if len(set(names)) != len(names):
        parser.error("two sessions have the same folder name; their outputs would overwrite each other")
    complete = True
    for session_path, name in zip(arguments.sessions, names):
        print(f"== {name}")
        try:
            report = align_session_file(
                session_path, arguments.output_dir, phones_as_reference=arguments.phones_as_reference
            )
        except (ValueError, OSError) as exc:
            print(f"FAILED: {exc}")
            complete = False
            continue
        except Exception:  # a bug on one session must not cost the others
            print(f"FAILED on an unexpected error:\n{traceback.format_exc()}")
            complete = False
            continue
        for line in report_lines(report):
            print(line)
        aligned = report["phones"] and all(phone["clock_is_determined"] for phone in report["phones"].values())
        complete = complete and bool(aligned) and not report["unaligned_phones"]
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
