#!/usr/bin/env python3
"""Write a PDF of AprilTags (36h11) for calibrating a camera, one tag per sheet.

    python scripts/make_april_tag_sheets.py april_tags.pdf --count 6

The page is as narrow as A4 and as short as US Letter, so it prints unscaled on
both. Needs the ``effector`` extra (OpenCV) for the tag patterns.
"""

from __future__ import annotations

import argparse
from pathlib import Path

PAGE_WIDTH_MM = 210.0
PAGE_HEIGHT_MM = 279.0
POINTS_PER_MM = 72.0 / 25.4
# 6 code cells and a black border cell on each side. The detector also needs one
# white cell around that, which at 20 mm still fits the page.
TAG_CELLS = 8
DEFAULT_TAG_SIZE_MM = 160.0
LARGEST_TAG_SIZE_MM = 160.0
TAG_TOP_MM = 28.0
RULER_LENGTH_MM = 100.0
RULER_FROM_TOP_MM = 243.0


def _black_cells(tag_id: int) -> list[tuple[int, int]]:
    import cv2

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    picture = cv2.aruco.generateImageMarker(dictionary, tag_id, TAG_CELLS)
    return [(row, column) for row in range(TAG_CELLS) for column in range(TAG_CELLS) if picture[row, column] < 128]


def _rectangle(left_mm: float, top_mm: float, width_mm: float, height_mm: float) -> str:
    """A filled rectangle; PDF measures up from the bottom of the page."""
    bottom_mm = PAGE_HEIGHT_MM - top_mm - height_mm
    return " ".join(f"{value * POINTS_PER_MM:.4f}" for value in (left_mm, bottom_mm, width_mm, height_mm)) + " re"


def _text(left_mm: float, baseline_from_top_mm: float, size_points: int, text: str) -> str:
    x, y = left_mm * POINTS_PER_MM, (PAGE_HEIGHT_MM - baseline_from_top_mm) * POINTS_PER_MM
    return f"BT /F1 {size_points} Tf {x:.2f} {y:.2f} Td ({text}) Tj ET"


def _page(tag_id: int, tag_size_mm: float) -> bytes:
    cell_mm = tag_size_mm / TAG_CELLS
    left_mm = (PAGE_WIDTH_MM - tag_size_mm) / 2.0
    cells = [
        _rectangle(left_mm + column * cell_mm, TAG_TOP_MM + row * cell_mm, cell_mm, cell_mm)
        for row, column in _black_cells(tag_id)
    ]
    ruler_left_mm = (PAGE_WIDTH_MM - RULER_LENGTH_MM) / 2.0
    ruler = [
        _rectangle(ruler_left_mm, RULER_FROM_TOP_MM, RULER_LENGTH_MM, 0.4),
        _rectangle(ruler_left_mm, RULER_FROM_TOP_MM - 3, 0.4, 6),
        _rectangle(ruler_left_mm + RULER_LENGTH_MM - 0.4, RULER_FROM_TOP_MM - 3, 0.4, 6),
    ]
    labels = [
        _text(left_mm, 218, 20, f"Tag {tag_id}"),
        _text(left_mm, 226, 10, f"Black square: {tag_size_mm:g} mm. Mount this way up, flat, facing the camera."),
        _text(left_mm, 232, 10, "Measure the position and height of the CENTER of the black square."),
        _text(ruler_left_mm, 251, 10, f"This line must be {RULER_LENGTH_MM:g} mm. If not, print at 100% (actual size)."),
    ]
    # One path for all cells, so no hairlines show between neighbors.
    return "\n".join([*cells, *ruler, "f", *labels]).encode("ascii")


def april_tag_pdf(tag_ids: list[int], tag_size_mm: float = DEFAULT_TAG_SIZE_MM) -> bytes:
    size = f"{PAGE_WIDTH_MM * POINTS_PER_MM:.2f} {PAGE_HEIGHT_MM * POINTS_PER_MM:.2f}"
    page_numbers = [4 + 2 * index for index in range(len(tag_ids))]
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R /ViewerPreferences << /PrintScaling /None >> >>",
        f"<< /Type /Pages /Count {len(tag_ids)} /Kids [{' '.join(f'{n} 0 R' for n in page_numbers)}] >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for number, tag_id in zip(page_numbers, tag_ids):
        content = _page(tag_id, tag_size_mm)
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {size}] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {number + 1} 0 R >>".encode()
        )
        objects.append(f"<< /Length {len(content)} >>\nstream\n".encode() + content + b"\nendstream")
    document, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(document))
        document += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    table = "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    return document + (
        f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n{table}"
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{len(document)}\n%%EOF\n"
    ).encode()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--size-mm", type=float, default=DEFAULT_TAG_SIZE_MM, help="width of the black square")
    arguments = parser.parse_args()
    if not 0 < arguments.size_mm <= LARGEST_TAG_SIZE_MM:
        parser.error(f"--size-mm must be above 0 and at most {LARGEST_TAG_SIZE_MM:g}")
    if arguments.count < 1:
        parser.error("--count must be at least 1")
    arguments.output.write_bytes(april_tag_pdf(list(range(arguments.count)), arguments.size_mm))
    print(f"wrote {arguments.count} tags to {arguments.output}")


if __name__ == "__main__":
    main()
