from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def tile(path: Path, label: str, width: int = 900, image_height: int = 240) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        image = np.zeros((image_height, width, 3), dtype=np.uint8)
    scale = min(width / image.shape[1], image_height / image.shape[0])
    resized = cv2.resize(image, (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))))
    canvas = np.full((image_height + 46, width, 3), 245, dtype=np.uint8)
    x = (width - resized.shape[1]) // 2
    y = (image_height - resized.shape[0]) // 2
    canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    cv2.putText(
        canvas,
        label,
        (12, image_height + 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (10, 10, 10),
        1,
        cv2.LINE_AA,
    )
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Build labeled candidate review sheets")
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--per-sheet", type=int, default=8)
    parser.add_argument("--columns", type=int, default=2)
    parser.add_argument("--decisions", type=Path)
    args = parser.parse_args()

    rows = read_jsonl(args.candidates)
    if args.decisions:
        decisions = json.loads(args.decisions.read_text(encoding="utf-8"))
        approved = {str(value) for value in decisions.get("approved_candidate_ids", [])}
        rows = [row for row in rows if str(row["candidate_id"]) in approved]
    root = args.candidates.parent
    args.output_dir.mkdir(parents=True, exist_ok=True)
    by_creator: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_creator[str(row["creator_id"])].append(row)

    for creator, creator_rows in sorted(by_creator.items()):
        for page_start in range(0, len(creator_rows), args.per_sheet):
            page = creator_rows[page_start : page_start + args.per_sheet]
            tiles = []
            for row in page:
                label = (
                    f"{row['candidate_id']}  "
                    f"{row['proposed_start_sec']:.1f}-{row['proposed_end_sec']:.1f}s"
                )
                tiles.append(tile(root / str(row["contact_sheet"]), label))
            blank = np.full_like(tiles[0], 245)
            while len(tiles) % args.columns:
                tiles.append(blank.copy())
            grid_rows = [cv2.hconcat(tiles[index : index + args.columns]) for index in range(0, len(tiles), args.columns)]
            sheet = cv2.vconcat(grid_rows)
            page_number = page_start // args.per_sheet + 1
            output = args.output_dir / f"{creator}_{page_number:02d}.jpg"
            cv2.imwrite(str(output), sheet)
            print(f"Wrote {output} with {len(page)} candidates")


if __name__ == "__main__":
    main()
