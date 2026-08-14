from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mental_vlm.media import find_media_tool


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def stream_types(video: Path) -> set[str]:
    ffprobe = find_media_tool("ffprobe")
    if not ffprobe:
        raise RuntimeError("ffprobe is required")
    result = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "stream=codec_type", "-of", "json", str(video)],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return {str(row.get("codec_type")) for row in json.loads(result.stdout).get("streams", [])}


def hard_scene_changes(video: Path, start: float, end: float, sample_fps: float = 4.0) -> list[dict[str, float]]:
    capture = cv2.VideoCapture(str(video))
    previous = None
    changes: list[dict[str, float]] = []
    step = 1.0 / sample_fps
    stamp = start
    while stamp < end:
        capture.set(cv2.CAP_PROP_POS_MSEC, stamp * 1000.0)
        ok, frame = capture.read()
        if not ok:
            stamp += step
            continue
        small = cv2.resize(frame, (160, 90))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if previous is not None:
            difference = float(cv2.absdiff(previous, gray).mean()) / 255.0
            if difference >= 0.28:
                changes.append({"seconds": round(stamp, 2), "difference": round(difference, 3)})
        previous = gray
        stamp += step
    capture.release()
    return changes


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit approved interaction candidate continuity")
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    candidates = {str(row["candidate_id"]): row for row in read_jsonl(args.candidates)}
    decisions = json.loads(args.decisions.read_text(encoding="utf-8"))
    approved = [str(value) for value in decisions.get("approved_candidate_ids", [])]
    missing = [candidate_id for candidate_id in approved if candidate_id not in candidates]
    if missing:
        raise SystemExit(f"Approved candidate IDs not found: {missing}")

    rows = []
    for index, candidate_id in enumerate(approved, 1):
        candidate = candidates[candidate_id]
        source = args.data_root / str(candidate["source_file"])
        start = float(candidate["proposed_start_sec"])
        end = float(candidate["proposed_end_sec"])
        streams = stream_types(source)
        changes = hard_scene_changes(source, start, end)
        row = {
            "candidate_id": candidate_id,
            "source_exists": source.is_file(),
            "has_video": "video" in streams,
            "has_audio": "audio" in streams,
            "hard_scene_changes": changes,
            "continuity_status": "needs_video_review" if changes else "passed_automatic_check",
        }
        rows.append(row)
        print(
            f"[{index}/{len(approved)}] {candidate_id} streams={sorted(streams)} hard_changes={len(changes)}",
            flush=True,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    print(f"Wrote {len(rows)} continuity audit rows to {args.output}")


if __name__ == "__main__":
    main()
