from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mental_vlm.media import extract_video_segment, find_media_tool, video_duration_seconds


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage visually approved candidates without changing the formal manifest")
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--continuity-audit", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    candidates = {str(row["candidate_id"]): row for row in read_jsonl(args.candidates)}
    decisions = json.loads(args.decisions.read_text(encoding="utf-8"))
    audit = {str(row["candidate_id"]): row for row in read_jsonl(args.continuity_audit)}
    accepted_continuity_statuses = {"passed_automatic_check", "passed_manual_review"}
    selected = [
        candidate_id
        for candidate_id in decisions.get("approved_candidate_ids", [])
        if audit.get(str(candidate_id), {}).get("continuity_status") in accepted_continuity_statuses
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    staging_rows: list[dict[str, Any]] = []

    for index, candidate_id in enumerate(selected, 1):
        candidate = candidates[str(candidate_id)]
        source = args.data_root / str(candidate["source_file"])
        target = args.output_dir / str(candidate["creator_id"]) / f"{candidate_id}.mp4"
        start = float(candidate["proposed_start_sec"])
        end = float(candidate["proposed_end_sec"])
        extract_video_segment(source, target, start, end)
        actual_duration = video_duration_seconds(target)
        streams = stream_types(target)
        expected_duration = end - start
        row = {
            **candidate,
            "staged_file": target.relative_to(args.output_dir).as_posix(),
            "actual_duration_sec": round(actual_duration, 3),
            "duration_error_sec": round(abs(actual_duration - expected_duration), 3),
            "has_video": "video" in streams,
            "has_audio": "audio" in streams,
            "staging_status": (
                "passed"
                if "video" in streams and "audio" in streams and abs(actual_duration - expected_duration) <= 0.35
                else "failed"
            ),
        }
        staging_rows.append(row)
        print(
            f"[{index}/{len(selected)}] {candidate_id} status={row['staging_status']} "
            f"duration={actual_duration:.2f}s streams={sorted(streams)}",
            flush=True,
        )

    manifest = args.output_dir / "staging_manifest.jsonl"
    manifest.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in staging_rows),
        encoding="utf-8",
    )
    failures = [row for row in staging_rows if row["staging_status"] != "passed"]
    print(f"Staged {len(staging_rows)} clips; failures={len(failures)}; manifest={manifest}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
