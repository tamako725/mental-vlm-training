from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent, suffix=".tmp")
    temporary = Path(handle.name)
    try:
        with handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def next_numbers(rows: list[dict[str, Any]]) -> dict[str, int]:
    maximum: dict[str, int] = defaultdict(int)
    for row in rows:
        clip_id = str(row.get("clip_id") or "")
        match = re.fullmatch(r"(.+)_([0-9]+)", clip_id)
        if match:
            maximum[match.group(1)] = max(maximum[match.group(1)], int(match.group(2)))
    return {creator: number + 1 for creator, number in maximum.items()}


def format_stamp(seconds: float) -> str:
    return f"{seconds:06.1f}".replace(".", "p")


def source_info(data_root: Path, creator: str, bvid: str) -> dict[str, Any]:
    path = data_root / "sources" / creator / f"{bvid}.info.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def upload_date(value: Any) -> str:
    raw = str(value or "")
    if re.fullmatch(r"\d{8}", raw):
        return datetime.strptime(raw, "%Y%m%d").strftime("%Y-%m-%d")
    return raw


def main() -> None:
    parser = argparse.ArgumentParser(description="Promote fully audited staged candidates into formal clips and manifest")
    parser.add_argument("--staging-manifest", type=Path, required=True)
    parser.add_argument("--staging-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--apply", action="store_true", help="Without this flag, only print the promotion plan")
    args = parser.parse_args()

    manifest_path = args.data_root / "manifest.jsonl"
    existing = read_jsonl(manifest_path)
    staged = [row for row in read_jsonl(args.staging_manifest) if row.get("staging_status") == "passed"]
    existing_windows = {
        (
            str(row.get("creator_id")),
            str(row.get("bvid")),
            round(float(row.get("source_start_sec") or 0.0), 2),
            round(float(row.get("source_end_sec") or 0.0), 2),
        )
        for row in existing
    }
    staged = [
        row
        for row in staged
        if (
            str(row["creator_id"]),
            str(row["bvid"]),
            round(float(row["proposed_start_sec"]), 2),
            round(float(row["proposed_end_sec"]), 2),
        )
        not in existing_windows
    ]
    numbers = next_numbers(existing)
    creator_names = {
        str(row["creator_id"]): str(row.get("creator_name") or row["creator_id"])
        for row in existing
    }
    planned: list[tuple[Path, Path, dict[str, Any]]] = []
    for row in staged:
        creator = str(row["creator_id"])
        number = numbers.get(creator, 1)
        numbers[creator] = number + 1
        clip_id = f"{creator}_{number:03d}"
        start = float(row["proposed_start_sec"])
        end = float(row["proposed_end_sec"])
        bvid = str(row["bvid"])
        filename = f"{clip_id}_{bvid}_{format_stamp(start)}_{format_stamp(end)}.mp4"
        source = args.staging_root / str(row["staged_file"])
        target = args.data_root / "clips" / creator / filename
        info = source_info(args.data_root, creator, bvid)
        record = {
            "clip_id": clip_id,
            "creator_id": creator,
            "creator_name": creator_names.get(creator) or str(info.get("uploader") or creator),
            "bvid": bvid,
            "source_url": str(row.get("source_url") or info.get("webpage_url") or f"https://www.bilibili.com/video/{bvid}"),
            "source_title": str(row.get("source_title") or info.get("title") or ""),
            "source_upload_date": upload_date(info.get("upload_date")),
            "source_start_sec": start,
            "source_end_sec": end,
            "clip_duration_sec": round(float(row["actual_duration_sec"]), 3),
            "file": target.relative_to(args.data_root).as_posix(),
            "visual_review": "passed",
            "av_stream_check": "passed",
            "audio_content_review": "pending",
            "review_provenance": "yolo_face_gate_plus_codex_contact_sheet_and_continuity_audit",
        }
        if not source.is_file():
            raise SystemExit(f"Staged source missing: {source}")
        if target.exists():
            raise SystemExit(f"Refuse to overwrite existing formal clip: {target}")
        planned.append((source, target, record))

    counts: dict[str, int] = defaultdict(int)
    for _, _, record in planned:
        counts[str(record["creator_id"])] += 1
    print(f"Promotion plan: new={len(planned)} by_creator={dict(counts)} existing={len(existing)} final={len(existing)+len(planned)}")
    if not args.apply:
        return
    copied: list[Path] = []
    try:
        for source, target, _ in planned:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            copied.append(target)
        write_jsonl_atomic(manifest_path, [*existing, *(record for _, _, record in planned)])
    except Exception:
        for target in copied:
            target.unlink(missing_ok=True)
        raise
    print(f"Promoted {len(planned)} clips and atomically updated {manifest_path}")


if __name__ == "__main__":
    main()
