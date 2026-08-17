from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any


CREATOR_UIDS = {
    "tico": "478406692",
    "mengxiaoxi": "625662374",
    "xiaoxiaoke": "3537113089837303",
    "xiguaba": "358751284",
    "yitong": "481631251",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def installed_yt_dlp(extra_path: Path | None) -> list[str]:
    environment = os.environ.copy()
    if extra_path:
        environment["PYTHONPATH"] = str(extra_path.resolve()) + os.pathsep + environment.get("PYTHONPATH", "")
    check = subprocess.run(
        [sys.executable, "-m", "yt_dlp", "--version"],
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if check.returncode != 0:
        raise SystemExit("yt-dlp is unavailable; install it or pass --yt-dlp-path")
    return [sys.executable, "-m", "yt_dlp"]


def metadata(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Download selected Bilibili source videos from an audited plan")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--sources-root", type=Path, required=True)
    parser.add_argument("--yt-dlp-path", type=Path)
    parser.add_argument("--max-downloads", type=int)
    args = parser.parse_args()

    command_prefix = installed_yt_dlp(args.yt_dlp_path)
    environment = os.environ.copy()
    if args.yt_dlp_path:
        environment["PYTHONPATH"] = str(args.yt_dlp_path.resolve()) + os.pathsep + environment.get("PYTHONPATH", "")
    selected = [row for row in read_jsonl(args.plan) if row.get("selection_status") == "selected"]
    if args.max_downloads is not None:
        selected = selected[: args.max_downloads]
    completed = 0
    skipped = 0
    failed = 0

    for index, row in enumerate(selected, 1):
        creator = str(row["creator_id"])
        bvid = str(row["bvid"])
        target_dir = args.sources_root / creator
        target_dir.mkdir(parents=True, exist_ok=True)
        video = target_dir / f"{bvid}.mp4"
        info = target_dir / f"{bvid}.info.json"
        if video.is_file() and info.is_file():
            print(f"[{index}/{len(selected)}] skip={creator}/{bvid} already_downloaded", flush=True)
            skipped += 1
            continue
        output_template = str(target_dir / "%(id)s.%(ext)s")
        command = [
            *command_prefix,
            "--no-playlist",
            "--no-warnings",
            "--write-info-json",
            "--concurrent-fragments",
            "1",
            "--http-chunk-size",
            "128K",
            "--retries",
            "15",
            "--fragment-retries",
            "15",
            "--merge-output-format",
            "mp4",
            "-f",
            "worstvideo[vcodec^=avc]+worstaudio/worstvideo+worstaudio/worst",
            "-o",
            output_template,
            f"https://www.bilibili.com/video/{bvid}",
        ]
        process = subprocess.run(command, env=environment)
        loaded = metadata(info) if process.returncode == 0 and video.is_file() else {}
        actual_uid = str(loaded.get("uploader_id") or "")
        if process.returncode == 0 and video.is_file() and info.is_file() and actual_uid == CREATOR_UIDS[creator]:
            completed += 1
            print(
                f"[{index}/{len(selected)}] downloaded={creator}/{bvid} "
                f"bytes={video.stat().st_size} uploader_id={actual_uid}",
                flush=True,
            )
        else:
            failed += 1
            if video.exists() and actual_uid and actual_uid != CREATOR_UIDS[creator]:
                video.unlink(missing_ok=True)
                info.unlink(missing_ok=True)
            print(
                f"[{index}/{len(selected)}] failed={creator}/{bvid} exit={process.returncode} "
                f"uploader_id={actual_uid or '<missing>'}",
                flush=True,
            )
    print(
        f"Download complete selected={len(selected)} downloaded={completed} skipped={skipped} failed={failed} "
        f"by_creator={dict(Counter(str(row['creator_id']) for row in selected))}"
    )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
