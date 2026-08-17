from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2

ROOT = Path(__file__).resolve().parents[1]
YOLO_CONFIG_ROOT = Path(tempfile.gettempdir()) / "mental_vlm_ultralytics"
YOLO_CONFIG_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(YOLO_CONFIG_ROOT))

from ultralytics import YOLO


DEFAULT_DATA_ROOT = ROOT / "data" / "real_interaction_clips"
DEFAULT_MODEL = ROOT.parent / "model_cache" / "yolov8n.pt"
PERSON_CLASS = 0
ANIMAL_CLASSES = {15, 16}  # COCO cat, dog


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def source_id(path: Path) -> str:
    return path.stem.split(".", 1)[0]


def used_intervals(manifest_path: Path) -> dict[str, list[tuple[float, float]]]:
    intervals: dict[str, list[tuple[float, float]]] = defaultdict(list)
    if not manifest_path.is_file():
        return intervals
    for row in read_jsonl(manifest_path):
        bvid = str(row.get("bvid") or "")
        if bvid:
            intervals[bvid].append(
                (float(row.get("source_start_sec") or 0.0), float(row.get("source_end_sec") or 0.0))
            )
    return intervals


def overlaps(start: float, end: float, intervals: list[tuple[float, float]], margin: float = 1.0) -> bool:
    return any(start < existing_end + margin and end > existing_start - margin for existing_start, existing_end in intervals)


def visible_faces(face_detector: Any | None, frame: Any) -> list[dict[str, float]]:
    if face_detector is None:
        return []
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    boxes = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(28, 28),
    )
    height, width = frame.shape[:2]
    frame_area = float(height * width)
    return [
        {
            "x1": float(x),
            "y1": float(y),
            "x2": float(x + w),
            "y2": float(y + h),
            "area_ratio": round(float(w * h) / frame_area, 4),
        }
        for x, y, w, h in boxes
        if float(w * h) / frame_area >= 0.002
    ]


def face_matches_person(face: dict[str, float], person: dict[str, float]) -> bool:
    center_x = (face["x1"] + face["x2"]) / 2.0
    center_y = (face["y1"] + face["y2"]) / 2.0
    return (
        person["x1"] <= center_x <= person["x2"]
        and person["y1"] <= center_y <= person["y2"]
    )


def detect_hit(
    model: YOLO,
    face_detector: Any | None,
    frame: Any,
    confidence: float,
    interaction_type: str,
) -> tuple[bool, dict[str, Any]]:
    height, width = frame.shape[:2]
    frame_area = float(height * width)
    result = model.predict(frame, conf=confidence, verbose=False, imgsz=640)[0]
    people: list[dict[str, float]] = []
    animals: list[dict[str, float]] = []
    for box in result.boxes:
        class_id = int(box.cls.item())
        score = float(box.conf.item())
        x1, y1, x2, y2 = (float(value) for value in box.xyxy[0].tolist())
        area_ratio = max(0.0, x2 - x1) * max(0.0, y2 - y1) / frame_area
        height_ratio = max(0.0, y2 - y1) / float(height)
        item = {
            "confidence": round(score, 3),
            "area_ratio": round(area_ratio, 4),
            "height_ratio": round(height_ratio, 4),
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
        }
        # Reject tiny/background people; torso or full-body appearances still pass.
        if class_id == PERSON_CLASS and area_ratio >= 0.025 and height_ratio >= 0.22:
            people.append(item)
        elif class_id in ANIMAL_CLASSES and area_ratio >= 0.004:
            animals.append(item)
    faces = visible_faces(face_detector, frame)
    matched_faces = [face for face in faces if any(face_matches_person(face, person) for person in people)]
    if interaction_type == "child":
        hit = bool(len(people) >= 2 and (matched_faces or face_detector is None) or len(faces) >= 2)
    else:
        hit = bool(people and animals and matched_faces)
    return hit, {
        "people": people,
        "animals": animals,
        "visible_faces": matched_faces,
    }


def merge_hits(times: list[float], max_gap: float) -> list[tuple[float, float]]:
    if not times:
        return []
    groups: list[list[float]] = [[times[0]]]
    for stamp in times[1:]:
        if stamp - groups[-1][-1] <= max_gap:
            groups[-1].append(stamp)
        else:
            groups.append([stamp])
    return [(group[0], group[-1]) for group in groups]


def normalize_window(
    hit_start: float,
    hit_end: float,
    duration: float,
    min_duration: float,
    max_duration: float,
    padding: float,
) -> tuple[float, float] | None:
    start = max(0.0, hit_start - padding)
    end = min(duration, hit_end + padding)
    if end - start < min_duration:
        missing = min_duration - (end - start)
        start = max(0.0, start - missing / 2.0)
        end = min(duration, end + missing / 2.0)
        if end - start < min_duration:
            if start <= 0.01:
                end = min(duration, min_duration)
            elif end >= duration - 0.01:
                start = max(0.0, duration - min_duration)
    if end - start < min_duration - 0.05:
        return None
    if end - start > max_duration:
        midpoint = (hit_start + hit_end) / 2.0
        start = max(0.0, midpoint - max_duration / 2.0)
        end = min(duration, start + max_duration)
        start = max(0.0, end - max_duration)
    return round(start, 2), round(end, 2)


def read_frame(capture: cv2.VideoCapture, seconds: float) -> Any | None:
    capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, seconds) * 1000.0)
    ok, frame = capture.read()
    return frame if ok else None


def write_contact_sheet(video: Path, start: float, end: float, output: Path) -> None:
    capture = cv2.VideoCapture(str(video))
    stamps = [start + (end - start) * ratio for ratio in (0.15, 0.5, 0.85)]
    frames = [read_frame(capture, stamp) for stamp in stamps]
    capture.release()
    frames = [frame for frame in frames if frame is not None]
    if not frames:
        return
    target_height = 240
    resized = [cv2.resize(frame, (round(frame.shape[1] * target_height / frame.shape[0]), target_height)) for frame in frames]
    sheet = cv2.hconcat(resized)
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), sheet)


def source_metadata(video: Path) -> dict[str, Any]:
    info_path = video.with_suffix(".info.json")
    if not info_path.is_file():
        return {}
    return json.loads(info_path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Propose human-cat/dog interaction windows for review")
    parser.add_argument("--sources-root", type=Path, default=DEFAULT_DATA_ROOT / "sources")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_DATA_ROOT / "manifest.jsonl")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--creator", action="append", default=[])
    parser.add_argument("--source-id", action="append", default=[])
    parser.add_argument(
        "--source-id-file",
        type=Path,
        action="append",
        default=[],
        help="Text file containing one source BV ID per line; may be repeated.",
    )
    parser.add_argument("--sample-interval", type=float, default=2.0)
    parser.add_argument("--max-gap", type=float, default=4.5)
    parser.add_argument("--min-duration", type=float, default=8.0)
    parser.add_argument("--max-duration", type=float, default=20.0)
    parser.add_argument("--padding", type=float, default=2.0)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--interaction-type", choices=("pet", "child"), default="pet")
    parser.add_argument("--max-per-source", type=int, default=5)
    parser.add_argument("--limit-sources", type=int)
    args = parser.parse_args()

    if not args.model.is_file():
        raise SystemExit(f"YOLO model not found: {args.model}")
    creators = set(args.creator)
    videos = sorted(args.sources_root.glob("*/*.mp4"))
    if creators:
        videos = [video for video in videos if video.parent.name in creators]
    source_ids = set(args.source_id)
    for source_id_file in args.source_id_file:
        source_ids.update(
            line.strip()
            for line in source_id_file.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        )
    if source_ids:
        videos = [video for video in videos if source_id(video) in source_ids]
    if args.limit_sources is not None:
        videos = videos[: args.limit_sources]
    if not videos:
        raise SystemExit("No source videos found")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    contacts = args.output_dir / "contact_sheets"
    candidates_path = args.output_dir / "candidates.jsonl"
    existing = used_intervals(args.manifest)
    model = YOLO(str(args.model))
    face_detector = None
    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        face_detector = cv2.CascadeClassifier(str(cascade_path))
        if face_detector.empty():
            face_detector = None
    candidates: list[dict[str, Any]] = []

    for video_index, video in enumerate(videos, 1):
        bvid = source_id(video)
        metadata = source_metadata(video)
        capture = cv2.VideoCapture(str(video))
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        duration = frames / fps if fps > 0 else float(metadata.get("duration") or 0.0)
        hit_times: list[float] = []
        evidence: dict[float, dict[str, Any]] = {}
        for step in range(max(1, int(math.ceil(duration / args.sample_interval)))):
            stamp = min(max(0.0, duration - 0.05), step * args.sample_interval)
            frame = read_frame(capture, stamp)
            if frame is None:
                continue
            hit, details = detect_hit(
                model,
                face_detector,
                frame,
                args.confidence,
                args.interaction_type,
            )
            if hit:
                hit_times.append(round(stamp, 2))
                evidence[round(stamp, 2)] = details
        capture.release()

        accepted_for_source = 0
        for hit_start, hit_end in merge_hits(hit_times, args.max_gap):
            window = normalize_window(
                hit_start,
                hit_end,
                duration,
                args.min_duration,
                args.max_duration,
                args.padding,
            )
            if window is None or overlaps(*window, existing.get(bvid, [])):
                continue
            start, end = window
            candidate_id = f"{video.parent.name}_{bvid}_{round(start * 10):06d}_{round(end * 10):06d}"
            contact_path = contacts / f"{candidate_id}.jpg"
            write_contact_sheet(video, start, end, contact_path)
            hits = [stamp for stamp in hit_times if start <= stamp <= end]
            candidates.append(
                {
                    "candidate_id": candidate_id,
                    "creator_id": video.parent.name,
                    "bvid": bvid,
                    "source_file": video.relative_to(args.sources_root.parent).as_posix(),
                    "source_url": metadata.get("webpage_url") or f"https://www.bilibili.com/video/{bvid}",
                    "source_title": metadata.get("title") or "",
                    "source_duration_sec": round(duration, 2),
                    "interaction_type": args.interaction_type,
                    "proposed_start_sec": start,
                    "proposed_end_sec": end,
                    "proposed_duration_sec": round(end - start, 2),
                    "cooccurrence_hits": hits,
                    "max_person_confidence": max(
                        (person["confidence"] for stamp in hits for person in evidence[stamp]["people"]),
                        default=0.0,
                    ),
                    "max_animal_confidence": max(
                        (animal["confidence"] for stamp in hits for animal in evidence[stamp]["animals"]),
                        default=0.0,
                    ),
                    "contact_sheet": contact_path.relative_to(args.output_dir).as_posix(),
                    "review_status": "pending",
                }
            )
            # Prevent overlapping proposals from the same source in this run.
            existing[bvid].append((start, end))
            accepted_for_source += 1
            if accepted_for_source >= args.max_per_source:
                break
        print(
            f"[{video_index}/{len(videos)}] creator={video.parent.name} bvid={bvid} "
            f"duration={duration:.1f}s hits={len(hit_times)} candidates={accepted_for_source}",
            flush=True,
        )

    candidates_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in candidates),
        encoding="utf-8",
    )
    counts: dict[str, int] = defaultdict(int)
    for row in candidates:
        counts[str(row["creator_id"])] += 1
    print(f"Wrote {len(candidates)} candidates to {candidates_path}; by_creator={dict(counts)}")


if __name__ == "__main__":
    main()
