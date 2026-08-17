from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def read(path: Path) -> list[dict[str, object]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def write(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge prediction/archive annotation packages")
    parser.add_argument("--package", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.output_dir}")

    predictions: list[dict[str, object]] = []
    sources: list[dict[str, object]] = []
    reviews: list[dict[str, object]] = []
    for package in args.package:
        predictions.extend(read(package / "predictions.jsonl"))
        sources.extend(read(package / "source_manifest.jsonl"))
        reviews.extend(read(package / "human_review_queue.jsonl"))
    prediction_ids = [str(row["sample_id"]) for row in predictions]
    source_ids = [str(row.get("sample_id") or row.get("clip_id")) for row in sources]
    review_ids = {str(row["sample_id"]) for row in reviews}
    if len(prediction_ids) != len(set(prediction_ids)):
        raise RuntimeError("Duplicate prediction sample IDs")
    if set(prediction_ids) != set(source_ids):
        raise RuntimeError("Prediction and source manifest IDs differ")
    accepted = [row for row in predictions if str(row["sample_id"]) not in review_ids]

    write(args.output_dir / "predictions.jsonl", predictions)
    write(args.output_dir / "source_manifest.jsonl", sources)
    write(args.output_dir / "human_review_queue.jsonl", reviews)
    write(args.output_dir / "auto_accepted_predictions.jsonl", accepted)
    people = sum(len((row.get("result") or {}).get("people") or []) for row in predictions)
    manifest = {
        "schema_version": "mental_prediction_merged_archive.v0.5",
        "sample_count": len(predictions),
        "person_prediction_count": people,
        "auto_accepted_count": len(accepted),
        "human_review_count": len(reviews),
        "source_packages": [str(path.resolve()) for path in args.package],
    }
    (args.output_dir / "prediction_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    checksums = {path.name: checksum(path) for path in sorted(args.output_dir.iterdir()) if path.is_file()}
    (args.output_dir / "SHA256SUMS.json").write_text(json.dumps(checksums, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
