from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def ordered_merge(
    sample_ids: list[str],
    inputs: list[Path],
    filename: str,
    *,
    allow_missing: bool = False,
) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    for root in inputs:
        path = root / filename
        if not path.is_file():
            if allow_missing:
                continue
            raise FileNotFoundError(path)
        for row in read_jsonl(path):
            sample_id = str(row.get("sample_id") or "")
            if not sample_id:
                raise ValueError(f"Missing sample_id in {path}")
            if sample_id in by_id:
                raise ValueError(f"Duplicate sample_id across runs: {sample_id}")
            by_id[sample_id] = row
    missing = [sample_id for sample_id in sample_ids if sample_id not in by_id]
    extra = sorted(set(by_id) - set(sample_ids))
    if missing and not allow_missing:
        raise ValueError(f"Missing {filename} rows: {missing}")
    if extra:
        raise ValueError(f"Unexpected {filename} rows: {extra}")
    return [by_id[sample_id] for sample_id in sample_ids if sample_id in by_id]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-inputs", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--prediction-run", type=Path, action="append", required=True)
    parser.add_argument("--response-file", type=Path, action="append", required=True)
    parser.add_argument("--task-file", type=Path, action="append", required=True)
    parser.add_argument("--response-schema", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    raw_inputs = read_jsonl(args.raw_inputs)
    sample_ids = [str(row.get("sample_id") or "") for row in raw_inputs]
    if not sample_ids or "" in sample_ids or len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Raw input sample_ids must be present and unique")

    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    predictions = ordered_merge(sample_ids, args.prediction_run, "predictions.jsonl")
    review_rows = ordered_merge(
        sample_ids,
        args.prediction_run,
        "human_review_queue.jsonl",
        allow_missing=True,
    )
    review_ids = {str(row["sample_id"]) for row in review_rows}
    accepted = [row for row in predictions if str(row["sample_id"]) not in review_ids]

    response_by_id: dict[str, dict[str, Any]] = {}
    for path in args.response_file:
        for row in read_jsonl(path):
            sample_id = str(row.get("sample_id") or "")
            if sample_id in response_by_id:
                raise ValueError(f"Duplicate response sample_id: {sample_id}")
            response_by_id[sample_id] = row
    task_by_id: dict[str, dict[str, Any]] = {}
    for path in args.task_file:
        for row in read_jsonl(path):
            sample_id = str(row.get("sample_id") or "")
            if sample_id in task_by_id:
                raise ValueError(f"Duplicate task sample_id: {sample_id}")
            task_by_id[sample_id] = row
    for label, mapping in [("response", response_by_id), ("task", task_by_id)]:
        missing = set(sample_ids) - set(mapping)
        extra = set(mapping) - set(sample_ids)
        if missing or extra:
            raise ValueError(f"{label} ID mismatch: missing={sorted(missing)}, extra={sorted(extra)}")

    manifest_rows = read_jsonl(args.source_manifest)
    manifest_by_id = {
        str(row.get("sample_id") or row.get("clip_id") or ""): row
        for row in manifest_rows
    }
    if set(manifest_by_id) != set(sample_ids):
        raise ValueError("Source manifest IDs do not match raw inputs")

    write_jsonl(output / "predictions.jsonl", predictions)
    write_jsonl(output / "auto_accepted_predictions.jsonl", accepted)
    write_jsonl(output / "human_review_queue.jsonl", review_rows)
    write_jsonl(output / "raw_single_pass_responses.jsonl", [response_by_id[x] for x in sample_ids])
    write_jsonl(output / "raw_video_inputs.jsonl", raw_inputs)
    write_jsonl(output / "source_manifest.jsonl", [manifest_by_id[x] for x in sample_ids])
    write_jsonl(output / "tasks.jsonl", [task_by_id[x] for x in sample_ids])
    shutil.copy2(args.response_schema, output / "response_schema.json")

    success = sum((row.get("result") or {}).get("status") == "success" for row in predictions)
    quality_pass = sum(
        (row.get("result") or {}).get("training_eligible") is True for row in predictions
    )
    people = sum(len((row.get("result") or {}).get("people") or []) for row in predictions)
    archive_manifest = {
        "schema_version": "mental_prediction_archive.v0.3",
        "single_branch": True,
        "content_generation_attempts_per_sample": 1,
        "sample_count": len(predictions),
        "person_prediction_count": people,
        "success_count": success,
        "quality_audit_pass_count": quality_pass,
        "auto_accepted_count": len(accepted),
        "human_review_count": len(review_rows),
        "source_runs": [str(path.resolve()) for path in args.prediction_run],
    }
    (output / "prediction_manifest.json").write_text(
        json.dumps(archive_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    checksums = {
        path.relative_to(output).as_posix(): sha256(path)
        for path in sorted(output.rglob("*"))
        if path.is_file() and path.name != "SHA256SUMS.json"
    }
    (output / "SHA256SUMS.json").write_text(
        json.dumps(checksums, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(archive_manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
