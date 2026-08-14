from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

from mental_vlm.schema import codex_strict_json_schema
from mental_vlm.utils import append_jsonl, read_jsonl, save_json
from mental_vlm.workflow import MentalDataWorkflow


def add_selection_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--sample-id", action="append", default=[])
    parser.add_argument("--limit", type=int, default=None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Mental-state video data production")
    sub = parser.add_subparsers(dest="command", required=True)

    prepare = sub.add_parser("prepare-mental", help="Prepare blind raw-video tasks")
    prepare.add_argument("--input", required=True, help="Raw-video inference JSONL")
    prepare.add_argument("--media-root", default=None)
    prepare.add_argument("--output-dir", default="outputs")
    prepare.add_argument("--video-max-frames", type=int, default=6)
    add_selection_arguments(prepare)

    finalize = sub.add_parser("finalize-mental", help="Validate model responses")
    finalize.add_argument("--tasks", required=True)
    finalize.add_argument("--responses", required=True)
    finalize.add_argument("--output-dir", default="outputs")
    return parser


def selected_records(args: argparse.Namespace) -> list[dict]:
    records = read_jsonl(args.input)
    wanted = {item for group in args.sample_id for item in str(group).split(",") if item}
    if wanted:
        records = [row for row in records if str(row.get("sample_id")) in wanted]
        missing = wanted - {str(row.get("sample_id")) for row in records}
        if missing:
            raise SystemExit(f"sample ids not found in input: {', '.join(sorted(missing))}")
    if args.limit is not None:
        records = records[: args.limit]
    if not records:
        raise SystemExit("No records to process.")
    return records


def run_prepare(args: argparse.Namespace) -> None:
    records = selected_records(args)
    workflow = MentalDataWorkflow(video_max_frames=args.video_max_frames)
    run_dir = Path(args.output_dir) / f"mental_tasks_{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    tasks_path = run_dir / "tasks.jsonl"
    base_dir = str(
        Path(args.media_root).resolve()
        if args.media_root
        else Path(args.input).resolve().parent
    )
    for index, record in enumerate(records, start=1):
        task = workflow.prepare_sample(record, base_dir, run_dir)
        append_jsonl(tasks_path, task)
        save_json(run_dir / "tasks" / f"{task['sample_id']}.json", task)
        print(
            f"[{index}/{len(records)}] prepared sample={task['sample_id']} "
            f"frames={len(task['media']['context_frame_paths'])}",
            flush=True,
        )
    first_task = read_jsonl(tasks_path)[0]
    save_json(
        run_dir / "response_schema.json",
        codex_strict_json_schema(first_task["response_schema"]),
    )
    save_json(
        run_dir / "manifest.json",
        {
            "workflow": "mental_vlm_single_pass_production",
            "single_branch": True,
            "num_tasks": len(records),
            "model_api_calls": 0,
            "media_root": base_dir,
            "tasks_file": str(tasks_path.resolve()),
        },
    )
    print(f"Prepared {len(records)} task(s) without model calls: {tasks_path}")


def run_finalize(args: argparse.Namespace) -> None:
    tasks = read_jsonl(args.tasks)
    responses = read_jsonl(args.responses)
    response_by_id = {str(row.get("sample_id")): row for row in responses}
    workflow = MentalDataWorkflow()
    run_dir = Path(args.output_dir) / f"mental_predictions_{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = run_dir / "predictions.jsonl"
    for index, task in enumerate(tasks, start=1):
        sample_id = str(task.get("sample_id") or "")
        output = workflow.finalize_response(task, response_by_id.get(sample_id, {}))
        append_jsonl(predictions_path, output)
        print(
            f"[{index}/{len(tasks)}] sample={sample_id} status={output['result']['status']}",
            flush=True,
        )
    digest = hashlib.sha256(predictions_path.read_bytes()).hexdigest()
    save_json(
        run_dir / "prediction_manifest.json",
        {
            "workflow": "mental_vlm_single_pass_production",
            "single_branch": True,
            "output_contract": "current_and_desired_mental_state_only",
            "prediction_records": len(tasks),
            "predictions_sha256": digest,
            "gold_accessed_during_prepare_or_finalize": False,
        },
    )
    print(f"Wrote {predictions_path}")


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "prepare-mental":
        run_prepare(args)
    else:
        run_finalize(args)


if __name__ == "__main__":
    main()
