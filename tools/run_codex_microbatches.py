from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mental_vlm.utils import read_jsonl


def resolve_codex_command() -> str:
    configured = os.environ.get("MENTAL_VLM_CODEX", "").strip()
    if configured:
        candidate = Path(configured).expanduser()
        if candidate.is_file():
            return str(candidate.resolve())
        discovered = shutil.which(configured)
        if discovered:
            return discovered
        raise FileNotFoundError(f"MENTAL_VLM_CODEX does not point to an executable: {configured}")
    discovered = shutil.which("codex")
    if discovered:
        return discovered
    raise FileNotFoundError(
        "Codex CLI was not found. Put 'codex' on PATH or set MENTAL_VLM_CODEX."
    )


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def completed_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {str(row["sample_id"]) for row in read_jsonl(path)}


def batch_schema(individual_schema: dict[str, Any], sample_ids: list[str]) -> dict[str, Any]:
    individual = copy.deepcopy(individual_schema)
    definitions = individual.pop("$defs", {})
    return {
        "$defs": definitions,
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "predictions": {
                "type": "array",
                "minItems": len(sample_ids),
                "maxItems": len(sample_ids),
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "sample_id": {"type": "string", "enum": sample_ids},
                        "response": individual,
                    },
                    "required": ["sample_id", "response"],
                },
            }
        },
        "required": ["predictions"],
    }


def shared_rules(task: dict[str, Any]) -> str:
    prompt = str(task["codex_instructions"])
    marker = "Official-level raw input:"
    return prompt.split(marker, 1)[0].rstrip() if marker in prompt else prompt


def batch_prompt(tasks: list[dict[str, Any]]) -> str:
    public_tasks = []
    for task in tasks:
        public_tasks.append(
            {
                "sample_id": task["sample_id"],
                "raw_video_input": task["raw_video_input"],
                "prediction_boundary": task["prediction_boundary"],
                "context_video_path": task["media"]["context_video_path"],
                "ordered_frame_paths": task["media"]["context_frame_paths"],
            }
        )
    return (
        shared_rules(tasks[0])
        + "\n\nMicrobatch rules:\n"
        "- Treat every sample as an independent case; never transfer people, events, or mental states between samples.\n"
        "- Return exactly one prediction for each listed sample_id, in the listed order.\n"
        "- Every context video and its ordered frames are available under the paths listed for that sample.\n"
        "- Gold labels and outcome media are not mounted.\n\n"
        "Independent samples:\n"
        + json.dumps(public_tasks, ensure_ascii=False, indent=2)
    )


def copy_sample_media(task_root: Path, isolated: Path, task: dict[str, Any]) -> list[Path]:
    attachments: list[Path] = []
    relative_paths = [task["media"]["context_video_path"], *task["media"]["context_frame_paths"]]
    for relative in relative_paths:
        source = task_root / str(relative)
        target = isolated / str(relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        if target.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
            attachments.append(target)
    return attachments


def run_batch(
    task_root: Path,
    tasks: list[dict[str, Any]],
    response_schema: dict[str, Any],
    reasoning_effort: str,
    timeout_seconds: int,
) -> dict[str, Any]:
    # Keep the isolated workspace under the task directory. Managed Codex
    # sessions may not have write permission to the process-wide Windows temp
    # directory, while the prepared task directory is explicitly writable.
    temporary_root = task_root / ".microbatch_tmp"
    temporary_root.mkdir(parents=True, exist_ok=True)
    # tempfile.TemporaryDirectory applies a restrictive ACL on some managed
    # Windows sessions, leaving the directory visible but not writable. A
    # normal UUID directory inherits the task root's known-good ACL.
    isolated = temporary_root / f"mental-vlm-microbatch-{uuid.uuid4().hex}"
    isolated.mkdir(parents=False, exist_ok=False)
    try:
        attachments: list[Path] = []
        for task in tasks:
            attachments.extend(copy_sample_media(task_root, isolated, task))
        schema_path = isolated / "batch_schema.json"
        last_message = isolated / "last_message.json"
        schema_path.write_text(
            json.dumps(batch_schema(response_schema, [str(task["sample_id"]) for task in tasks]), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        command = [
            resolve_codex_command(),
            "exec",
            "--ephemeral",
            "--ignore-user-config",
            "--ignore-rules",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "--cd",
            str(isolated),
            "--output-schema",
            str(schema_path),
            "--output-last-message",
            str(last_message),
            "--config",
            f"model_reasoning_effort='{reasoning_effort}'",
            "--color",
            "never",
        ]
        for attachment in attachments:
            command.extend(["--image", str(attachment)])
        command.append("-")
        process = subprocess.run(
            command,
            input=batch_prompt(tasks),
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=timeout_seconds,
        )
        if process.returncode != 0:
            tail = "\n".join((process.stderr or process.stdout).splitlines()[-12:])
            raise RuntimeError(f"codex exit={process.returncode}: {tail}")
        return json.loads(last_message.read_text(encoding="utf-8-sig"))
    finally:
        shutil.rmtree(isolated, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-directory", required=True)
    parser.add_argument("--responses", required=True)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--max-attempts", type=int, default=1)
    parser.add_argument("--timeout-seconds", type=int, default=480)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--include-ids", help="Optional JSONL file containing sample_id values to run")
    args = parser.parse_args()

    task_root = Path(args.task_directory).resolve()
    responses_path = Path(args.responses).resolve()
    errors_path = responses_path.with_suffix(".errors.jsonl")
    tasks = [task for task in read_jsonl(task_root / "tasks.jsonl") if str(task["sample_id"]) not in completed_ids(responses_path)]
    if args.include_ids:
        included = {str(row["sample_id"]) for row in read_jsonl(args.include_ids)}
        tasks = [task for task in tasks if str(task["sample_id"]) in included]
    if args.limit is not None:
        tasks = tasks[: args.limit]
    schema = json.loads((task_root / "response_schema.json").read_text(encoding="utf-8"))
    groups = [tasks[index : index + max(1, args.batch_size)] for index in range(0, len(tasks), max(1, args.batch_size))]
    workers = max(1, int(args.workers))
    print(
        f"Microbatch pending={len(tasks)} groups={len(groups)} "
        f"batch_size={args.batch_size} workers={workers}",
        flush=True,
    )
    write_lock = threading.Lock()

    def process_group(group_index: int, group: list[dict[str, Any]]) -> bool:
        ids = [str(task["sample_id"]) for task in group]
        started = time.perf_counter()
        for attempt in range(1, max(1, args.max_attempts) + 1):
            try:
                payload = run_batch(task_root, group, schema, args.reasoning_effort, args.timeout_seconds)
                predictions = payload.get("predictions") or []
                returned = [str(row.get("sample_id") or "") for row in predictions]
                if returned != ids:
                    raise ValueError(f"expected ordered sample_ids={ids}, returned={returned}")
                with write_lock:
                    for row in predictions:
                        append_jsonl(responses_path, row)
                    print(
                        f"[{group_index}/{len(groups)}] completed={','.join(ids)} "
                        f"attempt={attempt} elapsed={time.perf_counter()-started:.1f}s",
                        flush=True,
                    )
                return True
            except Exception as exc:
                with write_lock:
                    append_jsonl(
                        errors_path,
                        {"sample_ids": ids, "attempt": attempt, "error": str(exc), "timestamp": time.time()},
                    )
                    print(
                        f"[{group_index}/{len(groups)}] retry={attempt} "
                        f"ids={','.join(ids)} error={exc}",
                        flush=True,
                    )
        with write_lock:
            print(
                f"[{group_index}/{len(groups)}] exhausted ids={','.join(ids)}; continuing",
                flush=True,
            )
        return False

    if workers == 1:
        for group_index, group in enumerate(groups, 1):
            process_group(group_index, group)
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(process_group, group_index, group)
                for group_index, group in enumerate(groups, 1)
            ]
            for future in as_completed(futures):
                future.result()
    print(f"Microbatch responses: {responses_path}", flush=True)


if __name__ == "__main__":
    main()
