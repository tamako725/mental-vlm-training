"""Convert the private mental_vlm HuggingFace VideoFolder package into Qwen3-VL video conversation format.

Usage:
    python tools/build_qwen3vl_training_data.py \
        --dataset-root data/hf_dataset \
        --output-dir data/training/qwen3vl_v0.1
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any


TRAIN_PROMPT = (
    "请根据视频内容，预测画面中每个可观察人类（不包括动物）的当前心理状态，"
    "以及他们期望达到的下一步心理与互动状态。"
    "以严格 JSON 格式输出，包含 scene_summary、people 数组和 uncertainty_notes。\n\n"
    "输出要求：\n"
    "- 只预测人类，动物只作为互动背景，不要出现在 people 中。\n"
    "- track_id 使用字符串，如 \"person_01\"、\"person_02\"，按画面中首次出现的顺序编号。\n"
    "- 每个人必须包含 observation_mode，取值只能是 on_screen / off_screen_audio / both。\n"
    "- current_mental_state 必须是一个对象，包含："
    "emotion（对象，含 label/valence/intensity）、energy、attention_focus、"
    "current_need_or_concern、communication_intent、attitude_and_trust。\n"
    "- desired_next_mental_and_interaction_state 必须是一个对象，包含："
    "desired_emotion（对象，含 label/valence/intensity）、desired_energy、"
    "desired_self_state、desired_interaction_state、interaction_preference、interaction_boundary。\n"
    "- desired_self_state 和 desired_interaction_state 必须描述内部/关系结果，不能是具体身体动作。\n"
    "- observed_evidence 最多 4 条简短证据。\n"
    "- Energy 表示目标人物自身的心理唤醒/动员程度，不是动作幅度，也不要把互动对象的兴奋或哭闹直接归给目标人物。\n"
    "- energy=low：明确困倦、疲惫、深度放松、退缩或低唤醒；medium：正常清醒、受调节且稳定投入，"
    "证据不足以支持两端时使用；high：目标人物自身明显兴奋、紧迫、强烈焦虑或高度动员。\n"
    "- desired_energy 根据期望的内部唤醒状态判断；除非明确希望休息/降唤醒或提高动员，否则保持当前档位。\n"
    "- 自由文本使用简体中文，但枚举字段必须严格使用英文值：\n"
    "  valence ∈ {negative, neutral, positive, mixed, unknown}\n"
    "  intensity ∈ {low, medium, high, unknown}\n"
    "  energy / desired_energy ∈ {low, medium, high, unknown}\n"
    "  trust ∈ {low, medium, high, unknown}\n"
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")


def build_answer(record: dict[str, Any]) -> dict[str, Any]:
    """Strip metadata and keep only the prediction target fields."""
    people = []
    for person in record.get("people", []):
        people.append(
            {
                "track_id": person["track_id"],
                "person_description": person["person_description"],
                "observation_mode": person.get("observation_mode", "on_screen"),
                "current_mental_state": person["current_mental_state"],
                "desired_next_mental_and_interaction_state": person[
                    "desired_next_mental_and_interaction_state"
                ],
                "observed_evidence": person["observed_evidence"],
                "confidence": person["confidence"],
            }
        )
    return {
        "scene_summary": record["scene_summary"],
        "people": people,
        "uncertainty_notes": record.get("uncertainty_notes", []),
    }


def build_conversation(record: dict[str, Any], video_root: Path) -> dict[str, Any]:
    video_path = video_root / record["file_name"]
    if not video_path.is_file():
        raise FileNotFoundError(f"Missing video: {video_path}")
    return {
        "id": record["sample_id"],
        "creator_id": record["creator_id"],
        "video": str(video_path),
        "conversations": [
            {"from": "human", "value": f"<video>\n{TRAIN_PROMPT}"},
            {"from": "gpt", "value": json.dumps(build_answer(record), ensure_ascii=False)},
        ],
    }


def split_by_creator_and_bvid(
    records: list[dict[str, Any]],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[dict[str, Any]]]:
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    rng = random.Random(seed)

    # Group records by (creator_id, source_bvid).
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        key = (record["creator_id"], record["source_bvid"])
        groups[key].append(record)

    # Group keys by creator for stratified splitting.
    creator_keys: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for creator_id, bvid in groups:
        creator_keys[creator_id].append((creator_id, bvid))

    train_records: list[dict[str, Any]] = []
    val_records: list[dict[str, Any]] = []
    test_records: list[dict[str, Any]] = []

    for creator_id, keys in creator_keys.items():
        rng.shuffle(keys)
        n = len(keys)
        n_train = max(1, int(round(n * train_ratio)))
        n_val = max(1, int(round(n * val_ratio))) if val_ratio > 0 else 0
        # Ensure at least one test group when test_ratio > 0, but never more than available.
        if test_ratio > 0 and n_train + n_val >= n:
            n_val = max(0, n - n_train - 1)
        n_test = max(1, n - n_train - n_val) if test_ratio > 0 else 0

        train_keys = keys[:n_train]
        val_keys = keys[n_train : n_train + n_val]
        test_keys = keys[n_train + n_val : n_train + n_val + n_test]

        for key in train_keys:
            train_records.extend(groups[key])
        for key in val_keys:
            val_records.extend(groups[key])
        for key in test_keys:
            test_records.extend(groups[key])

    return {"train": train_records, "val": val_records, "test": test_records}


def copy_videos(records: list[dict[str, Any]], dataset_root: Path, output_root: Path) -> None:
    """Copy videos used in a split into the output split directory, preserving relative path."""
    for record in records:
        src = dataset_root / "train" / record["file_name"]
        dst = output_root / record["file_name"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def build(args: argparse.Namespace) -> None:
    dataset_root = args.dataset_root.resolve()
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")

    metadata_path = dataset_root / "train" / "metadata.jsonl"
    records = read_jsonl(metadata_path)
    print(f"Loaded {len(records)} training records from {metadata_path}")

    splits = split_by_creator_and_bvid(
        records,
        args.train_ratio,
        args.val_ratio,
        args.test_ratio,
        args.seed,
    )

    for split_name, split_records in splits.items():
        if not split_records:
            continue
        split_root = output_dir / split_name
        video_root = split_root / "videos"
        if args.copy_videos:
            copy_videos(split_records, dataset_root, split_root)
            video_root = split_root
        else:
            video_root = dataset_root / "train"

        conversations = [build_conversation(r, video_root) for r in split_records]
        write_jsonl(split_root / "conversations.jsonl", conversations)
        print(
            f"{split_name}: {len(split_records)} records, "
            f"{len(set(r['source_bvid'] for r in split_records))} source videos"
        )

    # Write manifest.
    manifest = {
        "schema_version": "qwen3vl_mental_vlm_training.v0.1",
        "dataset_root": str(dataset_root),
        "copy_videos": args.copy_videos,
        "seed": args.seed,
        "split_ratios": {
            "train": args.train_ratio,
            "val": args.val_ratio,
            "test": args.test_ratio,
        },
        "splits": {
            name: {
                "records": len(records),
                "creators": {cid: sum(1 for r in records if r["creator_id"] == cid) for cid in set(r["creator_id"] for r in records)},
                "source_videos": len(set(r["source_bvid"] for r in records)),
            }
            for name, records in splits.items()
        },
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote manifest to {output_dir / 'manifest.json'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert mental_vlm HuggingFace dataset to Qwen3-VL video conversation format"
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--copy-videos", action="store_true", help="Copy videos into output split dirs")
    return parser.parse_args()


if __name__ == "__main__":
    build(parse_args())
