"""Merge the fixed v0.1 Qwen3-VL splits with accepted expansion samples.

The historical records keep their original all-observable-humans prompt. Expansion
records use the primary visible adult caregiver target used during annotation.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from build_qwen3vl_training_data import TRAIN_PROMPT, build_answer, read_jsonl, write_jsonl


ADULT_PROMPT = TRAIN_PROMPT.replace(
    "画面中每个可观察人类（不包括动物）",
    "画面中主要出镜的成人照护者（不包括动物和小孩；若两名成人都清晰参与核心互动则都预测）",
).replace(
    "- 只预测人类，动物只作为互动背景，不要出现在 people 中。",
    "- 只预测主要成人照护者；动物和小孩只作为互动背景，不要出现在 people 中。",
)


def expansion_conversation(
    source: dict[str, Any], prediction: dict[str, Any], clips_root: Path
) -> dict[str, Any]:
    relative = Path(source["file"])
    candidates = [
        clips_root / source["creator_id"] / relative.name,
        clips_root / relative.name,
    ]
    video = next((path.resolve() for path in candidates if path.is_file()), None)
    if video is None:
        raise FileNotFoundError(f"Missing expansion video for {source['clip_id']}")
    result = prediction["result"]
    return {
        "id": source["clip_id"],
        "creator_id": source["creator_id"],
        "source_bvid": source["bvid"],
        "target_agent": "primary_visible_adult_caregiver",
        "video": str(video),
        "conversations": [
            {"from": "human", "value": f"<video>\n{ADULT_PROMPT}"},
            {"from": "gpt", "value": json.dumps(build_answer(result), ensure_ascii=False)},
        ],
    }


def split_groups(rows: list[dict[str, Any]], seed: int) -> dict[str, list[dict[str, Any]]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["creator_id"], row["source_bvid"])].append(row)
    by_creator: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for key in groups:
        by_creator[key[0]].append(key)

    result: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    rng = random.Random(seed)
    for creator, keys in sorted(by_creator.items()):
        rng.shuffle(keys)
        n = len(keys)
        n_val = max(1, round(n * 0.1))
        n_test = max(1, round(n * 0.1))
        n_train = n - n_val - n_test
        if n_train < 1:
            raise ValueError(f"Too few source groups for {creator}: {n}")
        assignments = {
            "train": keys[:n_train],
            "val": keys[n_train : n_train + n_val],
            "test": keys[n_train + n_val :],
        }
        for split, split_keys in assignments.items():
            for key in split_keys:
                result[split].extend(groups[key])
    return result


def main(args: argparse.Namespace) -> None:
    generated = args.generated_root.resolve()
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")

    accepted = {r["sample_id"] for r in read_jsonl(generated / "auto_accepted_predictions.jsonl")}
    predictions = {r["sample_id"]: r for r in read_jsonl(generated / "predictions.jsonl")}
    sources = {r["clip_id"]: r for r in read_jsonl(generated / "source_manifest.jsonl")}
    expansion_ids = sorted(
        sample_id for sample_id in accepted
        if sources[sample_id]["creator_id"] in set(args.expansion_creators)
    )
    expansion_rows = [
        expansion_conversation(sources[sample_id], predictions[sample_id], args.clips_root.resolve())
        for sample_id in expansion_ids
    ]
    expansion_splits = split_groups(expansion_rows, args.seed)

    manifest: dict[str, Any] = {
        "schema_version": "qwen3vl_mental_vlm_training.v0.4",
        "seed": args.seed,
        "policy": "fixed_v0.1_splits_plus_grouped_expansion; review samples excluded",
        "splits": {},
    }
    seen: set[str] = set()
    for split in ("train", "val", "test"):
        old = read_jsonl(args.base_training_root / split / "conversations.jsonl")
        new = expansion_splits[split]
        rows = old + new
        ids = [row["id"] for row in rows]
        overlap = seen.intersection(ids)
        if overlap:
            raise ValueError(f"Cross-split sample overlap: {sorted(overlap)}")
        seen.update(ids)
        write_jsonl(output / split / "conversations.jsonl", rows)
        manifest["splits"][split] = {
            "total": len(rows), "historical": len(old), "expansion": len(new),
            "expansion_source_videos": len({r["source_bvid"] for r in new}),
        }
    manifest["total"] = len(seen)
    manifest["excluded_review_count"] = len(read_jsonl(generated / "human_review_queue.jsonl"))
    output.mkdir(parents=True, exist_ok=True)
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generated-root", type=Path, required=True)
    parser.add_argument("--clips-root", type=Path, required=True)
    parser.add_argument("--base-training-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expansion-creators", nargs="+", default=["xiguaba", "yitong"])
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
