from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected object at {path}:{line_number}")
            rows.append(value)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def link_or_copy(source: Path, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
        return "hardlink"
    except OSError:
        shutil.copy2(source, destination)
        return "copy"


def dataset_card(repo_id: str, counts: Counter[str], creators: Counter[str]) -> str:
    creator_lines = "\n".join(f"- `{name}`：{count} 条" for name, count in creators.items())
    return f"""---
license: other
language:
- zh
task_categories:
- visual-question-answering
tags:
- video
- multimodal
- mental-state
- human-robot-interaction
size_categories:
- n<1K
pretty_name: Mental VLM Real Interaction Dataset
---

# Mental VLM Real Interaction Dataset

这是用于陪伴型机器人研究的私有视频—心理状态预测数据集。目标是根据真实互动视频，预测画面中人物当前的心理状态，以及人物期望的下一步心理与互动状态。

## 数据规模

- 总计：{sum(counts.values())} 条
- `train`：{counts['train']} 条，自动质量检查通过，可进入后续人工抽检和训练准备
- `review`：{counts['review']} 条，需要人工复核，不应直接用于训练

来源分组：

{creator_lines}

## 目录结构

```text
train/
  metadata.jsonl
  videos/<creator_id>/*.mp4
review/
  metadata.jsonl
  videos/<creator_id>/*.mp4
annotations/
  predictions.jsonl
  source_manifest.jsonl
  human_review_queue.jsonl
dataset_manifest.json
```

每条 `metadata.jsonl` 使用 `file_name` 关联视频，并保留：

- 样本与来源标识；
- 视频来源 URL 和原始时间段；
- 当前心理状态；
- 期望的下一步心理与互动状态；
- 观察证据、不确定性和质量状态。

## 使用约束

本数据包含真实人物的面部、声音及公开视频片段，只限获授权的内部研究、质量验证和模型实验。仓库必须保持私有；不得公开展示、再分发或用于身份识别。原始内容权利归相应创作者或平台权利人所有，本数据集不主张获得原始视频版权。

训练时应默认只读取 `train`，并按 `creator_id` 分组划分训练/验证/测试集，避免同一创作者跨集合造成身份与场景泄漏。`review` 必须经过人工确认后才能并入训练数据。

目标仓库：`{repo_id}`。
"""


def build(args: argparse.Namespace) -> None:
    clips_root = args.clips_root.resolve()
    generated_root = args.generated_root.resolve()
    output = args.output.resolve()

    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    predictions = read_jsonl(generated_root / "predictions.jsonl")
    source_rows = read_jsonl(generated_root / "source_manifest.jsonl")
    accepted_rows = read_jsonl(generated_root / "auto_accepted_predictions.jsonl")
    review_rows = read_jsonl(generated_root / "human_review_queue.jsonl")

    predictions_by_id = {row["sample_id"]: row for row in predictions}
    accepted_ids = {row["sample_id"] for row in accepted_rows}
    review_by_id = {row["sample_id"]: row for row in review_rows}
    source_by_id = {row["clip_id"]: row for row in source_rows}

    if len(predictions_by_id) != len(predictions):
        raise ValueError("Duplicate sample_id in predictions.jsonl")
    if len(source_by_id) != len(source_rows):
        raise ValueError("Duplicate clip_id in source_manifest.jsonl")
    if set(predictions_by_id) != set(source_by_id):
        raise ValueError("Prediction and source-manifest sample IDs do not match")
    if accepted_ids & set(review_by_id):
        raise ValueError("A sample cannot be both accepted and queued for review")
    if accepted_ids | set(review_by_id) != set(predictions_by_id):
        raise ValueError("Accepted and review sets do not cover every prediction")

    metadata: dict[str, list[dict[str, Any]]] = {"train": [], "review": []}
    checksums: list[dict[str, Any]] = []
    link_modes: Counter[str] = Counter()
    creators: Counter[str] = Counter()

    for sample_id in sorted(predictions_by_id):
        source = source_by_id[sample_id]
        prediction = predictions_by_id[sample_id]
        split = "train" if sample_id in accepted_ids else "review"
        relative_source = Path(source["file"])
        candidates = (
            clips_root / relative_source.name,
            clips_root / source["creator_id"] / relative_source.name,
        )
        video_source = next((path for path in candidates if path.is_file()), None)
        if video_source is None:
            raise FileNotFoundError(f"Missing video for {sample_id}: {source['file']}")

        relative_video = Path("videos") / source["creator_id"] / video_source.name
        destination = output / split / relative_video
        link_modes[link_or_copy(video_source, destination)] += 1
        checksum = sha256(video_source)
        result = prediction["result"]
        review_details = review_by_id.get(sample_id, {})
        metadata[split].append(
            {
                "file_name": relative_video.as_posix(),
                "sample_id": sample_id,
                "creator_id": source["creator_id"],
                "creator_name": source["creator_name"],
                "source_url": source["source_url"],
                "source_bvid": source["bvid"],
                "source_title": source["source_title"],
                "source_start_sec": source["source_start_sec"],
                "source_end_sec": source["source_end_sec"],
                "clip_duration_sec": source["clip_duration_sec"],
                "review_status": "auto_accepted" if split == "train" else "needs_review",
                "review_reasons": review_details.get("reasons", []),
                "scene_summary": result.get("scene_summary"),
                "people": result.get("people", []),
                "uncertainty_notes": result.get("uncertainty_notes", []),
                "training_eligible": bool(result.get("training_eligible", split == "train")),
                "audio_content_review": source.get("audio_content_review"),
                "sha256": checksum,
                "schema_version": prediction.get("schema_version"),
            }
        )
        checksums.append(
            {
                "sample_id": sample_id,
                "split": split,
                "file_name": f"{split}/{relative_video.as_posix()}",
                "sha256": checksum,
                "bytes": video_source.stat().st_size,
            }
        )
        creators[source["creator_name"]] += 1

    for split, rows in metadata.items():
        write_jsonl(output / split / "metadata.jsonl", rows)

    annotations = output / "annotations"
    write_jsonl(annotations / "predictions.jsonl", predictions)
    write_jsonl(annotations / "source_manifest.jsonl", source_rows)
    write_jsonl(annotations / "human_review_queue.jsonl", review_rows)
    write_jsonl(annotations / "checksums.jsonl", checksums)

    counts: Counter[str] = Counter({name: len(rows) for name, rows in metadata.items()})
    manifest = {
        "schema_version": "mental_vlm_hf_dataset.v1",
        "repo_id": args.repo_id,
        "private": True,
        "counts": dict(counts),
        "creator_counts": dict(creators),
        "video_materialization": dict(link_modes),
        "total_video_bytes": sum(row["bytes"] for row in checksums),
    }
    (output / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output / "README.md").write_text(
        dataset_card(args.repo_id, counts, creators),
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a private Hugging Face VideoFolder package")
    parser.add_argument("--clips-root", type=Path, required=True)
    parser.add_argument("--generated-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo-id", default="tamako1912sjtu/mental_vlm_dataset")
    return parser.parse_args()


if __name__ == "__main__":
    build(parse_args())
