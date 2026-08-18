"""Build a clean Energy-calibrated dataset from an existing Qwen3-VL split set."""
from __future__ import annotations
import argparse, copy, json, re
from pathlib import Path
from typing import Any
from build_energy_rubric_eval_set import RUBRIC
from build_qwen3vl_training_data import read_jsonl, write_jsonl

CLEAN_DECISIONS = {
    "label_edits": {"mengxiaoxi_009": {"track_id": "person_01", "field": "desired_energy", "before": "low", "after": "medium", "reason": "正常清醒、稳定投入；没有明确休息或降唤醒目标。"}},
    "review_exclusions": {"yitong_018": "前后镜头目标人物不一致，不适合作为正式评估样本。"},
    "strict_energy_exclusions": {"yitong_055": "low/medium 边界样本；保留在 test，但不计严格 Energy 准确率。"},
}
PROMPT_MARKER = "- 自由文本使用简体中文"
ENERGY_RULE_MARKER = "- Energy 表示"
BVID_RE = re.compile(r"_(BV[0-9A-Za-z]+)_")

def add_rubric(prompt: str, sample_id: str) -> str:
    if ENERGY_RULE_MARKER in prompt:
        return prompt
    if PROMPT_MARKER not in prompt:
        raise RuntimeError(f"Prompt marker missing for {sample_id}")
    return prompt.replace(PROMPT_MARKER, RUBRIC + PROMPT_MARKER, 1)

def answer(row: dict[str, Any]) -> dict[str, Any]:
    return json.loads(row["conversations"][1]["value"])

def source_key(row: dict[str, Any]) -> tuple[str, str]:
    bvid = row.get("source_bvid")
    if not bvid:
        match = BVID_RE.search(Path(row["video"]).name)
        if not match:
            raise RuntimeError(f"Cannot determine source BVID for {row['id']}")
        bvid = match.group(1)
    return str(row.get("creator_id", "unknown")), str(bvid)

def normalized(row: dict[str, Any]) -> dict[str, Any]:
    clone = copy.deepcopy(row)
    clone["conversations"][0]["value"] = "<PROMPT>"
    if clone["id"] == "mengxiaoxi_009":
        payload = json.loads(clone["conversations"][1]["value"])
        for person in payload["people"]:
            if person["track_id"] == "person_01":
                person["desired_next_mental_and_interaction_state"]["desired_energy"] = "<EDIT>"
        clone["conversations"][1]["value"] = json.dumps(payload, ensure_ascii=False)
    return clone

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    source_root, output = args.input_root.resolve(), args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    originals, splits, review_rows, audit = {}, {}, [], []
    for split in ("train", "val", "test"):
        cleaned = []
        for original in read_jsonl(source_root / split / "conversations.jsonl"):
            sample_id = str(original["id"])
            if sample_id in originals:
                raise RuntimeError(f"Duplicate/cross-split sample ID: {sample_id}")
            originals[sample_id] = original
            row = copy.deepcopy(original)
            row["conversations"][0]["value"] = add_rubric(row["conversations"][0]["value"], sample_id)
            decision = CLEAN_DECISIONS["label_edits"].get(sample_id)
            if decision:
                payload = answer(row)
                people = [p for p in payload["people"] if p["track_id"] == decision["track_id"]]
                if len(people) != 1:
                    raise RuntimeError(f"Expected one target person for {sample_id}")
                desired = people[0]["desired_next_mental_and_interaction_state"]
                if desired["desired_energy"] != decision["before"]:
                    raise RuntimeError(f"Unexpected original desired_energy for {sample_id}: {desired['desired_energy']}")
                desired["desired_energy"] = decision["after"]
                row["conversations"][1]["value"] = json.dumps(payload, ensure_ascii=False)
                audit.append({"sample_id": sample_id, **decision})
            if sample_id in CLEAN_DECISIONS["review_exclusions"]:
                if split != "test": raise RuntimeError(f"Review exclusion {sample_id} is unexpectedly in {split}")
                review_rows.append(row)
            else: cleaned.append(row)
        splits[split] = cleaned
    expected = set(CLEAN_DECISIONS["label_edits"]) | set(CLEAN_DECISIONS["review_exclusions"]) | set(CLEAN_DECISIONS["strict_energy_exclusions"])
    if expected - set(originals): raise RuntimeError(f"Missing decisions: {sorted(expected - set(originals))}")
    for split, rows in splits.items():
        for row in rows:
            if normalized(row) != normalized(originals[row["id"]]): raise RuntimeError(f"Unexpected field change in {split}: {row['id']}")
            if ENERGY_RULE_MARKER not in row["conversations"][0]["value"]: raise RuntimeError(f"Energy rubric missing for {row['id']}")
    split_sources = {name: {source_key(row) for row in rows} for name, rows in splits.items()}
    leaks = {f"{a}-{b}": sorted(split_sources[a] & split_sources[b]) for a, b in (("train","val"),("train","test"),("val","test")) if split_sources[a] & split_sources[b]}
    if leaks: raise RuntimeError(f"Source-video leakage across splits: {leaks}")
    for split, rows in splits.items(): write_jsonl(output / split / "conversations.jsonl", rows)
    write_jsonl(output / "review" / "conversations.jsonl", review_rows)
    manifest = {"schema_version": "qwen3vl_mental_vlm_training.v0.6_energy_clean", "source": str(source_root), "policy": "preserve_v0.5_splits; explicit_energy_rubric; documented_clean_test_exclusions", "splits": {s: len(r) for s,r in splits.items()}, "total_formal": sum(map(len, splits.values())), "review": {"count": len(review_rows), "samples": CLEAN_DECISIONS["review_exclusions"]}, "strict_energy_exclusions": CLEAN_DECISIONS["strict_energy_exclusions"], "label_edits": audit, "validation": {"duplicate_sample_ids": 0, "cross_split_source_video_leaks": 0, "all_prompts_have_explicit_energy_rubric": True, "unexpected_label_or_content_changes": 0}}
    output.mkdir(parents=True, exist_ok=True)
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))

if __name__ == "__main__": main()
