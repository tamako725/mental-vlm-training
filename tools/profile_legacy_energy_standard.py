"""Profile the implicit current/desired Energy rubric in the legacy 188 samples."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ENERGIES = ("low", "medium", "high", "unknown")
HIGH_AROUSAL = ("兴奋", "激动", "紧张", "焦虑", "害怕", "惊讶", "警觉", "急切", "活跃", "顽皮", "愤怒", "抗拒")
LOW_AROUSAL = ("平静", "安静", "放松", "困", "疲倦", "睡", "安稳", "从容", "低落", "虚弱")
PHYSICAL = ("走", "跑", "跳", "抱", "抚摸", "拍", "追", "抓", "挥", "站", "坐", "躺", "移动", "刷牙", "喂")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def marker_bucket(text: str) -> str:
    high = any(term in text for term in HIGH_AROUSAL)
    low = any(term in text for term in LOW_AROUSAL)
    if high and low:
        return "mixed_markers"
    if high:
        return "high_arousal_marker"
    if low:
        return "low_arousal_marker"
    return "no_marker"


def physical_bucket(text: str) -> str:
    return "physical_marker" if any(term in text for term in PHYSICAL) else "no_physical_marker"


def pct(counter: Counter[str]) -> dict[str, dict[str, float | int]]:
    total = sum(counter.values())
    return {
        key: {"count": counter.get(key, 0), "rate": round(counter.get(key, 0) / total, 4) if total else 0.0}
        for key in ENERGIES
    }


def main(args: argparse.Namespace) -> None:
    sample_rows = []
    for split, path in (("train", args.train_metadata), ("review", args.review_metadata)):
        for row in read_jsonl(path):
            sample_rows.append((split, row))

    current = Counter()
    desired = Counter()
    by_creator: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: {"current": Counter(), "desired": Counter()})
    current_vs_intensity: dict[str, Counter[str]] = defaultdict(Counter)
    desired_vs_intensity: dict[str, Counter[str]] = defaultdict(Counter)
    current_vs_marker: dict[str, Counter[str]] = defaultdict(Counter)
    current_vs_physical: dict[str, Counter[str]] = defaultdict(Counter)
    transitions: Counter[str] = Counter()
    representatives: dict[str, list[dict[str, Any]]] = {energy: [] for energy in ENERGIES}
    boundary_cases: list[dict[str, Any]] = []
    person_count = 0

    for split, row in sample_rows:
        creator = row["creator_id"]
        for person in row.get("people", []):
            person_count += 1
            curr = person["current_mental_state"]
            des = person["desired_next_mental_and_interaction_state"]
            curr_energy = curr["energy"]
            des_energy = des["desired_energy"]
            curr_intensity = curr.get("emotion", {}).get("intensity", "unknown")
            des_intensity = des.get("desired_emotion", {}).get("intensity", "unknown")
            evidence = " ".join(person.get("observed_evidence", []))
            semantic_text = " ".join([
                curr.get("emotion", {}).get("label", ""),
                curr.get("current_need_or_concern", ""),
                curr.get("communication_intent", ""),
            ])
            current[curr_energy] += 1
            desired[des_energy] += 1
            by_creator[creator]["current"][curr_energy] += 1
            by_creator[creator]["desired"][des_energy] += 1
            current_vs_intensity[curr_intensity][curr_energy] += 1
            desired_vs_intensity[des_intensity][des_energy] += 1
            current_vs_marker[marker_bucket(semantic_text)][curr_energy] += 1
            current_vs_physical[physical_bucket(evidence)][curr_energy] += 1
            transitions[f"{curr_energy}->{des_energy}"] += 1

            item = {
                "sample_id": row["sample_id"],
                "split": split,
                "creator_id": creator,
                "person": person.get("person_description"),
                "emotion": curr.get("emotion"),
                "energy": curr_energy,
                "desired_emotion": des.get("desired_emotion"),
                "desired_energy": des_energy,
                "need": curr.get("current_need_or_concern"),
                "desired_self_state": des.get("desired_self_state"),
                "evidence": person.get("observed_evidence", []),
                "confidence": person.get("confidence"),
            }
            if len(representatives[curr_energy]) < args.examples_per_energy and split == "train":
                representatives[curr_energy].append(item)
            if curr_intensity != "unknown" and curr_energy != curr_intensity:
                boundary_cases.append(item)

    report = {
        "grain": {"samples": len(sample_rows), "people": person_count, "train_samples": 179, "review_samples": 9},
        "current_energy": pct(current),
        "desired_energy": pct(desired),
        "by_creator": {
            creator: {"current": pct(values["current"]), "desired": pct(values["desired"])}
            for creator, values in sorted(by_creator.items())
        },
        "current_energy_by_emotion_intensity": {k: pct(v) for k, v in sorted(current_vs_intensity.items())},
        "desired_energy_by_desired_emotion_intensity": {k: pct(v) for k, v in sorted(desired_vs_intensity.items())},
        "current_energy_by_semantic_arousal_marker": {k: pct(v) for k, v in sorted(current_vs_marker.items())},
        "current_energy_by_physical_evidence_marker": {k: pct(v) for k, v in sorted(current_vs_physical.items())},
        "current_to_desired_transitions": dict(transitions.most_common()),
        "representative_examples": representatives,
        "emotion_intensity_energy_disagreements": {
            "count": len(boundary_cases),
            "rate": round(len(boundary_cases) / person_count, 4) if person_count else 0.0,
            "examples": boundary_cases[: args.max_boundary_examples],
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in (
        "grain", "current_energy", "desired_energy", "current_energy_by_emotion_intensity",
        "desired_energy_by_desired_emotion_intensity", "current_energy_by_semantic_arousal_marker",
        "current_energy_by_physical_evidence_marker", "current_to_desired_transitions",
        "emotion_intensity_energy_disagreements",
    )}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-metadata", type=Path, required=True)
    parser.add_argument("--review-metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--examples-per-energy", type=int, default=8)
    parser.add_argument("--max-boundary-examples", type=int, default=30)
    main(parser.parse_args())
