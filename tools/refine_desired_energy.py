"""Conservatively refine desired Energy from model-generated semantic evidence.

This is an inference-only postprocessor. Decisions never inspect reference labels.
"""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
from typing import Any

SLEEP_MARKERS = ("入睡", "睡着", "睡眠", "休息", "不惊醒")
WAKE_MARKERS = ("恢复清醒", "提高动员", "更有精神")
EXCITED_MARKERS = ("兴奋", "高涨", "高度动员")
PLAY_MARKERS = ("表演", "游戏", "逗乐", "感染力")


def rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def evidence_text(person: dict[str, Any], prediction: dict[str, Any]) -> tuple[str, str, str]:
    current = person["current_mental_state"]
    desired = person["desired_next_mental_and_interaction_state"]
    desired_text = " ".join(str(desired.get(k) or "") for k in (
        "desired_self_state", "desired_interaction_state", "interaction_preference", "interaction_boundary"
    ))
    current_text = " ".join((
        str(current.get("emotion", {}).get("label") or ""),
        str(current.get("communication_intent") or ""),
    ))
    context = " ".join((str(prediction.get("scene_summary") or ""), desired_text))
    return current_text, desired_text, context


def refine_person(person: dict[str, Any], prediction: dict[str, Any]) -> dict[str, Any] | None:
    desired = person["desired_next_mental_and_interaction_state"]
    before = desired.get("desired_energy")
    if before != "medium":
        return None
    current_text, desired_text, context = evidence_text(person, prediction)
    after, reason = before, None
    if any(x in desired_text for x in SLEEP_MARKERS) and not any(x in desired_text for x in WAKE_MARKERS):
        after, reason = "low", "explicit sleep/rest target without a wake-up goal"
    elif any(x in current_text for x in EXCITED_MARKERS) and any(x in desired_text for x in PLAY_MARKERS):
        after, reason = "high", "explicit personal excitement plus continued performance/game engagement"
    if after == before:
        return None
    desired["desired_energy"] = after
    return {"track_id": person.get("track_id"), "before": before, "after": after, "reason": reason}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ids-from", type=Path, help="Optional conversation JSONL defining the evaluation ID subset")
    args = parser.parse_args()
    selected_ids = None
    if args.ids_from:
        selected_ids = {str(r["id"]) for r in rows(args.ids_from)}
    output_rows, changes = [], []
    for original in rows(args.input):
        if selected_ids is not None and str(original["id"]) not in selected_ids:
            continue
        row = copy.deepcopy(original)
        prediction = row.get("parsed_prediction") or {}
        for person in prediction.get("people", []):
            change = refine_person(person, prediction)
            if change:
                changes.append({"id": row["id"], **change})
        output_rows.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in output_rows), encoding="utf-8")
    report = {"rows": len(output_rows), "changes": changes}
    args.output.with_suffix(".report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
