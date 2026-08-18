"""Apply a frozen, explicitly reviewed Energy rubric to expansion labels.

The edit map is intentionally empty until the human/LLM review is complete.  The
tool also exports a compact review sheet so decisions can be audited without
consulting model evaluation predictions.
"""

from __future__ import annotations

import argparse
import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any


# (sample_id, track_id) -> (current_energy, desired_energy, reason)
ENERGY_EDITS: dict[tuple[str, str], tuple[str, str, str]] = {
    ("xiguaba_020", "person_01"): (
        "medium", "medium",
        "专注保护和随设施调整主要体现受控照护；没有明确的高心理唤醒，期望也是稳定可控。",
    ),
    ("xiguaba_031", "person_01"): (
        "medium", "medium",
        "希望顾虑被重视并恢复掌控仍属于正常清醒参与，不是困倦、退缩或深度放松。",
    ),
    ("xiguaba_033", "person_01"): (
        "medium", "medium",
        "从容、耐心并确认照护方法有效属于稳定投入；旧标准对此类照护目标使用 medium。",
    ),
    ("yitong_002", "person_01"): (
        "medium", "medium",
        "镇定可靠且随时回应婴儿不安是受调节的照护投入，而非低唤醒休息状态。",
    ),
    ("yitong_022", "person_01"): (
        "medium", "medium",
        "成人持续前倾关注并引导哭泣幼童表达，当前和期望均为稳定主动参与。",
    ),
    ("yitong_037", "person_01"): (
        "medium", "medium",
        "近距离关注、安抚和尝试沟通属于正常照护动员；安心理解不等同于低精力。",
    ),
    ("yitong_038", "person_01"): (
        "unknown", "unknown",
        "面部、双手、言语和互动均不可观察；静止姿态本身不足以把心理 Energy 判为 low。",
    ),
    ("yitong_052", "person_01"): (
        "medium", "medium",
        "获得合作后满意欣慰仍是正常互动参与，没有明确的休息、退缩或降唤醒目标。",
    ),
    ("yitong_056", "person_01"): (
        "medium", "medium",
        "期望保持冷静、有保护力并配合诊疗，需要持续稳定投入，不应因“镇定”自动降为 low。",
    ),
}
LEVELS = {"low", "medium", "high", "unknown"}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def people_of(row: dict[str, Any]) -> list[dict[str, Any]]:
    if "result" in row:
        return row["result"]["people"]
    return row["response"]["people"]


def compact_record(row: dict[str, Any], person: dict[str, Any]) -> dict[str, Any]:
    current = person["current_mental_state"]
    desired = person["desired_next_mental_and_interaction_state"]
    return {
        "sample_id": row["sample_id"],
        "track_id": person["track_id"],
        "person": person["person_description"],
        "current_emotion": current["emotion"],
        "current_energy": current["energy"],
        "need_or_concern": current["current_need_or_concern"],
        "communication_intent": current["communication_intent"],
        "desired_emotion": desired["desired_emotion"],
        "desired_energy": desired["desired_energy"],
        "desired_self_state": desired["desired_self_state"],
        "desired_interaction_state": desired["desired_interaction_state"],
        "evidence": person["observed_evidence"],
        "uncertainty_notes": (row.get("result") or row.get("response", {})).get("uncertainty_notes", []),
    }


def without_energy(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized = copy.deepcopy(rows)
    for row in normalized:
        for person in people_of(row):
            person["current_mental_state"]["energy"] = "<ENERGY>"
            person["desired_next_mental_and_interaction_state"]["desired_energy"] = "<ENERGY>"
        for mirror in (row.get("result") or {}).get("prediction", {}).values():
            mirror["current_mental_state"]["energy"] = "<ENERGY>"
            mirror["desired_next_mental_and_interaction_state"]["desired_energy"] = "<ENERGY>"
    return normalized


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--review-output", type=Path)
    parser.add_argument("--summary-output", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--allow-edit-subset", action="store_true")
    args = parser.parse_args()

    rows = read_jsonl(args.input)
    original_rows = copy.deepcopy(rows)
    ids = [str(row["sample_id"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate sample IDs")
    if any(not people_of(row) for row in rows):
        raise RuntimeError("Every row must contain at least one adult")

    if args.review_output:
        args.review_output.parent.mkdir(parents=True, exist_ok=True)
        args.review_output.write_text(
            "".join(
                json.dumps(compact_record(row, person), ensure_ascii=False) + "\n"
                for row in rows for person in people_of(row)
            ),
            encoding="utf-8",
        )
        person_count = sum(len(people_of(row)) for row in rows)
        print(f"Wrote {person_count} person review records from {len(rows)} samples to {args.review_output}")

    if args.summary_output:
        lines = []
        for row in rows:
            for person in people_of(row):
                current = person["current_mental_state"]
                desired = person["desired_next_mental_and_interaction_state"]
                lines.append("\t".join([
                    str(row["sample_id"]), str(person["track_id"]),
                    current["emotion"]["label"], current["emotion"]["intensity"], current["energy"],
                    desired["desired_emotion"]["label"], desired["desired_emotion"]["intensity"],
                    desired["desired_energy"], desired["desired_self_state"],
                ]))
        args.summary_output.parent.mkdir(parents=True, exist_ok=True)
        args.summary_output.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Wrote {len(lines)} compact review lines to {args.summary_output}")

    if not args.output:
        return

    available_keys = {
        (str(row["sample_id"]), str(person["track_id"]))
        for row in rows for person in people_of(row)
    }
    unknown_keys = set(ENERGY_EDITS) - available_keys
    if unknown_keys and not args.allow_edit_subset:
        raise RuntimeError(f"Edits reference missing people: {sorted(unknown_keys)}")
    audit = []
    before_current: Counter[str] = Counter()
    before_desired: Counter[str] = Counter()
    after_current: Counter[str] = Counter()
    after_desired: Counter[str] = Counter()
    for row in rows:
        sample_id = str(row["sample_id"])
        for person in people_of(row):
            track_id = str(person["track_id"])
            key = (sample_id, track_id)
            current = person["current_mental_state"]
            desired = person["desired_next_mental_and_interaction_state"]
            old_current, old_desired = current["energy"], desired["desired_energy"]
            before_current[old_current] += 1
            before_desired[old_desired] += 1
            if key in ENERGY_EDITS:
                new_current, new_desired, reason = ENERGY_EDITS[key]
                if new_current not in LEVELS or new_desired not in LEVELS:
                    raise RuntimeError(f"Invalid level in {key}: {ENERGY_EDITS[key]}")
                current["energy"] = new_current
                desired["desired_energy"] = new_desired
                mirror = (row.get("result") or {}).get("prediction", {}).get(track_id)
                if mirror is not None:
                    mirror["current_mental_state"]["energy"] = new_current
                    mirror["desired_next_mental_and_interaction_state"]["desired_energy"] = new_desired
                audit.append({
                    "sample_id": sample_id,
                    "track_id": track_id,
                    "current_energy": {"before": old_current, "after": new_current},
                    "desired_energy": {"before": old_desired, "after": new_desired},
                    "reason": reason,
                })
            after_current[current["energy"]] += 1
            after_desired[desired["desired_energy"]] += 1

    if without_energy(original_rows) != without_energy(rows):
        raise RuntimeError("Relabel changed fields outside current/desired Energy")
    for row in rows:
        mirrors = (row.get("result") or {}).get("prediction", {})
        for person in people_of(row):
            mirror = mirrors.get(str(person["track_id"]))
            if mirror is None:
                continue
            if mirror["current_mental_state"]["energy"] != person["current_mental_state"]["energy"]:
                raise RuntimeError(f"Current Energy mirror mismatch: {row['sample_id']} {person['track_id']}")
            if mirror["desired_next_mental_and_interaction_state"]["desired_energy"] != person["desired_next_mental_and_interaction_state"]["desired_energy"]:
                raise RuntimeError(f"Desired Energy mirror mismatch: {row['sample_id']} {person['track_id']}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    report = {
        "rubric": {
            "low": "clear low psychological arousal: sleepy, fatigued, deeply relaxed, withdrawn",
            "medium": "normally awake, regulated engagement; legacy default absent strong cues",
            "high": "clear heightened arousal or mobilization: excitement, urgency, intense anxiety/conflict",
            "desired": "preserve current level unless the desired internal state clearly changes arousal",
            "exclusion": "physical movement alone does not determine Energy",
        },
        "rows": len(rows),
        "changed_rows": len(audit),
        "distribution": {
            "before_current": dict(before_current),
            "after_current": dict(after_current),
            "before_desired": dict(before_desired),
            "after_desired": dict(after_desired),
        },
        "edits": audit,
    }
    audit_path = args.output.with_suffix(".energy-audit.json")
    audit_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} rows with {len(audit)} reviewed edits; audit={audit_path}")


if __name__ == "__main__":
    main()
