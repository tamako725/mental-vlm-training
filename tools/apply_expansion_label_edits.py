from __future__ import annotations

import argparse
import json
from pathlib import Path

EDITS = {
    "yitong_013": "保持从容、亲近并享受陪伴的心理状态",
    "yitong_028": "保持平静、愉悦并感到亲密联结的心理状态",
    "xiguaba_054": "保持放松、亲切且有陪伴感的心理状态",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply explicit Codex-reviewed semantic label edits")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    changed = []
    for row in rows:
        sample_id = str(row["sample_id"])
        if sample_id not in EDITS:
            continue
        people = row["response"]["people"]
        if len(people) != 1:
            raise RuntimeError(f"Expected one adult for {sample_id}, got {len(people)}")
        state = people[0]["desired_next_mental_and_interaction_state"]
        changed.append({"sample_id": sample_id, "before": state["desired_self_state"], "after": EDITS[sample_id]})
        state["desired_self_state"] = EDITS[sample_id]
    if {row["sample_id"] for row in changed} != set(EDITS):
        raise RuntimeError(f"Not all edits were applied: {changed}")
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    audit = args.output.with_suffix(".edits.json")
    audit.write_text(json.dumps(changed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Applied {len(changed)} reviewed edits; audit={audit}")


if __name__ == "__main__":
    main()
