from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mental_vlm.utils import read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--min-confidence", type=float, default=0.72)
    parser.add_argument("--max-people", type=int, default=3)
    parser.add_argument(
        "--purpose",
        choices=["retry", "review"],
        default="retry",
        help="Only changes the summary wording; selection rules are identical.",
    )
    args = parser.parse_args()

    retry_rows = []
    for row in read_jsonl(args.predictions):
        sample_id = str(row.get("sample_id") or "")
        result = row.get("result") or {}
        reasons = []
        if result.get("status") != "success":
            reasons.append("schema_or_generation_failure")
        if result.get("training_eligible") is not True:
            reasons.append("mental_quality_gate_failed")
        people = result.get("people") or []
        if len(people) > args.max_people:
            reasons.append("unusually_many_people")
        low_people = [
            str(person.get("track_id") or "")
            for person in people
            if float(person.get("confidence") or 0.0) < args.min_confidence
        ]
        if low_people:
            reasons.append("low_confidence:" + ",".join(low_people))
        if reasons:
            retry_rows.append({"sample_id": sample_id, "reasons": reasons})

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in retry_rows),
        encoding="utf-8",
    )
    destination = "human review" if args.purpose == "review" else "medium-reasoning retry"
    print(f"Selected {len(retry_rows)} samples for {destination}: {output}")


if __name__ == "__main__":
    main()
