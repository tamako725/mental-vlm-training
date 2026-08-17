"""Audit energy distributions and prediction confusion for Qwen3-VL data."""
from __future__ import annotations
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

def rows(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]

def energies(answer):
    out = []
    for person in answer.get("people", []):
        out.append((person["current_mental_state"]["energy"],
                    person["desired_next_mental_and_interaction_state"]["desired_energy"]))
    return out

def main(args):
    report = {"label_distribution": {}, "evaluations": {}}
    for split in ("train", "val", "test"):
        counts = defaultdict(lambda: {"current": Counter(), "desired": Counter(), "people": 0})
        for row in rows(args.training_root / split / "conversations.jsonl"):
            answer = json.loads(row["conversations"][1]["value"])
            for current, desired in energies(answer):
                item = counts[row.get("creator_id", "unknown")]
                item["current"][current] += 1
                item["desired"][desired] += 1
                item["people"] += 1
        report["label_distribution"][split] = {
            creator: {"people": x["people"], "current": dict(x["current"]), "desired": dict(x["desired"])}
            for creator, x in sorted(counts.items())
        }

    for name, path in (("expansion_val", args.val_predictions), ("expanded_test", args.test_predictions)):
        confusion = {"current": Counter(), "desired": Counter()}
        by_creator = defaultdict(lambda: {"current": Counter(), "desired": Counter(), "errors": []})
        for row in rows(path):
            creator = Path(row["video"]).parent.name
            pred, ref = row.get("parsed_prediction") or {}, row.get("reference") or {}
            for pp, rp in zip(pred.get("people", []), ref.get("people", [])):
                pc, pd = energies({"people": [pp]})[0]
                rc, rd = energies({"people": [rp]})[0]
                confusion["current"][(rc, pc)] += 1
                confusion["desired"][(rd, pd)] += 1
                by_creator[creator]["current"][(rc, pc)] += 1
                by_creator[creator]["desired"][(rd, pd)] += 1
                if pc != rc or pd != rd:
                    by_creator[creator]["errors"].append({
                        "id": row["id"], "current": {"ref": rc, "pred": pc},
                        "desired": {"ref": rd, "pred": pd},
                    })
        encode = lambda c: {f"{a}->{b}": n for (a, b), n in sorted(c.items())}
        report["evaluations"][name] = {
            "current_confusion": encode(confusion["current"]),
            "desired_confusion": encode(confusion["desired"]),
            "by_creator": {
                k: {"current_confusion": encode(v["current"]), "desired_confusion": encode(v["desired"]), "errors": v["errors"]}
                for k, v in sorted(by_creator.items())
            },
        }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--training-root", type=Path, required=True)
    p.add_argument("--val-predictions", type=Path, required=True)
    p.add_argument("--test-predictions", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())
