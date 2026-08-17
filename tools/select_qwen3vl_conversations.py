"""Select Qwen3-VL conversation records by metadata fields."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

def main(args):
    rows = [json.loads(x) for x in args.input.read_text(encoding="utf-8").splitlines() if x]
    selected = []
    creators = set(args.creator or [])
    for row in rows:
        if args.require_target_agent and not row.get("target_agent"):
            continue
        if creators and row.get("creator_id") not in creators:
            continue
        selected.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in selected) + "\n", encoding="utf-8")
    print(json.dumps({"input": len(rows), "selected": len(selected), "output": str(args.output)}, ensure_ascii=False))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--creator", nargs="*")
    parser.add_argument("--require-target-agent", action="store_true")
    main(parser.parse_args())
