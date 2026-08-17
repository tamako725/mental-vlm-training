from __future__ import annotations

import argparse
import json
from pathlib import Path


def read(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge Codex response JSONL files by sample_id; later files win")
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    merged: dict[str, dict[str, object]] = {}
    order: list[str] = []
    for path in args.input:
        for row in read(path):
            sample_id = str(row["sample_id"])
            if sample_id not in merged:
                order.append(sample_id)
            merged[sample_id] = row
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(merged[sample_id], ensure_ascii=False) + "\n" for sample_id in order),
        encoding="utf-8",
    )
    print(f"Merged {len(merged)} responses from {len(args.input)} files into {args.output}")


if __name__ == "__main__":
    main()
