"""Build an evaluation subset whose prompt explicitly defines Energy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


RUBRIC = (
    "\n- Energy 表示人物自身的心理唤醒/动员程度，不是动作幅度，也不要把互动对象的兴奋或哭闹直接归给目标人物。"
    "\n- energy=low：明确困倦、疲惫、深度放松、退缩或低唤醒；"
    "medium：正常清醒、受调节且稳定投入，证据不足以支持两端时使用；"
    "high：目标人物自身明显兴奋、紧迫、强烈焦虑或高度动员。"
    "\n- desired_energy 根据期望的内部唤醒状态判断；除非明确希望休息/降唤醒或提高动员，否则保持当前档位。\n"
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--creator", help="Optional creator_id filter; omit it to process the complete input set.")
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    selected = []
    for row in rows:
        if args.creator and row.get("creator_id") != args.creator:
            continue
        clone = json.loads(json.dumps(row, ensure_ascii=False))
        prompt = clone["conversations"][0]["value"]
        marker = "- 自由文本使用简体中文"
        if marker not in prompt:
            raise RuntimeError(f"Prompt marker missing for {row['id']}")
        clone["conversations"][0]["value"] = prompt.replace(marker, RUBRIC + marker, 1)
        selected.append(clone)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in selected),
        encoding="utf-8",
    )
    scope = f"creator={args.creator}" if args.creator else "all creators"
    print(f"Wrote {len(selected)} records ({scope}) with explicit Energy rubric to {args.output}")


if __name__ == "__main__":
    main()
