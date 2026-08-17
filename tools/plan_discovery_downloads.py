from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


PET_TERMS = ("猫", "狗", "猪咪", "宠物", "毛孩子", "橘", "喵", "旺财", "财哥")
NON_PET_TERMS = ("熊猫",)
SLEEP_TERMS = ("睡", "午睡", "赖床", "被窝", "保暖", "枕头")
GROOM_TERMS = ("洗澡", "洗猫", "梳毛", "刷牙")
MEMORIAL_TERMS = ("离别", "结束啦", "去过喵星", "倒计时", "再见")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def category(title: str) -> str:
    if any(term in title for term in GROOM_TERMS):
        return "grooming"
    if any(term in title for term in SLEEP_TERMS):
        return "sleeping"
    return "other"


def relevant(creator: str, title: str) -> tuple[bool, str]:
    normalized_title = title
    for term in NON_PET_TERMS:
        normalized_title = normalized_title.replace(term, "")
    if creator == "xiaoxiaoke" and not any(term in normalized_title for term in PET_TERMS):
        return False, "xiaoxiaoke_non_pet_title"
    if any(term in title for term in MEMORIAL_TERMS):
        return False, "memorial_or_goodbye_theme"
    return True, "creator_relevant"


def main() -> None:
    parser = argparse.ArgumentParser(description="Plan a balanced, auditable download batch from discovery metadata")
    parser.add_argument("--discovery-dir", type=Path, required=True)
    parser.add_argument("--sources-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-tico", type=int, default=24)
    parser.add_argument("--per-mengxiaoxi", type=int, default=24)
    parser.add_argument("--per-xiaoxiaoke", type=int, default=12)
    parser.add_argument("--per-xiguaba", type=int, default=0)
    parser.add_argument("--per-yitong", type=int, default=0)
    parser.add_argument("--max-sleeping", type=int, default=6)
    parser.add_argument("--max-grooming", type=int, default=5)
    parser.add_argument("--sort-by", choices=("newest", "shortest"), default="newest")
    args = parser.parse_args()

    limits = {
        "tico": args.per_tico,
        "mengxiaoxi": args.per_mengxiaoxi,
        "xiaoxiaoke": args.per_xiaoxiaoke,
        "xiguaba": args.per_xiguaba,
        "yitong": args.per_yitong,
    }
    output_rows: list[dict[str, Any]] = []
    for creator, limit in limits.items():
        if limit <= 0:
            continue
        rows = read_jsonl(args.discovery_dir / f"{creator}.jsonl")
        existing = {path.stem.split(".", 1)[0] for path in (args.sources_root / creator).glob("*.mp4")}
        selected = 0
        category_counts: dict[str, int] = defaultdict(int)
        if args.sort_by == "shortest":
            ordered_rows = sorted(
                rows,
                key=lambda value: (float(value.get("duration_sec") or 0.0), -int(value.get("pubdate") or 0)),
            )
        else:
            ordered_rows = sorted(
                rows,
                key=lambda value: (int(value.get("pubdate") or 0), str(value.get("bvid"))),
                reverse=True,
            )
        for row in ordered_rows:
            bvid = str(row["bvid"])
            title = str(row.get("title") or "")
            item_category = category(title)
            is_relevant, reason = relevant(creator, title)
            status = "selected"
            if bvid in existing:
                status, reason = "rejected", "already_downloaded"
            elif not is_relevant:
                status = "rejected"
            elif selected >= limit:
                status, reason = "rejected", "batch_limit_reached"
            elif item_category == "sleeping" and category_counts[item_category] >= args.max_sleeping:
                status, reason = "rejected", "sleeping_theme_cap"
            elif item_category == "grooming" and category_counts[item_category] >= args.max_grooming:
                status, reason = "rejected", "grooming_theme_cap"
            if status == "selected":
                selected += 1
                category_counts[item_category] += 1
            output_rows.append(
                {
                    **row,
                    "selection_status": status,
                    "selection_reason": reason,
                    "interaction_theme": item_category,
                }
            )
        print(
            f"creator={creator} selected={selected}/{limit} "
            f"themes={dict(category_counts)} existing={len(existing)}",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output_rows),
        encoding="utf-8",
    )
    selected_rows = [row for row in output_rows if row["selection_status"] == "selected"]
    print(
        f"Wrote plan={args.output} selected={len(selected_rows)} "
        f"duration_sec={sum(float(row['duration_sec']) for row in selected_rows):.1f}"
    )


if __name__ == "__main__":
    main()
