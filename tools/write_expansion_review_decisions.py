from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_rows(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_decisions(path: Path, rows: list[dict[str, object]], approved_indices: set[int], note: str) -> None:
    approved = [str(row["candidate_id"]) for index, row in enumerate(rows, 1) if index in approved_indices]
    rejected = [str(row["candidate_id"]) for index, row in enumerate(rows, 1) if index not in approved_indices]
    payload = {
        "reviewer": "codex_manual_visual_review",
        "criteria": "natural daily-life adult-child interaction; adult face visible enough for mental-state inference; reject child-only, hands/body/back-only, staged or polished-vlog shots",
        "note": note,
        "approved_candidate_ids": approved,
        "rejected_candidate_ids": rejected,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{path}: approved={len(approved)} rejected={len(rejected)}")


def main() -> None:
    xiguaba_rows = read_rows(ROOT / "data/candidates/expansion_300_xiguaba_dense/candidates.jsonl")
    xiguaba_rejected = {21, 26, 27, 34, 35, 38, 52, 61, 62, 66}
    write_decisions(
        ROOT / "data/reviews/expansion_300_xiguaba_decisions.json",
        xiguaba_rows,
        set(range(1, len(xiguaba_rows) + 1)) - xiguaba_rejected,
        "All 66 contact-sheet candidates were visually reviewed; exactly 56 passed.",
    )

    yitong_rows = read_rows(ROOT / "data/candidates/expansion_300_yitong_dense_full/candidates.jsonl")
    yitong_approved = {
        12, 15, 16, 17, 19, 20, 29, 36, 38, 39, 40, 41, 48, 52, 53,
        78, 79, 84, 121, 123, 128, 129, 135, 138, 139, 140, 141, 143,
        147, 148, 154, 155, 156, 158, 159, 160, 161, 162, 163, 164, 165,
        169, 183, 184, 187, 188, 190, 191, 192, 193, 194, 196, 202, 203,
        205, 206,
    }
    write_decisions(
        ROOT / "data/reviews/expansion_300_yitong_decisions.json",
        yitong_rows,
        yitong_approved,
        "All 209 contact-sheet candidates were visually reviewed; exactly 56 passed strict adult-face visibility screening.",
    )

    # Second-pass pool for replacing approved clips that failed the continuity audit.
    yitong_supplemental = {
        18, 30, 31, 32, 33, 54, 55, 56, 57, 58, 77, 80, 81, 122,
        130, 131, 132, 134, 142, 145, 146, 166, 167, 168, 198, 200, 201, 207,
    }
    write_decisions(
        ROOT / "data/reviews/expansion_300_yitong_supplemental_decisions.json",
        yitong_rows,
        yitong_supplemental,
        "Second-pass replacement pool selected for detailed face/continuity review.",
    )

    yitong_supplemental_final = {32, 33, 55, 56, 57, 58, 77, 122, 130, 131, 134, 167, 200, 201}
    write_decisions(
        ROOT / "data/reviews/expansion_300_yitong_supplemental_final.json",
        yitong_rows,
        yitong_supplemental_final,
        "Fourteen replacements passed detailed visual review; eight cut flags were manually reviewed as natural-life footage.",
    )

    xiguaba_repairs = read_rows(ROOT / "data/candidates/expansion_300_xiguaba_repairs/candidates.jsonl")
    write_decisions(
        ROOT / "data/reviews/expansion_300_xiguaba_repairs_decisions.json",
        xiguaba_repairs,
        set(range(1, len(xiguaba_repairs) + 1)),
        "All four continuous replacement windows passed manual adult-face and interaction review.",
    )

    yitong_repairs = read_rows(ROOT / "data/candidates/expansion_300_yitong_repairs/candidates.jsonl")
    yitong_repair_approved = {1, 5, 7, 8, 10, 12, 14, 15, 18, 20, 21, 22, 23}
    write_decisions(
        ROOT / "data/reviews/expansion_300_yitong_repairs_decisions.json",
        yitong_repairs,
        yitong_repair_approved,
        "Thirteen continuous replacement windows passed manual adult-face and interaction review.",
    )


if __name__ == "__main__":
    main()
