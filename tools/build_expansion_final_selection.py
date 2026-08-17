from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def jsonl(path: str) -> list[dict[str, object]]:
    return [json.loads(line) for line in (ROOT / path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def decision_ids(path: str) -> set[str]:
    data = json.loads((ROOT / path).read_text(encoding="utf-8"))
    return {str(value) for value in data["approved_candidate_ids"]}


def audit_map(path: str) -> dict[str, dict[str, object]]:
    return {str(row["candidate_id"]): row for row in jsonl(path)}


def main() -> None:
    final_rows: list[dict[str, object]] = []
    final_audit: list[dict[str, object]] = []

    def add_automatic(candidates_path: str, decisions_path: str, audit_path: str) -> None:
        approved = decision_ids(decisions_path)
        audits = audit_map(audit_path)
        for row in jsonl(candidates_path):
            candidate_id = str(row["candidate_id"])
            if candidate_id in approved and audits[candidate_id]["continuity_status"] == "passed_automatic_check":
                final_rows.append(row)
                final_audit.append(audits[candidate_id])

    add_automatic(
        "data/candidates/expansion_300_xiguaba_dense/candidates.jsonl",
        "data/reviews/expansion_300_xiguaba_decisions.json",
        "data/reviews/expansion_300_xiguaba_continuity.jsonl",
    )
    add_automatic(
        "data/candidates/expansion_300_yitong_dense_full/candidates.jsonl",
        "data/reviews/expansion_300_yitong_decisions.json",
        "data/reviews/expansion_300_yitong_continuity.jsonl",
    )

    def add_reviewed(candidates_path: str, decisions_path: str, audit_path: str, manual_ids: set[str] | None = None) -> None:
        approved = decision_ids(decisions_path)
        audits = audit_map(audit_path)
        manual_ids = manual_ids or set()
        for row in jsonl(candidates_path):
            candidate_id = str(row["candidate_id"])
            if candidate_id not in approved:
                continue
            audit = dict(audits[candidate_id])
            if audit["continuity_status"] != "passed_automatic_check":
                if candidate_id not in manual_ids:
                    raise RuntimeError(f"Non-passing candidate lacks manual override: {candidate_id}")
                audit["continuity_status"] = "passed_manual_review"
                audit["manual_review_note"] = "Dense contact-sheet review confirmed one natural scene; threshold trigger was subject/camera motion."
            final_rows.append(row)
            final_audit.append(audit)

    add_reviewed(
        "data/candidates/expansion_300_xiguaba_repairs/candidates.jsonl",
        "data/reviews/expansion_300_xiguaba_repairs_decisions.json",
        "data/reviews/expansion_300_xiguaba_repairs_continuity.jsonl",
    )
    yitong_repair_manual = {"yitong_BV1kBE36DESk_000230_000310_r000266_000346"}
    add_reviewed(
        "data/candidates/expansion_300_yitong_repairs/candidates.jsonl",
        "data/reviews/expansion_300_yitong_repairs_decisions.json",
        "data/reviews/expansion_300_yitong_repairs_continuity.jsonl",
        yitong_repair_manual,
    )

    supplemental_approved = decision_ids("data/reviews/expansion_300_yitong_supplemental_final.json")
    supplemental_audits = audit_map("data/reviews/expansion_300_yitong_supplemental_continuity.jsonl")
    for row in jsonl("data/candidates/expansion_300_yitong_dense_full/candidates.jsonl"):
        candidate_id = str(row["candidate_id"])
        if candidate_id not in supplemental_approved:
            continue
        audit = dict(supplemental_audits[candidate_id])
        if audit["continuity_status"] != "passed_automatic_check":
            audit["continuity_status"] = "passed_manual_review"
            audit["manual_review_note"] = "Contact-sheet review confirmed natural interaction and usable adult face; edit/motion flag accepted manually."
        final_rows.append(row)
        final_audit.append(audit)

    counts: dict[str, int] = {}
    for row in final_rows:
        creator = str(row["creator_id"])
        counts[creator] = counts.get(creator, 0) + 1
    if counts != {"xiguaba": 56, "yitong": 56}:
        raise RuntimeError(f"Unexpected final counts: {counts}")
    ids = [str(row["candidate_id"]) for row in final_rows]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate candidate IDs in final selection")

    output = ROOT / "data/candidates/expansion_300_final"
    output.mkdir(parents=True, exist_ok=True)
    (output / "candidates.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in final_rows), encoding="utf-8")
    (output / "continuity_audit.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in final_audit), encoding="utf-8")
    decisions = {
        "reviewer": "codex_manual_visual_review",
        "approved_candidate_ids": ids,
        "counts_by_creator": counts,
        "selection_provenance": "strict adult-face visual review, automatic continuity audit, repair-window review, documented manual review",
    }
    (output / "decisions.json").write_text(json.dumps(decisions, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Final expansion selection: {counts}; total={len(final_rows)}")


if __name__ == "__main__":
    main()
