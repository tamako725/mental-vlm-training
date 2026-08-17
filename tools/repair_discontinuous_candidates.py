from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.audit_candidate_continuity import hard_scene_changes
from tools.propose_interaction_clips import write_contact_sheet


def read_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Propose continuous replacement windows for flagged candidates")
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=8.0)
    parser.add_argument("--search-padding", type=float, default=12.0)
    args = parser.parse_args()

    candidates = {str(row["candidate_id"]): row for row in read_jsonl(args.candidates)}
    flagged = [row for row in read_jsonl(args.audit) if row["continuity_status"] != "passed_automatic_check"]
    contacts = args.output_dir / "contact_sheets"
    contacts.mkdir(parents=True, exist_ok=True)
    repaired: list[dict[str, object]] = []

    for audit_row in flagged:
        old_id = str(audit_row["candidate_id"])
        row = candidates[old_id]
        source = args.data_root / str(row["source_file"])
        old_start = float(row["proposed_start_sec"])
        old_end = float(row["proposed_end_sec"])
        source_duration = float(row["source_duration_sec"])
        search_start = max(0.0, old_start - args.search_padding)
        search_end = min(source_duration, old_end + args.search_padding)
        cuts = [float(item["seconds"]) for item in hard_scene_changes(source, search_start, search_end)]
        boundaries = [search_start, *cuts, search_end]
        hits = [float(value) for value in row.get("cooccurrence_hits", [])]
        old_center = (old_start + old_end) / 2.0
        options: list[tuple[float, float, float]] = []
        for left, right in zip(boundaries, boundaries[1:]):
            safe_left = left + (0.3 if left != search_start else 0.0)
            safe_right = right - (0.3 if right != search_end else 0.0)
            if safe_right - safe_left < args.duration:
                continue
            for anchor in (safe_left, max(safe_left, min(old_center - args.duration / 2.0, safe_right - args.duration)), safe_right - args.duration):
                start = round(anchor, 2)
                end = round(start + args.duration, 2)
                hit_count = sum(start <= hit <= end for hit in hits)
                center_distance = abs((start + end) / 2.0 - old_center)
                overlap = max(0.0, min(end, old_end) - max(start, old_start))
                score = hit_count * 20.0 + overlap * 2.0 - center_distance
                options.append((score, start, end))
        if not options:
            print(f"NO_REPAIR {old_id}")
            continue
        _, start, end = max(options)
        new_id = f"{old_id}_r{int(round(start * 10)):06d}_{int(round(end * 10)):06d}"
        contact = contacts / f"{new_id}.jpg"
        write_contact_sheet(source, start, end, contact)
        repaired.append({
            **row,
            "candidate_id": new_id,
            "replaces_candidate_id": old_id,
            "proposed_start_sec": start,
            "proposed_end_sec": end,
            "proposed_duration_sec": round(end - start, 2),
            "contact_sheet": contact.relative_to(args.output_dir).as_posix(),
            "repair_search_cuts": cuts,
            "review_status": "pending_repair_review",
        })
        print(f"{old_id} -> {start:.2f}-{end:.2f} cuts={len(cuts)}")

    output = args.output_dir / "candidates.jsonl"
    output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in repaired), encoding="utf-8")
    print(f"Wrote {len(repaired)} repaired candidates to {output}")


if __name__ == "__main__":
    main()
