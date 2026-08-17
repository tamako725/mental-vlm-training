from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mental_vlm.schema import RawMentalVideoInput


DATA_ROOT = ROOT / "data" / "real_interaction_clips"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def media_notes(policy: dict[str, Any]) -> dict[str, Any]:
    profile = str(policy.get("audio_profile") or "")
    speech_priority = str(policy.get("speech_priority") or "unknown")
    speech_reliability = {
        "high": "high",
        "conditional": "conditional",
        "low": "low",
    }.get(speech_priority, "unknown")
    return {
        "background_music": "present" if "bgm" in profile else "possible",
        "decorative_sound_effects": (
            "present" if "sound_effects" in profile else "possible"
        ),
        "embedded_subtitles": "possible",
        "narration_or_dubbing": "unknown",
        "postproduction_editing": "present",
        "speech_reliability": speech_reliability,
        "processing_note": str(policy.get("processing_note") or "媒体证据需先判断来源和可靠性。"),
    }


def build_records(
    manifest: list[dict[str, Any]],
    policies: dict[str, Any],
    context_ratio: float,
    target_agent: str,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in manifest:
        duration = float(row["clip_duration_sec"])
        context_end = round(duration * context_ratio, 2)
        creator_id = str(row["creator_id"])
        record = RawMentalVideoInput.model_validate(
            {
                "schema_version": "mental_raw_video_input.v0.1",
                "sample_id": str(row["clip_id"]),
                "modality": "video",
                "target_agent": target_agent,
                "story": {
                    "video": str(row["file"]),
                    "scene_context": (
                        "Real human interaction footage. Follow target_agent strictly. "
                        "Children, babies, bystanders, and other family members are interaction objects "
                        "unless target_agent explicitly includes them."
                    ),
                },
                "prediction_boundary": {
                    "start_seconds": 0.0,
                    "end_seconds": context_end,
                },
                "media_integrity": media_notes((policies.get("policies") or {}).get(creator_id) or {}),
            }
        )
        records.append(record.model_dump(mode="json"))
    return records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build official-level raw-video inference input without mental labels"
    )
    parser.add_argument("--manifest", type=Path, default=DATA_ROOT / "manifest.jsonl")
    parser.add_argument(
        "--audio-policy", type=Path, default=DATA_ROOT / "audio_review_policy.json"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA_ROOT / "inference" / "v0.1" / "raw_video_inputs.jsonl",
    )
    parser.add_argument("--context-ratio", type=float, default=0.65)
    parser.add_argument(
        "--target-agent",
        default="all observable humans in the context window",
        help="Natural-language definition of which human target(s) to predict",
    )
    args = parser.parse_args()
    if not 0.0 < args.context_ratio < 1.0:
        raise SystemExit("--context-ratio must be between 0 and 1")
    manifest = read_jsonl(args.manifest)
    policies = json.loads(args.audio_policy.read_text(encoding="utf-8"))
    records = build_records(manifest, policies, args.context_ratio, args.target_agent)
    TypeAdapter(list[RawMentalVideoInput]).validate_python(records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records),
        encoding="utf-8",
    )
    print(f"Wrote {len(records)} raw-video inference records to {args.output}")


if __name__ == "__main__":
    main()
