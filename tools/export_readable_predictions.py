from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mental_vlm.utils import read_jsonl


def state_text(state: dict[str, Any]) -> str:
    attitudes = state.get("attitude_and_trust") or []
    attitude_text = "；".join(
        f"对{item.get('target', '互动对象')}：{item.get('stance', '未知')}（信任 {item.get('trust', 'unknown')}）"
        for item in attitudes
    ) or "未可靠判断"
    preference = (state.get("interaction_preferences") or {}).get("value") or "未可靠判断"
    boundary = (state.get("interaction_boundaries") or {}).get("value") or "未可靠判断"
    return "\n".join(
        [
            f"- 情绪：{(state.get('emotion') or {}).get('label', '未知')}",
            f"- 精力：{(state.get('energy') or {}).get('level', 'unknown')}，趋势 {(state.get('energy') or {}).get('trend', 'unknown')}",
            f"- 短期目标：{(state.get('short_term_goal') or {}).get('value', '未知')}",
            f"- 交流意图：{(state.get('communication_intent') or {}).get('value', '未知')}",
            f"- 态度/信任：{attitude_text}",
            f"- 互动偏好：{preference}",
            f"- 互动边界：{boundary}",
        ]
    )


def expectation_text(person: dict[str, Any]) -> str:
    current = person.get("current_mental_state") or {}
    desired = person.get("desired_next_mental_and_interaction_state") or {}
    emotion = current.get("emotion") or {}
    desired_emotion = desired.get("desired_emotion") or {}
    return "\n".join(
        [
            f"- 当前情绪：{emotion.get('label', '未知')}（{emotion.get('valence', 'unknown')} / {emotion.get('intensity', 'unknown')}）",
            f"- 当前精力：{current.get('energy', 'unknown')}",
            f"- 当前关注：{current.get('attention_focus', '未知')}",
            f"- 当前需要/顾虑：{current.get('current_need_or_concern', '未知')}",
            f"- 当前交流意图：{current.get('communication_intent', '未知')}",
            f"- 期望情绪：{desired_emotion.get('label', '未知')}（{desired_emotion.get('valence', 'unknown')} / {desired_emotion.get('intensity', 'unknown')}）",
            f"- 期望自身状态：{desired.get('desired_self_state', '未知')}",
            f"- 期望互动关系状态：{desired.get('desired_interaction_state', '未知')}",
            f"- 互动偏好：{desired.get('interaction_preference') or '未可靠判断'}",
            f"- 互动边界：{desired.get('interaction_boundary') or '未可靠判断'}",
            f"- 置信度：{person.get('confidence', 0)}",
        ]
    )


def creator_map(manifest_path: Path) -> dict[str, dict[str, Any]]:
    return {str(row["clip_id"]): row for row in read_jsonl(manifest_path)}


def export(predictions_path: Path, manifest_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    sources = creator_map(manifest_path)
    rows: list[dict[str, Any]] = []
    prediction_kind = (
        "mental_expectation"
        if any(
            "desired_next_mental_and_interaction_state" in person
            for record in read_jsonl(predictions_path)
            for person in ((record.get("result") or {}).get("people") or [])
        )
        else "next_mental_state"
    )
    markdown = [
        "# 当前心理状态与期望的下一心理/互动状态"
        if prediction_kind == "mental_expectation"
        else "# 下一步人物心理状态预测",
        "",
    ]
    current_creator = None
    for record in read_jsonl(predictions_path):
        sample_id = str(record.get("sample_id") or "")
        result = record.get("result") or {}
        source = sources.get(sample_id, {})
        creator = str(source.get("creator_name") or source.get("creator_id") or "未知博主")
        if creator != current_creator:
            markdown.extend([f"## {creator}", ""])
            current_creator = creator
        markdown.extend(
            [
                f"### {sample_id}｜{source.get('source_title', '')}",
                "",
                f"- 切片文件：`{source.get('file', '')}`",
                f"- 预测时点：切片开始后 {(result.get('prediction_boundary') or {}).get('end_seconds', '未知')} 秒",
                f"- 场景：{result.get('scene_summary') or '未提供'}",
                "",
            ]
        )
        if result.get("status") != "success":
            markdown.extend([f"预测失败：{result.get('error_message', '未知错误')}", ""])
            continue
        for person in result.get("people") or []:
            description = person.get("person_description") or person.get("track_id") or "未知人物"
            if "desired_next_mental_and_interaction_state" in person:
                markdown.extend(
                    [
                        f"#### {person.get('track_id')}｜{description}",
                        "",
                        expectation_text(person),
                        "",
                    ]
                )
                current = person.get("current_mental_state") or {}
                desired = person.get("desired_next_mental_and_interaction_state") or {}
                rows.append(
                    {
                        "creator_id": source.get("creator_id"),
                        "creator_name": creator,
                        "sample_id": sample_id,
                        "clip_file": source.get("file"),
                        "source_title": source.get("source_title"),
                        "prediction_at_seconds": (result.get("prediction_boundary") or {}).get("end_seconds"),
                        "track_id": person.get("track_id"),
                        "person_description": description,
                        "observation_mode": person.get("observation_mode"),
                        "current_mental_state_json": json.dumps(current, ensure_ascii=False),
                        "desired_next_mental_and_interaction_state_json": json.dumps(desired, ensure_ascii=False),
                        "desired_self_state": desired.get("desired_self_state"),
                        "desired_interaction_state": desired.get("desired_interaction_state"),
                        "confidence": person.get("confidence"),
                        "training_eligible": result.get("training_eligible"),
                    }
                )
                continue
            state = person.get("next_mental_state") or {}
            markdown.extend([f"#### {person.get('track_id')}｜{description}", "", state_text(state), ""])
            rows.append(
                {
                    "creator_id": source.get("creator_id"),
                    "creator_name": creator,
                    "sample_id": sample_id,
                    "clip_file": source.get("file"),
                    "source_title": source.get("source_title"),
                    "prediction_at_seconds": (result.get("prediction_boundary") or {}).get("end_seconds"),
                    "track_id": person.get("track_id"),
                    "person_description": description,
                    "observation_mode": person.get("observation_mode"),
                    "emotion": (state.get("emotion") or {}).get("label"),
                    "energy": (state.get("energy") or {}).get("level"),
                    "energy_trend": (state.get("energy") or {}).get("trend"),
                    "short_term_goal": (state.get("short_term_goal") or {}).get("value"),
                    "communication_intent": (state.get("communication_intent") or {}).get("value"),
                    "attitude_and_trust": json.dumps(state.get("attitude_and_trust") or [], ensure_ascii=False),
                    "interaction_preferences": (state.get("interaction_preferences") or {}).get("value"),
                    "interaction_boundaries": (state.get("interaction_boundaries") or {}).get("value"),
                    "next_mental_state_json": json.dumps(state, ensure_ascii=False),
                }
            )
    stem = (
        "mental_state_expectations"
        if rows and "desired_interaction_state" in rows[0]
        else "next_mental_states"
    )
    (output_dir / f"{stem}.zh-CN.md").write_text("\n".join(markdown), encoding="utf-8")
    with (output_dir / f"{stem}.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["sample_id"])
        writer.writeheader()
        writer.writerows(rows)
    with (output_dir / f"{stem}.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Exported {len(rows)} person predictions to {output_dir} ({stem})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    export(Path(args.predictions), Path(args.manifest), Path(args.output_dir))


if __name__ == "__main__":
    main()
