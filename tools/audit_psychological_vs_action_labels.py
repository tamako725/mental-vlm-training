"""Audit whether mental-state annotation fields collapse into physical actions."""
from __future__ import annotations
import argparse
import json
import re
from collections import Counter
from pathlib import Path

ACTION = re.compile(r"(抱|拥抱|抚摸|摸|拍|推|拉|走|跑|站起|坐下|躺|蹲|拿|放|递|喂|吃|喝|开门|关门|"
                    r"靠近|离开|转身|挥手|指向|牵|抓|追|跳|亲|舔|梳|擦|洗|剪|穿|脱|按|搬|叫醒)")
MENTAL = re.compile(r"(希望|需要|想要|愿意|安心|放松|愉快|开心|满足|被理解|被接纳|信任|亲密|"
                    r"关注|专注|耐心|安全|舒适|平静|稳定|自主|尊重|陪伴|关系|氛围|压力|情绪|状态|感到)")
ACTION_ONLY_START = re.compile(r"^(继续|保持|让|希望|想要|准备|试图)?(抱|拥抱|抚摸|摸|拍|推|拉|走|跑|"
                               r"站起|坐下|躺|拿|放|递|喂|靠近|离开|转身|牵|抓|追|亲|梳|洗)")

FIELDS = {
    "attention_focus": lambda p: p["current_mental_state"].get("attention_focus"),
    "current_need_or_concern": lambda p: p["current_mental_state"].get("current_need_or_concern"),
    "communication_intent": lambda p: p["current_mental_state"].get("communication_intent"),
    "desired_self_state": lambda p: p["desired_next_mental_and_interaction_state"].get("desired_self_state"),
    "desired_interaction_state": lambda p: p["desired_next_mental_and_interaction_state"].get("desired_interaction_state"),
    "interaction_preference": lambda p: p["desired_next_mental_and_interaction_state"].get("interaction_preference"),
    "interaction_boundary": lambda p: p["desired_next_mental_and_interaction_state"].get("interaction_boundary"),
}

def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x]

def prediction_records(path):
    for row in read_jsonl(path):
        yield row["sample_id"], row["result"]

def metadata_records(path):
    for row in read_jsonl(path):
        yield row["sample_id"], row

def audit(records):
    totals, action_hits, high_risk = Counter(), Counter(), []
    examples = []
    for sample_id, result in records:
        for person in result.get("people", []):
            for field, getter in FIELDS.items():
                text = str(getter(person) or "").strip()
                totals[field] += 1
                actions = ACTION.findall(text)
                if not actions:
                    continue
                action_hits[field] += 1
                lacks_mental = not MENTAL.search(text)
                starts_action = bool(ACTION_ONLY_START.search(text))
                risk = "high" if (field in {"desired_self_state", "desired_interaction_state"} and (lacks_mental or starts_action)) else "review"
                item = {"sample_id": sample_id, "field": field, "text": text,
                        "action_terms": sorted(set(actions)), "risk": risk}
                examples.append(item)
                if risk == "high":
                    high_risk.append(item)
    return {
        "field_totals": dict(totals),
        "action_term_hits": dict(action_hits),
        "high_risk_count": len(high_risk),
        "high_risk": high_risk,
        "all_action_mentions": examples,
    }

def main(args):
    new = audit(prediction_records(args.new_predictions))
    old = audit(metadata_records(args.old_metadata))
    report = {"new": new, "old": old}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {
        "new_high_risk": new["high_risk_count"],
        "old_high_risk": old["high_risk_count"],
        "new_action_hits": new["action_term_hits"],
        "old_action_hits": old["action_term_hits"],
        "new_high_risk_items": new["high_risk"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--new-predictions", type=Path, required=True)
    p.add_argument("--old-metadata", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())
