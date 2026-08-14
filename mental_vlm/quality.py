from __future__ import annotations

import re
from typing import Any


ACTION_ONLY_PATTERNS = re.compile(
    r"(?:继续|再次|马上|随后)?(?:靠近|走近|触碰|抚摸|抱住|亲吻|查看|观察|呼唤|"
    r"说话|说明|询问|整理|喂食|追逐|玩耍|操作|拿起|放下|等待|引导|展示|逗弄)"
)
MENTAL_RELATIONAL_PATTERNS = re.compile(
    r"安心|放松|平静|愉快|愉悦|开心|满足|安全感|被理解|被回应|得到回应|获得回应|"
    r"被接纳|被关注|亲密|信任|连接|关系|互动氛围|相互|共同|自主|舒适|稳定|和谐|"
    r"确认感|陪伴感|未知|unknown"
)


def desired_state_action_bias(value: str) -> bool:
    text = str(value or "").strip()
    return bool(ACTION_ONLY_PATTERNS.search(text)) and not bool(
        MENTAL_RELATIONAL_PATTERNS.search(text)
    )


def audit_mental_expectation_result(result: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, str]] = []
    people = result.get("people") or []
    for person in people:
        track_id = str(person.get("track_id") or "")
        desired = person.get("desired_next_mental_and_interaction_state") or {}
        for field in ("desired_self_state", "desired_interaction_state"):
            value = str(desired.get(field) or "")
            if desired_state_action_bias(value):
                issues.append(
                    {
                        "track_id": track_id,
                        "field": field,
                        "value": value,
                        "issue": "action_biased_desired_state",
                    }
                )
    return {"passed": not issues, "people_checked": len(people), "issues": issues}
