"""LLM-as-judge client using SiliconFlow (OpenAI-compatible) API.

Expects an API key in configs/api_key.yaml (plain string).
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import requests
import yaml

DEFAULT_BASE_URL = "https://api.siliconflow.cn/v1"
DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"


def load_api_key(config_path: Path | str = "configs/api_key.yaml") -> str:
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"API key config not found: {path}")
    content = path.read_text(encoding="utf-8").strip()
    # YAML may be a plain string or a dict with a key field.
    data = yaml.safe_load(content)
    if isinstance(data, str):
        return data
    if isinstance(data, dict):
        for candidate in ("key", "api_key", "token"):
            value = data.get(candidate)
            if isinstance(value, str):
                return value
    raise ValueError(f"Could not find a string API key in {path}")


def call_judge(
    messages: list[dict[str, str]],
    model: str = DEFAULT_MODEL,
    api_key: str | None = None,
    base_url: str = DEFAULT_BASE_URL,
    temperature: float = 0.0,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Call the SiliconFlow chat completions API with JSON mode."""
    if api_key is None:
        api_key = load_api_key()
    url = os.environ.get("SILICONFLOW_BASE_URL", base_url).rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": 256,
        "response_format": {"type": "json_object"},
    }

    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=60)
            response.raise_for_status()
            data = response.json()
            content = data["choices"][0]["message"]["content"]
            return json.loads(content)
        except Exception as exc:
            last_error = exc
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"LLM judge failed after {max_retries} retries: {last_error}")


def _clamp_score(value: Any) -> float | None:
    """Clamp a returned score to [0, 5]."""
    if isinstance(value, bool):
        return None
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    if score < 0 or score > 10:
        return None
    return max(0.0, min(5.0, score))


def _extract_score(result: dict[str, Any], target_field: str) -> float | None:
    """Extract a score flexibly from a possibly malformed judge response."""
    # Exact match first.
    exact_key = f"{target_field}_score"
    if exact_key in result:
        return _clamp_score(result[exact_key])

    # Fallback: find any key that contains the field name and ends with _score.
    target_parts = target_field.replace("_", " ").split()
    for key, value in result.items():
        if not isinstance(key, str):
            continue
        normalized = key.lower().replace("_", " ")
        if all(part in normalized for part in target_parts) and "score" in normalized:
            return _clamp_score(value)
    return None


def judge_person(prediction: dict[str, Any], reference: dict[str, Any], model: str = DEFAULT_MODEL) -> dict[str, Any]:
    """Score one person's free-text mental-state fields.

    Returns scores 0-5 for each dimension plus a short reasoning.
    Missing fields in the prediction score 0.
    """
    pred_curr = prediction.get("current_mental_state", {}) or {}
    ref_curr = reference.get("current_mental_state", {}) or {}
    pred_des = prediction.get("desired_next_mental_and_interaction_state", {}) or {}
    ref_des = reference.get("desired_next_mental_and_interaction_state", {}) or {}

    fields = {
        "current_emotion_label": (
            pred_curr.get("emotion", {}).get("label"),
            ref_curr.get("emotion", {}).get("label"),
        ),
        "desired_emotion_label": (
            pred_des.get("desired_emotion", {}).get("label"),
            ref_des.get("desired_emotion", {}).get("label"),
        ),
        "attention_focus": (
            pred_curr.get("attention_focus"),
            ref_curr.get("attention_focus"),
        ),
        "current_need_or_concern": (
            pred_curr.get("current_need_or_concern"),
            ref_curr.get("current_need_or_concern"),
        ),
        "communication_intent": (
            pred_curr.get("communication_intent"),
            ref_curr.get("communication_intent"),
        ),
        "desired_self_state": (
            pred_des.get("desired_self_state"),
            ref_des.get("desired_self_state"),
        ),
        "desired_interaction_state": (
            pred_des.get("desired_interaction_state"),
            ref_des.get("desired_interaction_state"),
        ),
    }

    # Build a compact comparison table.
    lines = ["Field | Prediction | Reference"]
    for field_name, (pred_value, ref_value) in fields.items():
        lines.append(f"{field_name} | {pred_value or '(missing)'} | {ref_value or '(missing)'}")

    system_prompt = (
        "You are a strict evaluator for Chinese mental-state predictions. "
        "Compare each PREDICTION field against the REFERENCE field. "
        "Score each field from 0 to 5, where 5 means semantically equivalent and accurate, "
        "3 means roughly correct, and 0 means wrong or missing. "
        "Return ONLY a single JSON object. Do not add any keys other than the ones listed below. "
        "Do not include explanations outside the JSON."
    )
    user_prompt = (
        "Return ONLY this exact JSON object, with no extra text or keys:\n\n"
        "{\n"
        '  "current_emotion_label_score": 0-5,\n'
        '  "desired_emotion_label_score": 0-5,\n'
        '  "attention_focus_score": 0-5,\n'
        '  "current_need_or_concern_score": 0-5,\n'
        '  "communication_intent_score": 0-5,\n'
        '  "desired_self_state_score": 0-5,\n'
        '  "desired_interaction_state_score": 0-5,\n'
        '  "reasoning": "one short sentence in Chinese"\n'
        "}\n\n"
        "Comparison data:\n" + "\n".join(lines)
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    raw = call_judge(messages, model=model)

    scores: dict[str, Any] = {"raw_response": raw}
    for field_name in fields:
        score = _extract_score(raw, field_name)
        scores[f"{field_name}_score"] = score
    scores["reasoning"] = raw.get("reasoning", "") if isinstance(raw, dict) else ""
    return scores


def judge_scene(prediction: dict[str, Any], reference: dict[str, Any], model: str = DEFAULT_MODEL) -> dict[str, Any]:
    """Score the scene_summary field."""
    pred_summary = prediction.get("scene_summary") or ""
    ref_summary = reference.get("scene_summary") or ""
    system_prompt = (
        "You are a strict evaluator for Chinese video scene summaries. "
        "Compare the PREDICTION summary against the REFERENCE summary. "
        "Score from 0 to 5, where 5 means semantically equivalent and accurate, "
        "3 means roughly correct, and 0 means wrong or missing. "
        "Return ONLY a single JSON object. Do not add any keys other than the ones listed below. "
        "Do not include explanations outside the JSON."
    )
    user_prompt = (
        "Return ONLY this exact JSON object, with no extra text or keys:\n\n"
        "{\n"
        '  "scene_summary_score": 0-5,\n'
        '  "reasoning": "one short sentence in Chinese"\n'
        "}\n\n"
        f"Reference summary: {ref_summary}\n\n"
        f"Prediction summary: {pred_summary}"
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    raw = call_judge(messages, model=model)
    return {
        "raw_response": raw,
        "scene_summary_score": _extract_score(raw, "scene_summary"),
        "reasoning": raw.get("reasoning", "") if isinstance(raw, dict) else "",
    }
