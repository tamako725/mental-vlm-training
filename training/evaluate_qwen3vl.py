"""Evaluate Qwen3-VL (base or LoRA adapter) on mental-state video data.

Usage:
    # Zero-shot baseline
    python training/evaluate_qwen3vl.py \
        --model-path /root/autodl-tmp/models/Qwen/Qwen3-VL-8B-Instruct \
        --test-file data/training/qwen3vl_v0.1/val/conversations.jsonl \
        --output-dir outputs/eval_base_val

    # With trained adapter
    python training/evaluate_qwen3vl.py \
        --model-path /root/autodl-tmp/models/Qwen/Qwen3-VL-8B-Instruct \
        --adapter-path outputs/qwen3vl_mental_lora_v0.1/final_adapter \
        --test-file data/training/qwen3vl_v0.1/val/conversations.jsonl \
        --output-dir outputs/eval_adapter_val
"""

from __future__ import annotations

import argparse
import difflib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from lmformatenforcer import JsonSchemaParser
from lmformatenforcer.integrations.transformers import (
    build_transformers_prefix_allowed_tokens_fn,
)
from peft import PeftModel
from pydantic import ValidationError
from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

# Allow imports from the project root (mental_vlm package).
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from mental_vlm.quality import desired_state_action_bias
from mental_vlm.schema import MentalExpectationPrediction
from training.llm_judge import judge_person, judge_scene
from training.train_qwen3vl_lora import (
    build_messages,
    configure_video_processor,
    read_jsonl,
)


class MentalVlmInferenceDataset:
    """Prompt-only preprocessing for inference (no answer tokens)."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        processor: Qwen3VLProcessor,
        video_fps: float = 2.0,
        video_min_frames: int = 4,
        video_max_frames: int = 8,
    ) -> None:
        self.records = records
        self.processor = processor
        self.video_kwargs = {
            "fps": video_fps,
            "min_frames": video_min_frames,
            "max_frames": video_max_frames,
        }

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        record = self.records[idx]
        # Build only the user turn so the model generates the assistant answer.
        messages = build_messages(record, self.video_kwargs)[:1]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text],
            videos=[record["video"]],
            return_tensors="pt",
            padding=True,
        )
        return {
            "input_ids": inputs["input_ids"][0],
            "attention_mask": inputs["attention_mask"][0],
            "pixel_values_videos": inputs["pixel_values_videos"],
            "video_grid_thw": inputs["video_grid_thw"][0],
        }


def safe_json_loads(text: str) -> dict[str, Any] | None:
    """Try to extract the first JSON object from a string."""
    text = text.strip()
    # If the model wrapped the answer in markdown code fences, strip them.
    if text.startswith("```"):
        lines = text.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to find the first '{' ... '}' substring.
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                pass
    return None


def field_exact_match(pred: Any, ref: Any) -> bool:
    if isinstance(pred, str) and isinstance(ref, str):
        return pred.strip() == ref.strip()
    return pred == ref


def text_similarity(pred: str, ref: str) -> float:
    return difflib.SequenceMatcher(None, pred or "", ref or "").ratio()


def evaluate_record(prediction: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    """Compare a single parsed prediction against the reference answer."""
    result: dict[str, Any] = {
        "valid_json": bool(prediction),
        "schema_valid": False,
        "person_count_match": False,
        "num_people_pred": 0,
        "num_people_ref": 0,
        "current_emotion_label_matches": 0,
        "current_energy_matches": 0,
        "desired_emotion_label_matches": 0,
        "desired_energy_matches": 0,
        "desired_action_bias_count": 0,
        "avg_label_similarity": 0.0,
    }
    if not prediction:
        return result

    try:
        MentalExpectationPrediction.model_validate(prediction)
        result["schema_valid"] = True
    except ValidationError:
        pass

    ref_people = reference.get("people", [])
    pred_people = prediction.get("people", [])
    result["num_people_ref"] = len(ref_people)
    result["num_people_pred"] = len(pred_people)
    result["person_count_match"] = len(ref_people) == len(pred_people)

    if not pred_people or not ref_people:
        return result

    # Match people by track_id order; fallback to position order.
    matches = 0
    emotion_label_sims = []
    desired_action_bias = 0
    for ref_person, pred_person in zip(ref_people, pred_people):
        if ref_person.get("track_id") != pred_person.get("track_id"):
            continue
        matches += 1
        curr = pred_person.get("current_mental_state", {})
        ref_curr = ref_person.get("current_mental_state", {})
        result["current_emotion_label_matches"] += int(
            field_exact_match(
                curr.get("emotion", {}).get("label"),
                ref_curr.get("emotion", {}).get("label"),
            )
        )
        result["current_energy_matches"] += int(
            field_exact_match(curr.get("energy"), ref_curr.get("energy"))
        )
        emotion_label_sims.append(
            text_similarity(
                curr.get("emotion", {}).get("label", ""),
                ref_curr.get("emotion", {}).get("label", ""),
            )
        )

        desired = pred_person.get("desired_next_mental_and_interaction_state", {})
        ref_desired = ref_person.get("desired_next_mental_and_interaction_state", {})
        result["desired_emotion_label_matches"] += int(
            field_exact_match(
                desired.get("desired_emotion", {}).get("label"),
                ref_desired.get("desired_emotion", {}).get("label"),
            )
        )
        result["desired_energy_matches"] += int(
            field_exact_match(desired.get("desired_energy"), ref_desired.get("desired_energy"))
        )
        for field in ("desired_self_state", "desired_interaction_state"):
            if desired_state_action_bias(desired.get(field, "")):
                desired_action_bias += 1

    result["desired_action_bias_count"] = desired_action_bias
    result["avg_label_similarity"] = (
        sum(emotion_label_sims) / len(emotion_label_sims) if emotion_label_sims else 0.0
    )
    return result


def aggregate_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    valid_json = sum(r["valid_json"] for r in records)
    schema_valid = sum(r["schema_valid"] for r in records)
    person_count_match = sum(r["person_count_match"] for r in records)

    current_emotion_matches = sum(r["current_emotion_label_matches"] for r in records)
    current_energy_matches = sum(r["current_energy_matches"] for r in records)
    desired_emotion_matches = sum(r["desired_emotion_label_matches"] for r in records)
    desired_energy_matches = sum(r["desired_energy_matches"] for r in records)
    action_bias = sum(r["desired_action_bias_count"] for r in records)
    avg_sim = sum(r["avg_label_similarity"] for r in records) / total if total else 0.0

    people_total = sum(r["num_people_ref"] for r in records)

    return {
        "total_samples": total,
        "valid_json_rate": valid_json / total if total else 0.0,
        "schema_valid_rate": schema_valid / total if total else 0.0,
        "person_count_match_rate": person_count_match / total if total else 0.0,
        "current_emotion_label_accuracy": current_emotion_matches / people_total if people_total else 0.0,
        "current_energy_accuracy": current_energy_matches / people_total if people_total else 0.0,
        "desired_emotion_label_accuracy": desired_emotion_matches / people_total if people_total else 0.0,
        "desired_energy_accuracy": desired_energy_matches / people_total if people_total else 0.0,
        "desired_action_bias_count": action_bias,
        "avg_emotion_label_similarity": avg_sim,
    }


JUDGE_SCORE_FIELDS = [
    "scene_summary_score",
    "current_emotion_label_score",
    "desired_emotion_label_score",
    "attention_focus_score",
    "current_need_or_concern_score",
    "communication_intent_score",
    "desired_self_state_score",
    "desired_interaction_state_score",
]

BGE_SIMILARITY_FIELDS = [
    ("scene_summary", lambda p, r: (p.get("scene_summary", ""), r.get("scene_summary", ""))),
    (
        "current_emotion_label",
        lambda p, r: (
            p.get("current_mental_state", {}).get("emotion", {}).get("label", ""),
            r.get("current_mental_state", {}).get("emotion", {}).get("label", ""),
        ),
    ),
    (
        "desired_emotion_label",
        lambda p, r: (
            p.get("desired_next_mental_and_interaction_state", {}).get("desired_emotion", {}).get("label", ""),
            r.get("desired_next_mental_and_interaction_state", {}).get("desired_emotion", {}).get("label", ""),
        ),
    ),
    (
        "attention_focus",
        lambda p, r: (
            p.get("current_mental_state", {}).get("attention_focus", ""),
            r.get("current_mental_state", {}).get("attention_focus", ""),
        ),
    ),
    (
        "current_need_or_concern",
        lambda p, r: (
            p.get("current_mental_state", {}).get("current_need_or_concern", ""),
            r.get("current_mental_state", {}).get("current_need_or_concern", ""),
        ),
    ),
    (
        "communication_intent",
        lambda p, r: (
            p.get("current_mental_state", {}).get("communication_intent", ""),
            r.get("current_mental_state", {}).get("communication_intent", ""),
        ),
    ),
    (
        "desired_self_state",
        lambda p, r: (
            p.get("desired_next_mental_and_interaction_state", {}).get("desired_self_state", ""),
            r.get("desired_next_mental_and_interaction_state", {}).get("desired_self_state", ""),
        ),
    ),
    (
        "desired_interaction_state",
        lambda p, r: (
            p.get("desired_next_mental_and_interaction_state", {}).get("desired_interaction_state", ""),
            r.get("desired_next_mental_and_interaction_state", {}).get("desired_interaction_state", ""),
        ),
    ),
]


_bge_model = None


def get_bge_model(model_name: str = "BAAI/bge-small-zh-v1.5") -> Any:
    """Lazy-load a cached BGE model for semantic similarity."""
    global _bge_model
    if _bge_model is None:
        from sentence_transformers import SentenceTransformer

        print(f"Loading BGE model {model_name}...")
        _bge_model = SentenceTransformer(model_name, trust_remote_code=True, local_files_only=True)
    return _bge_model


def compute_bge_similarities(
    predictions: list[dict[str, Any]], model_name: str = "BAAI/bge-small-zh-v1.5"
) -> None:
    """Add BGE cosine similarity for free-text fields to each prediction in place."""
    model = get_bge_model(model_name)
    print("Computing BGE semantic similarities...")

    for pred in predictions:
        parsed = pred.get("parsed_prediction") or {}
        reference = pred.get("reference") or {}

        pred_texts: list[str] = []
        ref_texts: list[str] = []
        field_names: list[str] = []

        # scene_summary is record-level; remaining fields are person-level.
        scene_field, scene_extractor = BGE_SIMILARITY_FIELDS[0]
        pred_text, ref_text = scene_extractor(parsed, reference)
        pred_text = str(pred_text or "").strip()
        ref_text = str(ref_text or "").strip()
        if pred_text and ref_text:
            pred_texts.append(pred_text)
            ref_texts.append(ref_text)
            field_names.append(scene_field)

        for pred_person, ref_person in zip(
            parsed.get("people", []), reference.get("people", [])
        ):
            if pred_person.get("track_id") != ref_person.get("track_id"):
                continue
            for field_name, extractor in BGE_SIMILARITY_FIELDS[1:]:
                pred_text, ref_text = extractor(pred_person, ref_person)
                pred_text = str(pred_text or "").strip()
                ref_text = str(ref_text or "").strip()
                if pred_text and ref_text:
                    pred_texts.append(pred_text)
                    ref_texts.append(ref_text)
                    field_names.append(field_name)

        if not pred_texts:
            pred["bge_similarities"] = {}
            continue

        pred_emb = model.encode(pred_texts, normalize_embeddings=True)
        ref_emb = model.encode(ref_texts, normalize_embeddings=True)

        similarity_lists: dict[str, list[float]] = {}
        for field_name, p_emb, r_emb in zip(field_names, pred_emb, ref_emb):
            sim = float((p_emb @ r_emb) / (np.linalg.norm(p_emb) * np.linalg.norm(r_emb)))
            similarity_lists.setdefault(field_name, []).append(sim)
        pred["bge_similarities"] = {
            name: sum(values) / len(values) for name, values in similarity_lists.items()
        }


def aggregate_bge_scores(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-field BGE similarities across predictions."""
    scores: dict[str, list[float]] = {field[0]: [] for field in BGE_SIMILARITY_FIELDS}
    for pred in predictions:
        for field_name, sim in (pred.get("bge_similarities") or {}).items():
            if isinstance(sim, (int, float)) and 0.0 <= sim <= 1.0:
                scores[field_name].append(sim)
    return {
        field: (sum(values) / len(values) if values else None)
        for field, values in scores.items()
    }


def run_llm_judge(predictions: list[dict[str, Any]], model: str) -> None:
    """Add LLM-as-judge scores to each prediction record in place."""
    print("Running LLM-as-judge...")
    for idx, pred in enumerate(predictions):
        reference = pred.get("reference") or {}
        parsed = pred.get("parsed_prediction") or {}

        try:
            pred["llm_judge_scene"] = judge_scene(parsed, reference, model=model)
        except Exception as exc:
            pred["llm_judge_scene"] = {"error": str(exc)}

        person_judges: list[dict[str, Any] | None] = []
        ref_people = reference.get("people", [])
        pred_people = parsed.get("people", [])
        for ref_person, pred_person in zip(ref_people, pred_people):
            if ref_person.get("track_id") != pred_person.get("track_id"):
                person_judges.append(None)
                continue
            try:
                person_judges.append(judge_person(pred_person, ref_person, model=model))
            except Exception as exc:
                person_judges.append({"error": str(exc)})
        pred["llm_judge_people"] = person_judges

        if (idx + 1) % 5 == 0 or idx == len(predictions) - 1:
            print(f"LLM judged {idx + 1}/{len(predictions)}")


def aggregate_judge_scores(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    scores: dict[str, list[float]] = {field: [] for field in JUDGE_SCORE_FIELDS}
    for pred in predictions:
        scene = pred.get("llm_judge_scene") or {}
        if "scene_summary_score" in scene and isinstance(scene["scene_summary_score"], (int, float)):
            scores["scene_summary_score"].append(scene["scene_summary_score"])
        for person_judge in pred.get("llm_judge_people", []):
            if not person_judge or "error" in person_judge:
                continue
            for field in JUDGE_SCORE_FIELDS:
                if field == "scene_summary_score":
                    continue
                value = person_judge.get(field)
                if isinstance(value, (int, float)):
                    scores[field].append(value)

    return {
        field: (sum(values) / len(values) if values else None)
        for field, values in scores.items()
    }


def evaluate(args: argparse.Namespace) -> None:
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    processor = Qwen3VLProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    configure_video_processor(processor, args)

    print("Loading model...")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=True,
    ).cuda()

    if args.adapter_path:
        print(f"Loading adapter from {args.adapter_path}")
        model = PeftModel.from_pretrained(model, args.adapter_path)
        model = model.merge_and_unload() if args.merge_adapter else model

    model.eval()

    prefix_allowed_tokens_fn = None
    if args.use_constrained_decoding:
        print("Building constrained-decoding parser from MentalExpectationPrediction schema...")
        parser = JsonSchemaParser(MentalExpectationPrediction.model_json_schema())
        prefix_allowed_tokens_fn = build_transformers_prefix_allowed_tokens_fn(
            processor.tokenizer, parser
        )

    test_records = read_jsonl(args.test_file)
    dataset = MentalVlmInferenceDataset(
        test_records,
        processor,
        video_fps=args.video_fps,
        video_min_frames=args.video_min_frames,
        video_max_frames=args.video_max_frames,
    )

    predictions: list[dict[str, Any]] = []
    per_sample_metrics: list[dict[str, Any]] = []

    with torch.no_grad():
        for idx in range(len(dataset)):
            sample = dataset[idx]
            input_ids = sample["input_ids"].unsqueeze(0).cuda()
            attention_mask = sample["attention_mask"].unsqueeze(0).cuda()
            pixel_values_videos = sample["pixel_values_videos"].cuda()
            video_grid_thw = sample["video_grid_thw"].unsqueeze(0).cuda()

            generated_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
                max_new_tokens=args.max_new_tokens,
                do_sample=args.do_sample,
                temperature=args.temperature if args.do_sample else None,
                use_cache=True,
                prefix_allowed_tokens_fn=prefix_allowed_tokens_fn,
            )
            # Trim prompt tokens.
            output_ids = generated_ids[0][input_ids.shape[1] :]
            output_text = processor.tokenizer.decode(output_ids, skip_special_tokens=True)

            reference = test_records[idx]["conversations"][1]["value"]
            parsed = safe_json_loads(output_text)
            reference_parsed = safe_json_loads(reference)

            metrics = evaluate_record(parsed, reference_parsed or {})
            per_sample_metrics.append(metrics)

            predictions.append(
                {
                    "id": test_records[idx].get("id"),
                    "video": test_records[idx]["video"],
                    "raw_output": output_text,
                    "parsed_prediction": parsed,
                    "reference": reference_parsed,
                    "metrics": metrics,
                }
            )

            if (idx + 1) % args.log_every == 0:
                print(f"Evaluated {idx + 1}/{len(test_records)}")

    if args.use_llm_judge:
        run_llm_judge(predictions, model=args.llm_judge_model)

    if args.use_bge_similarity:
        compute_bge_similarities(predictions, model_name=args.bge_model)

    aggregated = aggregate_metrics(per_sample_metrics)
    creator_breakdown: dict[str, list[dict[str, Any]]] = {}
    for record, metric in zip(test_records, per_sample_metrics):
        creator = record.get("creator_id", "unknown")
        creator_breakdown.setdefault(creator, []).append(metric)

    aggregated["by_creator"] = {
        creator: aggregate_metrics(metrics) for creator, metrics in creator_breakdown.items()
    }

    if args.use_llm_judge:
        aggregated["llm_judge_scores"] = aggregate_judge_scores(predictions)
        # Per-creator LLM judge aggregation.
        creator_judge: dict[str, list[dict[str, Any]]] = {}
        for record, pred in zip(test_records, predictions):
            creator = record.get("creator_id", "unknown")
            creator_judge.setdefault(creator, []).append(pred)
        aggregated["llm_judge_by_creator"] = {
            creator: aggregate_judge_scores(preds) for creator, preds in creator_judge.items()
        }

    if args.use_bge_similarity:
        aggregated["bge_similarities"] = aggregate_bge_scores(predictions)
        creator_bge: dict[str, list[dict[str, Any]]] = {}
        for record, pred in zip(test_records, predictions):
            creator = record.get("creator_id", "unknown")
            creator_bge.setdefault(creator, []).append(pred)
        aggregated["bge_similarities_by_creator"] = {
            creator: aggregate_bge_scores(preds) for creator, preds in creator_bge.items()
        }

    (output_dir / "predictions.jsonl").write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in predictions) + "\n",
        encoding="utf-8",
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(aggregated, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(aggregated, ensure_ascii=False, indent=2))
    print(f"Results saved to {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Qwen3-VL on mental-state video data")
    parser.add_argument("--model-path", type=Path, default="/root/autodl-tmp/models/Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--adapter-path", type=Path, default=None)
    parser.add_argument("--merge-adapter", action="store_true", help="Merge adapter into base model before eval")
    parser.add_argument("--test-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)

    parser.add_argument("--video-fps", type=float, default=2.0)
    parser.add_argument("--video-min-frames", type=int, default=4)
    parser.add_argument("--video-max-frames", type=int, default=8)

    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--use-llm-judge", action="store_true", help="Use SiliconFlow LLM to score free-text predictions")
    parser.add_argument("--llm-judge-model", default="Qwen/Qwen2.5-7B-Instruct", help="SiliconFlow model name for LLM judge")
    parser.add_argument("--use-constrained-decoding", action="store_true", help="Enforce MentalExpectationPrediction JSON schema during generation")
    parser.add_argument("--use-bge-similarity", action="store_true", help="Compute BGE semantic similarity for free-text fields")
    parser.add_argument(
        "--bge-model",
        default="/root/autodl-tmp/models/hf_cache/models--BAAI--bge-small-zh-v1.5/snapshots/7999e1d3359715c523056ef9478215996d62a620",
        help="Sentence-transformers BGE model name or local path",
    )
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
