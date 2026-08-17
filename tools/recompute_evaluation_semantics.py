"""Repair judge failures and recompute BGE from saved predictions."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from training.evaluate_qwen3vl import aggregate_bge_scores, aggregate_judge_scores, compute_bge_similarities
from training.llm_judge import judge_person, judge_scene

def main(args):
    pp = args.output_dir / "predictions.jsonl"
    mp = args.output_dir / "metrics.json"
    predictions = [json.loads(x) for x in pp.read_text(encoding="utf-8").splitlines() if x]
    metrics = json.loads(mp.read_text(encoding="utf-8"))
    for pred in predictions:
        parsed, reference = pred.get("parsed_prediction") or {}, pred.get("reference") or {}
        if "error" in (pred.get("llm_judge_scene") or {}):
            pred["llm_judge_scene"] = judge_scene(parsed, reference, model=args.model)
        judges = pred.setdefault("llm_judge_people", [])
        for i, (p, r) in enumerate(zip(parsed.get("people", []), reference.get("people", []))):
            if p.get("track_id") != r.get("track_id"):
                continue
            while len(judges) <= i:
                judges.append(None)
            if not judges[i] or "error" in judges[i]:
                try:
                    judges[i] = judge_person(p, r, model=args.model)
                except Exception as exc:
                    judges[i] = {"error": str(exc)}
    compute_bge_similarities(predictions, model_name=args.bge_model)
    metrics["llm_judge_scores"] = aggregate_judge_scores(predictions)
    metrics["bge_similarities"] = aggregate_bge_scores(predictions)
    pp.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in predictions) + "\n", encoding="utf-8")
    mp.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"llm_judge_scores": metrics["llm_judge_scores"], "bge_similarities": metrics["bge_similarities"]}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--bge-model", default="/root/autodl-tmp/models/hf_cache/models--BAAI--bge-small-zh-v1.5/snapshots/7999e1d3359715c523056ef9478215996d62a620")
    main(parser.parse_args())
