"""Evaluate an inference-only Energy classification pass on Qwen3-VL videos."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from typing import Literal
import torch
from lmformatenforcer import JsonSchemaParser
from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn
from peft import PeftModel
from pydantic import BaseModel
from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from training.train_qwen3vl_lora import configure_video_processor, read_jsonl

Level = Literal["low", "medium", "high", "unknown"]
class EnergyPerson(BaseModel):
    track_id: str
    current_energy: Level
    desired_energy: Level
class EnergyPrediction(BaseModel):
    people: list[EnergyPerson]

RUBRIC = """只判断目标人物自身的心理唤醒/动员程度，并以严格 JSON 输出 people 数组；每人只含 track_id、current_energy、desired_energy。
low：明确困倦、疲惫、深度放松、退缩或低唤醒。
medium：正常清醒、受调节且稳定投入；证据不足时必须选 medium。
high：人物自身明显兴奋、紧迫、强烈焦虑或高度动员。
动作幅度、儿童或宠物的兴奋/哭闹、字幕渲染不能直接决定目标人物 Energy。
desired_energy 默认保持 current_energy；只有明确期望休息/降唤醒或提高动员时才改变。
直接重新观察视频作答，不参考其他模型的结论。"""

def main() -> None:
    p=argparse.ArgumentParser(); p.add_argument("--model-path",type=Path,default="/root/autodl-tmp/models/Qwen/Qwen3-VL-8B-Instruct"); p.add_argument("--adapter-path",type=Path,required=True); p.add_argument("--test-file",type=Path,required=True); p.add_argument("--output-dir",type=Path,required=True); p.add_argument("--video-fps",type=float,default=2.0); p.add_argument("--video-min-frames",type=int,default=4); p.add_argument("--video-max-frames",type=int,default=8); args=p.parse_args()
    processor=Qwen3VLProcessor.from_pretrained(args.model_path,trust_remote_code=True); configure_video_processor(processor,args)
    model=Qwen3VLForConditionalGeneration.from_pretrained(args.model_path,torch_dtype=torch.bfloat16,attn_implementation="sdpa",trust_remote_code=True).cuda(); model=PeftModel.from_pretrained(model,args.adapter_path); model.eval()
    parser=JsonSchemaParser(EnergyPrediction.model_json_schema()); prefix=build_transformers_prefix_allowed_tokens_fn(processor.tokenizer,parser)
    records=read_jsonl(args.test_file); results=[]; cm=dm=people_total=0
    for i,row in enumerate(records):
        target = "主要出镜成人照护者" if row.get("target_agent") else "每个可观察人类（不包括动物）"
        messages=[{"role":"user","content":[{"type":"video","video":row["video"],"fps":args.video_fps,"min_frames":args.video_min_frames,"max_frames":args.video_max_frames},{"type":"text","text":f"目标：{target}\n{RUBRIC}"}]}]
        text=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True); x=processor(text=[text],videos=[row["video"]],return_tensors="pt",padding=True)
        x={k:v.cuda() for k,v in x.items()}; out=model.generate(**x,max_new_tokens=160,do_sample=False,use_cache=True,prefix_allowed_tokens_fn=prefix); raw=processor.tokenizer.decode(out[0][x["input_ids"].shape[1]:],skip_special_tokens=True); pred=json.loads(raw)
        ref=json.loads(row["conversations"][1]["value"]); sample=[]
        for pp,rp in zip(pred["people"],ref["people"]):
            rc=rp["current_mental_state"]["energy"]; rd=rp["desired_next_mental_and_interaction_state"]["desired_energy"]; c=pp["current_energy"]==rc; d=pp["desired_energy"]==rd; cm+=c; dm+=d; people_total+=1; sample.append({"track_id":pp["track_id"],"current":{"pred":pp["current_energy"],"ref":rc,"match":c},"desired":{"pred":pp["desired_energy"],"ref":rd,"match":d}})
        results.append({"id":row["id"],"prediction":pred,"comparison":sample}); print(f"Evaluated {i+1}/{len(records)}")
    metrics={"samples":len(records),"people":people_total,"current_energy_accuracy":cm/people_total,"desired_energy_accuracy":dm/people_total}
    args.output_dir.mkdir(parents=True,exist_ok=True); (args.output_dir/"predictions.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in results),encoding="utf-8"); (args.output_dir/"metrics.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2)+"\n",encoding="utf-8"); print(json.dumps(metrics,ensure_ascii=False,indent=2))
if __name__=="__main__": main()
