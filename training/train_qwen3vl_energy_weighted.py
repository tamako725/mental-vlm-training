"""QLoRA training with token-level Energy loss weighting; dataset remains unchanged."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from typing import Any
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import Qwen3VLProcessor, Trainer, TrainingArguments
from training.train_qwen3vl_lora import (MentalVlmTrainingDataset, collate_vision_language_batch, configure_video_processor, freeze_vision_modules, load_base_model, read_jsonl)

LEVELS=("low","medium","high","unknown")
class WeightedDataset(MentalVlmTrainingDataset):
    def __init__(self,*args,current_weight:float,desired_weight:float,**kwargs):
        super().__init__(*args,**kwargs); self.current_weight=current_weight; self.desired_weight=desired_weight
        tok=self.processor.tokenizer
        self.current_patterns=[tok.encode(" "+json.dumps({"energy":"medium"})[1:-1],add_special_tokens=False)[:-2]]
        self.desired_patterns=[tok.encode(" "+json.dumps({"desired_energy":"medium"})[1:-1],add_special_tokens=False)[:-2]]
    @staticmethod
    def mark(ids:list[int],weights:torch.Tensor,pattern:list[int],value:float)->int:
        count=0
        for i in range(len(ids)-len(pattern)+1):
            if ids[i:i+len(pattern)]==pattern:
                weights[i:i+len(pattern)+1]=value; count+=1
        return count
    def __getitem__(self,idx:int)->dict[str,torch.Tensor]:
        item=super().__getitem__(idx); ids=item["input_ids"].tolist(); w=torch.ones_like(item["labels"],dtype=torch.float32); w[item["labels"]==-100]=0
        current=sum(self.mark(ids,w,p,self.current_weight) for p in self.current_patterns)
        desired=sum(self.mark(ids,w,p,self.desired_weight) for p in self.desired_patterns)
        if current<1 or desired<1: raise RuntimeError(f"Energy token pattern missing at row {idx}: current={current}, desired={desired}")
        item["loss_weights"]=w; return item

def collate(batch:list[dict[str,torch.Tensor]])->dict[str,torch.Tensor]:
    weights=[x.pop("loss_weights") for x in batch]; out=collate_vision_language_batch(batch); max_len=out["input_ids"].shape[1]
    out["loss_weights"]=torch.stack([torch.cat([w,torch.zeros(max_len-len(w))]) for w in weights]); return out

class WeightedTrainer(Trainer):
    def compute_loss(self,model,inputs,return_outputs=False,num_items_in_batch=None):
        weights=inputs.pop("loss_weights"); labels=inputs["labels"]; outputs=model(**inputs); logits=outputs.logits
        shift_logits=logits[...,:-1,:].contiguous(); shift_labels=labels[...,1:].contiguous(); shift_weights=weights[...,1:].to(shift_logits.device)
        loss=F.cross_entropy(shift_logits.view(-1,shift_logits.size(-1)),shift_labels.view(-1),ignore_index=-100,reduction="none").view_as(shift_labels)
        active=(shift_labels!=-100); weighted=shift_weights*active; loss=(loss*weighted).sum()/weighted.sum().clamp_min(1)
        return (loss,outputs) if return_outputs else loss

def main()->None:
    p=argparse.ArgumentParser(); p.add_argument("--model-path",type=Path,default="/root/autodl-tmp/models/Qwen/Qwen3-VL-8B-Instruct"); p.add_argument("--train-file",type=Path,required=True); p.add_argument("--val-file",type=Path,required=True); p.add_argument("--output-dir",type=Path,required=True); p.add_argument("--current-energy-loss-weight",type=float,default=2.0); p.add_argument("--desired-energy-loss-weight",type=float,default=4.0); p.add_argument("--video-fps",type=float,default=2.0); p.add_argument("--video-min-frames",type=int,default=4); p.add_argument("--video-max-frames",type=int,default=8); p.add_argument("--use-qlora",action="store_true"); p.add_argument("--lora-r",type=int,default=16); p.add_argument("--lora-alpha",type=int,default=32); p.add_argument("--lora-dropout",type=float,default=.05); p.add_argument("--lora-target-modules",default=r"model\.language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"); p.add_argument("--num-epochs",type=int,default=3); p.add_argument("--gradient-accumulation-steps",type=int,default=8); p.add_argument("--learning-rate",type=float,default=1e-4); p.add_argument("--seed",type=int,default=42); args=p.parse_args()
    out=args.output_dir.resolve(); out.mkdir(parents=True,exist_ok=True); processor=Qwen3VLProcessor.from_pretrained(args.model_path,trust_remote_code=True); configure_video_processor(processor,args); model=load_base_model(args); freeze_vision_modules(model); model=get_peft_model(model,LoraConfig(r=args.lora_r,lora_alpha=args.lora_alpha,lora_dropout=args.lora_dropout,target_modules=args.lora_target_modules,bias="none",task_type="CAUSAL_LM")); model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False}); model.enable_input_require_grads(); model.print_trainable_parameters()
    kw=dict(processor=processor,video_fps=args.video_fps,video_min_frames=args.video_min_frames,video_max_frames=args.video_max_frames,current_weight=args.current_energy_loss_weight,desired_weight=args.desired_energy_loss_weight)
    train=WeightedDataset(read_jsonl(args.train_file),**kw); val=WeightedDataset(read_jsonl(args.val_file),**kw)
    ta=TrainingArguments(output_dir=str(out),num_train_epochs=args.num_epochs,per_device_train_batch_size=1,per_device_eval_batch_size=1,gradient_accumulation_steps=args.gradient_accumulation_steps,learning_rate=args.learning_rate,weight_decay=.01,warmup_steps=10,bf16=True,tf32=True,logging_steps=5,eval_strategy="epoch",save_strategy="epoch",save_total_limit=2,remove_unused_columns=False,dataloader_num_workers=0,report_to="tensorboard",run_name="qwen3vl-v0.7-energy-weighted",seed=args.seed,gradient_checkpointing=False)
    trainer=WeightedTrainer(model=model,args=ta,train_dataset=train,eval_dataset=val,data_collator=collate); trainer.train(); adapter=out/"final_adapter"; model.save_pretrained(adapter); processor.save_pretrained(adapter); print(f"Saved {adapter}")
if __name__=="__main__": main()
