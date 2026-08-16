"""LoRA/QLoRA fine-tuning script for Qwen3-VL-8B-Instruct on mental-state video data.

This script follows the experiment design in:
    docs/2026-08-14-qwen3-vl-lora-training-notes.zh-CN.md

Key settings:
- Frozen vision encoder / projector, LoRA on language-model attention layers.
- Native short-video input (fps=2, min_frames=4, max_frames=8).
- Pure-visual baseline; ASR can be added later by updating the prompt builder.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, get_peft_model
from transformers import (
    BitsAndBytesConfig,
    Qwen3VLForConditionalGeneration,
    Qwen3VLProcessor,
    Trainer,
    TrainingArguments,
)


# Qwen3-VL chat template boundary used for label masking.
# Found by tokenizing "<|im_start|>assistant\n".
ASSISTANT_START_IDS = [151644, 77091, 198]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
    return rows


def configure_video_processor(processor: Qwen3VLProcessor, args: argparse.Namespace) -> None:
    """Apply consistent video sampling settings to the processor."""
    processor.video_processor.fps = args.video_fps
    processor.video_processor.min_frames = args.video_min_frames
    processor.video_processor.max_frames = args.video_max_frames


def build_messages(record: dict[str, Any], video_kwargs: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert our conversations format into Qwen3-VL message format."""
    conv_human = record["conversations"][0]
    conv_assistant = record["conversations"][1]
    # Expected human value: "<video>\n{prompt_text}"
    human_value = conv_human["value"]
    if human_value.startswith("<video>\n"):
        prompt_text = human_value[len("<video>\n"):]
    elif human_value.startswith("<video>"):
        prompt_text = human_value[len("<video>"):].lstrip("\n")
    else:
        prompt_text = human_value

    return [
        {
            "role": "user",
            "content": [
                {"type": "video", "video": record["video"], **video_kwargs},
                {"type": "text", "text": prompt_text},
            ],
        },
        {"role": "assistant", "content": conv_assistant["value"]},
    ]


class MentalVlmTrainingDataset:
    """On-the-fly video + text preprocessing for Qwen3-VL."""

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
        messages = build_messages(record, self.video_kwargs)
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        # Process text + video together. The processor decodes the video here.
        inputs = self.processor(
            text=[text],
            videos=[record["video"]],
            return_tensors="pt",
            padding=True,
        )
        input_ids = inputs["input_ids"][0]
        labels = input_ids.clone()
        content_start = self._find_assistant_content_start(input_ids)
        labels[:content_start] = -100
        return {
            "input_ids": input_ids,
            "attention_mask": inputs["attention_mask"][0],
            "pixel_values_videos": inputs["pixel_values_videos"],
            "video_grid_thw": inputs["video_grid_thw"][0],
            "labels": labels,
        }

    @staticmethod
    def _find_assistant_content_start(input_ids: torch.Tensor) -> int:
        seq = ASSISTANT_START_IDS
        input_list = input_ids.tolist()
        # Search from the end so the last assistant turn is used for multi-turn data.
        for i in range(len(input_list) - len(seq), -1, -1):
            if input_list[i : i + len(seq)] == seq:
                return i + len(seq)
        return 0


def collate_vision_language_batch(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Pad text tokens and concatenate video tokens for variable-length videos."""
    max_len = max(item["input_ids"].shape[0] for item in batch)

    padded_input_ids = []
    padded_attention_mask = []
    padded_labels = []
    for item in batch:
        length = item["input_ids"].shape[0]
        pad_len = max_len - length
        padded_input_ids.append(
            torch.cat([item["input_ids"], torch.full((pad_len,), 0, dtype=torch.long)])
        )
        padded_attention_mask.append(
            torch.cat([item["attention_mask"], torch.zeros(pad_len, dtype=torch.long)])
        )
        padded_labels.append(
            torch.cat([item["labels"], torch.full((pad_len,), -100, dtype=torch.long)])
        )

    # Video tensors: concatenate token sequences along the token dimension.
    pixel_values_videos = torch.cat([item["pixel_values_videos"] for item in batch], dim=0)
    video_grid_thw = torch.stack([item["video_grid_thw"] for item in batch], dim=0)

    return {
        "input_ids": torch.stack(padded_input_ids, dim=0),
        "attention_mask": torch.stack(padded_attention_mask, dim=0),
        "pixel_values_videos": pixel_values_videos,
        "video_grid_thw": video_grid_thw,
        "labels": torch.stack(padded_labels, dim=0),
    }


def freeze_vision_modules(model: Qwen3VLForConditionalGeneration) -> None:
    """Freeze everything except the language model."""
    for name, param in model.named_parameters():
        # Qwen3-VL text model lives under model.language_model.
        if "language_model" not in name:
            param.requires_grad = False


def load_base_model(args: argparse.Namespace) -> Qwen3VLForConditionalGeneration:
    """Load the base model, optionally in 4-bit for QLoRA."""
    kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "attn_implementation": "sdpa",
        "torch_dtype": torch.bfloat16,
    }
    if args.use_qlora:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        # device_map is required for bnb quantized models.
        kwargs["device_map"] = "auto"
    return Qwen3VLForConditionalGeneration.from_pretrained(args.model_path, **kwargs)


def train(args: argparse.Namespace) -> None:
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    processor = Qwen3VLProcessor.from_pretrained(
        args.model_path,
        trust_remote_code=True,
    )
    configure_video_processor(processor, args)

    print("Loading base model...")
    model = load_base_model(args)
    freeze_vision_modules(model)

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=args.lora_target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    if args.gradient_checkpointing:
        # use_reentrant=False is required for quantized + LoRA training.
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.enable_input_require_grads()

    train_records = read_jsonl(args.train_file)
    val_records = read_jsonl(args.val_file)
    print(f"Train records: {len(train_records)}, Val records: {len(val_records)}")

    train_dataset = MentalVlmTrainingDataset(
        train_records,
        processor,
        video_fps=args.video_fps,
        video_min_frames=args.video_min_frames,
        video_max_frames=args.video_max_frames,
    )
    val_dataset = MentalVlmTrainingDataset(
        val_records,
        processor,
        video_fps=args.video_fps,
        video_min_frames=args.video_min_frames,
        video_max_frames=args.video_max_frames,
    )

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.per_device_batch_size,
        per_device_eval_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        bf16=True,
        tf32=True,
        logging_steps=args.logging_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=False,
        remove_unused_columns=False,
        dataloader_num_workers=args.dataloader_num_workers,
        report_to=args.report_to,
        run_name=args.run_name,
        seed=args.seed,
        gradient_checkpointing=False,  # Managed manually above.
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collate_vision_language_batch,
    )

    trainer.train()

    # Save adapter and processor.
    adapter_dir = output_dir / "final_adapter"
    model.save_pretrained(adapter_dir)
    processor.save_pretrained(adapter_dir)
    print(f"Training complete. Adapter saved to {adapter_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LoRA/QLoRA fine-tune Qwen3-VL on mental-state videos")
    parser.add_argument("--model-path", type=Path, default="/root/autodl-tmp/models/Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--val-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)

    parser.add_argument("--video-fps", type=float, default=2.0)
    parser.add_argument("--video-min-frames", type=int, default=4)
    parser.add_argument("--video-max-frames", type=int, default=8)

    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora-target-modules",
        default=r"model\.language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)",
        help="Regex pattern (string) for PEFT target_modules. Defaults to Qwen3-VL language-model attention layers.",
    )

    parser.add_argument("--use-qlora", action="store_true", help="Use 4-bit quantization for the base model")

    parser.add_argument("--num-epochs", type=int, default=1)
    parser.add_argument("--per-device-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--dataloader-num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", default="qwen3vl-mental-lora")
    parser.add_argument("--report-to", default="tensorboard")
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    args.gradient_checkpointing = not args.no_gradient_checkpointing
    train(args)
