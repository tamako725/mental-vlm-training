# Training workspace

The training implementation will target `Qwen/Qwen3-VL-8B-Instruct` with a detachable LoRA adapter.

Before adding a runnable training script:

1. Review the nine attention-queue samples and create an immutable reviewed dataset version.
2. Add ASR text without guessing speaker identities.
3. Split by creator and source video; never split clips from one source video across train/eval/test.
4. Convert one video into one conversation sample, keeping all visible people in one JSON response.
5. Confirm the server GPU model, count, VRAM, CUDA, and PyTorch versions.

See `docs/2026-08-14-qwen3-vl-lora-training-notes.zh-CN.md` for the initial experiment design.
