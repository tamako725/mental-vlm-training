# mental-vlm-training

Real-video mental-state data production and VLM fine-tuning for companion-robot research.

This repository contains the reusable code needed to:

1. Discover and download candidate interaction videos.
2. Propose, review, and promote short human–child or human–pet clips.
3. Generate single-pass current/desired mental-state data with isolated Codex tasks.
4. Apply local quality gates and create readable/reviewable archives.
5. Prepare for Qwen3-VL video + ASR LoRA fine-tuning.

It intentionally excludes the original MENTIS paper benchmark, its six-branch engine, legacy API baselines, real videos, generated private data, credentials, and model weights.

## Prediction target

For every meaningfully observable human, the current production schema describes:

- current emotion, energy, attention, need/concern, communication intent, and attitude/trust;
- desired next emotion, energy, self-state, and interaction state;
- optional interaction preferences and boundaries;
- observable evidence and uncertainty.

The pipeline does **not** output physical next actions or robot decisions.

## Repository layout

```text
mental_vlm/   # schemas, prompts, media helpers, quality gate, workflow
tools/        # acquisition, clipping, generation, review, and archive CLIs
tests/        # privacy and pipeline invariants
configs/      # non-secret training configuration templates
training/     # training implementation handoff
docs/         # design and experiment notes
data/examples # synthetic schema examples only
```

## Local setup

Python 3.11 and FFmpeg are recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-video.txt
python -m pytest -q
```

Install Codex on `PATH`, or set a local environment variable without writing it to the repository:

```powershell
$env:MENTAL_VLM_CODEX = 'C:\path\to\codex.exe'
```

## Data generation

Generate raw, label-free inputs from a local manifest:

```powershell
python .\tools\build_raw_video_inference.py `
  --manifest .\data\real_interaction_clips\manifest.jsonl `
  --output .\data\real_interaction_clips\inference\raw_video_inputs.jsonl
```

Prepare context-only tasks:

```powershell
python .\run.py prepare-mental `
  --input .\data\real_interaction_clips\inference\raw_video_inputs.jsonl `
  --media-root .\data\real_interaction_clips `
  --output-dir .\outputs
```

Run the single-pass production wrapper on the resulting task directory:

```powershell
.\tools\run_mental_single_pass.ps1 `
  -TaskDirectory .\outputs\mental_tasks_YYYYMMDD-HHMMSS `
  -Manifest .\data\real_interaction_clips\manifest.jsonl
```

The wrapper performs one content-generation attempt per pending sample, local validation, quality selection, and Markdown/CSV/JSONL export. Existing response IDs are skipped during resume.

## Hugging Face dataset package

Build a private VideoFolder-style upload directory from approved local clips and generated predictions:

```powershell
python .\tools\build_hf_dataset_package.py `
  --clips-root D:\path\to\Mentis\data\real_interaction_clips\clips `
  --generated-root D:\path\to\Mentis\data\generated\real_interaction_188_v0.3 `
  --output D:\path\to\mental-vlm-dataset-upload `
  --repo-id tamako1912sjtu/mental_vlm_dataset
```

The output directory contains `train/`, `review/`, `annotations/`, `dataset_manifest.json`, and a dataset card. Upload it only to a private Hugging Face dataset repo because the media contains real faces and voices.

## Training direction

The planned first model is `Qwen/Qwen3-VL-8B-Instruct` with:

- native short-video input;
- ASR transcript supplied as text;
- frozen vision encoder and projector for the first experiment;
- language-attention LoRA (`r=8`, `alpha=16`, `dropout=0.05`);
- comparison between domain-only and domain/general-replay 1:1 training.

The example configuration is `configs/qwen3vl_lora.example.yaml`. It is a design template, not a final server command; batch size, learning rate, QLoRA, and distributed settings depend on server GPUs.

## Data and secrets

Real media and labels are not versioned in this repository. Store them under ignored directories or an access-controlled dataset repository. Before every push:

```powershell
git status --short
git diff --cached
```

Never commit `.env`, API keys, GitHub tokens, Bilibili cookies, private video data, model weights, adapters, or checkpoints. See `SECURITY.md`.

## License

Apache-2.0. See `LICENSE`.
