# Data directory

Real videos, generated predictions, reviewed labels, ASR transcripts, and model-ready datasets are intentionally excluded from Git.

Expected local layout:

```text
data/
  real_interaction_clips/
    sources/
    clips/
    manifest.jsonl
    inference/
  generated/
  training/
```

Only synthetic examples under `data/examples/` may be committed. A future public or access-controlled dataset release can be published separately on Hugging Face.
