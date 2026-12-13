# NOTE (v0.4): historical script from the v0.2 immediate-implant pipeline.
# Kept as run evidence for 20261210-043038-68ca; not part of the wizard backend.
#!/bin/bash
export PATH="/home/z/.venv/bin:$PATH"
cd .
python main.py --auto \
  --donor "orcarouter/Qwen4-35B-A3B-abliterated" \
  --base "Qwen3.5-2B-MoE-A1.3B-abliterated" \
  --datasets "datasets/gsm8k_train.jsonl,datasets/humaneval.jsonl,datasets/arc_challenge.jsonl" \
  --protection "datasets/protection_shakespeare.txt" \
  --stream-mode range \
  --split 1 \
  --coverage 1.0 \
  --resume-cache "${ANNE_RESUME:-20261210-043038-68ca}"
