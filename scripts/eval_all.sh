# NOTE (v0.4): historical script from the v0.2 immediate-implant pipeline.
# Kept as run evidence for 20261210-043038-68ca; not part of the wizard backend.
#!/bin/bash
# Stage-D full evaluation: NLL + greedy generations, base vs ANNE output.
# Base NLL ~2.0 validates the numpy forward end-to-end (bad forward -> 4+).
# Output NLL vs base NLL on the SAME 48-seq set is the transplant verdict.
cd . || exit 1
BASE=basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated
OUT=output/Qwen3.5-2B-MoE-A1.3B-abliterated-ANNE
export PYTHONUNBUFFERED=1
{
echo "=== NLL base ($(date +%H:%M)) ==="
python3 -u -m anne_np.runner nll "$BASE"
echo "=== NLL anne-output ($(date +%H:%M)) ==="
python3 -u -m anne_np.runner nll "$OUT"
echo "=== GEN base ($(date +%H:%M)) ==="
python3 -u -m anne_np.runner gen "$BASE"
echo "=== GEN anne-output ($(date +%H:%M)) ==="
python3 -u -m anne_np.runner gen "$OUT"
echo "EVAL_ALL_DONE $(date +%H:%M)"
} 2>&1 | tee eval_all.log
