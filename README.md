# ANNE — MoE Expert Analysis and Transplantation

**Measure first. Transform only when compatible. Never publish an unverified checkpoint.**

ANNE is a research tool for inspecting MoE checkpoints, profiling routers,
measuring cross-model expert compatibility, and testing expert replacements.
The original base model is never modified.

## What currently runs

- Model audit: real local checkpoint and streamed donor-header inspection.
- Donor sampling: indexes donor shards and samples two layer-0 experts for
  metadata/checksums. It does **not** yet extract every activated expert
  payload into a complete expert library.
- Base analysis: real NumPy router profiling.
- GUI steps 5–7: historical run-state views and storage/replacement estimates,
  not executable extraction/compression/replacement operations.
- GUI step 8: displays the CLI pipeline; it does not claim to run a transplant.
- CLI transplant pipeline: paired capture, measured layer gate, on-demand evaluation of actual target
  expert outputs, folded expert alignment, transactional checkpoint
  writing, and same-runner NLL verification.

## Quick start

```bash
pip install -r requirements.txt
python main.py
```

For the gated three-phase runner, see [docs/THREE_PHASES.md](docs/THREE_PHASES.md):

\`\`\`bash
python scripts/run_three_phases.py
\`\`\`

The individual experimental cross-model steps are documented in [docs/PIPELINE.md](docs/PIPELINE.md).
The underlying sequence is:

```bash
python scripts/c1_capture.py target
python scripts/c1_capture.py donor
python scripts/c1_compat_matrix.py
python scripts/select_pairs.py
python scripts/ablation.py
python scripts/c1_build_patches.py --slots-per-layer 1
python scripts/c1_write_checkpoint.py
python scripts/c1_verify_checkpoint.py
```

The pipeline intentionally stops if no layer pair or expert passes held-out
alignment. The recorded Qwen3.5-2B/Qwen4-35B measurements previously showed
minimum layer input error around 1.60, far above the current 0.25 acceptance
threshold. Unless new captures/measurements improve that result, zero layers
will be approved and no checkpoint will be produced.

## Technical constraints

- No LoRA, runtime adapters, router replacement, or full-model fine-tuning in
  this closed-form path.
- Input and output transforms are folded into target-layout SwiGLU weights.
- Adaptive compression tests effective widths and zero-pads the narrowest passing graft to the target tensor shape.
- Target router, shared expert, attention, and residual-stream weights remain
  untouched.
- The safetensors writer validates tensor names/shapes/dtypes and atomically
  publishes a new file; it does not modify the base.
- Functional matching is not proof of donor-specific capability transfer.
  NLL preservation is not a capability gain. Domain-specific held-out task
  improvements still need to be demonstrated.

## Historical evidence

Files under `state/` and `logs/` include earlier run records. Those records
are historical; they are not evidence that the new alignment pipeline has
produced a valid transplant. In particular, do not reuse old v0.3/v0.4 patch
archives or blended checkpoints as source material.

## Tests

```bash
python -m unittest discover -s tests -v
```

The synthetic tests validate alignment math, adaptive compression/padding, layer-selection gates, and
transactional checkpoint writing. They do not replace full-model integration
or domain benchmark evaluation.

## Credentials

Set `HF_TOKEN` or put the token in local `Hf.txt`. The token file is
gitignored and must never be committed.
