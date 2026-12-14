# Three-phase execution contract

Run the complete gated sequence with:

```bash
python scripts/run_three_phases.py
```

Use `--skip-capture` only when reusing captures from the exact same model
files, tokenized sequences, and sample seed. Existing manifest and matrix
fingerprints are still checked by downstream stages.

## Phase 1 — profile and select

- Captures the same token IDs at the target and donor MoE input points.
- Measures target-to-donor input-space compatibility for every layer pair.
- Rejects layer pairs that exceed the held-out input error threshold.
- Ranks candidate target slots using the current leave-one-out proxy
  (routing weight multiplied by measured expert output magnitude). This is
  a conservative proxy, not a full task-loss causal ablation.

## Phase 2 — compress and align

- Tests effective donor widths in ascending order (32, 48, 64, 96, 128,
  160, and the target physical width).
- Uses training rows to rank channels and fit Ridge/Procrustes transforms.
- Uses held-out rows for input/output acceptance only.
- Chooses the narrowest passing width. Remaining physical channels are
  zero-padded, so the target checkpoint's expert tensor shapes, parameter
  count, and inference layout do not change.
- Folds the input and output transforms into the three ordinary SwiGLU
  matrices. No LoRA, runtime adapter, or backpropagation is introduced.

## Phase 3 — graft and verify

- Writes only target expert tensors into a new checkpoint using the
  transactional safetensors writer.
- Preserves the target router, shared expert, attention, and residual path.
  Router recalibration is intentionally not applied: the graft replaces the
  function behind an existing target expert ID, so its routing boundary
  should remain stable. Changing the router before proving a valid graft
  would confound the experiment and can alter unrelated token assignments.
- Copies model metadata, checks checkpoint provenance, then compares base
  and candidate NLL with the same runner and evaluation sequences.

## Hard stop conditions

The orchestrator stops at the first failed stage. In particular, if no
layer pair passes the compatibility gate, Phase 2 does not run and no
candidate checkpoint is produced. A candidate that preserves NLL still
does not establish donor-specific STEM/reasoning/coding capability gain;
that requires separate held-out domain benchmarks after a valid graft.
