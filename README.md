# ANNE — Autonomous Neural Network Extraction

**Extract first. Preserve everything. Evaluate second. Let the user choose what to implant.**

ANNE is a MoE expert extraction, compression, and transplantation system that
never overwrites the original models and never discards rare experts
automatically. All displayed controls connect to real backend operations —
streaming shard readers, live router profiling, HTTP-range donor access and
recorded run evidence. No fabricated metrics.

## Quick Start

```bash
pip install -r requirements.txt
python main.py
```

A dark-mode step-by-step wizard opens. First launch asks for the operating
mode, then walks through the ten workflow steps:

1. **Select Models** — local base MoE + donor MoE; download locally or stream
   (very large donors stay streamed, zero donor disk — your choice, never forced)
2. **Model Audit** — real architecture / expert-layout / shard audit
   (donor audited via live HTTP header reads)
3. **Donor Extraction** — shard-aware streaming extraction; every expert that
   activates at least once is preserved; nothing is implanted yet
4. **Base Analysis** — live router profiling on real calibration data
   (numpy forward runner, no torch required); base experts cataloged, not replaced
5. **Donor Selection** — percentage of the ranked extracted set
   (100%…10%), multi-criteria ranking, live storage math
6. **Compression** — storage-reduction targets 10%…90%, real width/byte
   tables; originals never overwritten
7. **Replacement Planning** — how many base experts to replace and in which
   direction (independent of donor selection)
8. **Implantation** — runs only after explicit confirmation; output written to
   `./output/`; original models untouched
9. **Validation** — remote sha256 verification against the HF hub, local
   structural audit, live causality probe, recorded evidence checks
10. **Results** — measured report with export

## Design Principles

- No gradient descent / backprop / LoRA / distillation — closed-form math only
  (Wanda channel scoring, float64 ridge projection, residual-stream alignment)
- Stream tensors from disk or HTTP ranges — never load full models
- Original base & donor models are never modified
- Every activated expert is preserved by default; rarely activated experts are
  not automatically weak
- Percentage-based donor selection and base replacement are independent decisions
- Donor selection % refers to the ranked extracted set, not the donor's total experts

## Directory Layout

```
ANNE/
├── main.py                 # Launch the GUI (--demo for a scripted walkthrough)
├── gui/wizard.py           # Step-by-step dark GUI (10 steps + mode page)
├── anne/                   # Core backend modules
│   ├── config.py           # settings, resource budgets, persisted preferences
│   ├── audit.py            # real architecture/tensor audits
│   ├── donor.py            # HTTP-range streaming shard reader
│   ├── extractor.py        # expert library, multi-criteria ranking, extraction jobs
│   ├── profiler.py          # live router profiling on the base model
│   ├── validate.py         # remote sha + structural + causality checks
│   └── state.py            # recorded run-state manifest
├── anne_np/                # numpy verification stack (forward runner, audits)
├── state/                  # run manifests, settings, quick-bench evidence
├── experts/                # Extracted expert library + manifest
├── output/                 # Final implanted models
├── basemodels/             # Local base models
├── datasets/               # Calibration / evaluation data
└── logs/                   # Evidence logs from recorded runs
```

## Recorded run evidence

`state/run3_state.json` carries the measured facts of run `20261210-043038-68ca`
(donor `orcarouter/Qwen4-35B-A3B-abliterated` → base
`Qwen3.5-2B-MoE-A1.3B-abliterated`): 14.52 GB streamed over HTTP ranges in
49.8 min, 768 transplant sets, 3.78 GB FP16 output, 2328 patched tensors,
banded audit PASS, causality PASS (≤5e-6), uploaded and server-verified at
https://huggingface.co/VADAGIN/Qwen3.5-2B-MoE-A1.3B-abliterated-ANNE
(sha256 `a8c3ca21…69d5d0561`). The NLL evaluator discrepancy is disclosed
openly in the state manifest and on the model card.

## Notes

- `Hf.txt` (HF token) is loaded if present and is gitignored — never committed.
- torch is optional; the verification stack and wizard run on numpy only.

## Cross-model transplant status

The legacy v0.3 cross-model transplant writer is currently fail-closed. Its
input projection was not folded into donor gate/up weights, and its output fit
used target residual inputs instead of actual target expert outputs. The new
`anne/functional_alignment.py` implements and tests the folded input/output
alignment math for functional replacement, but the end-to-end writer and
whole-model capability gate are not yet integrated. Do not treat the old
v0.3 patch artifacts or low-regression blend results as evidence of donor
capability transfer. See `docs/FUNCTIONAL_ALIGNMENT.md`.


## Cross-model transplant pipeline

See [docs/PIPELINE.md](docs/PIPELINE.md) for paired capture, input-space layer gating, actual target expert-output alignment, transactional checkpoint writing, and same-runner NLL verification. The pipeline intentionally creates no patches when no layer pair passes the measured compatibility threshold. NLL preservation is not evidence of donor capability transfer.
