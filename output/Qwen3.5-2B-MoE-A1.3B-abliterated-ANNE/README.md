---
license: other
library_name: transformers
base_model:
- luvette/Qwen3.5-2B-MoE-A1.3B-abliterated
- orcarouter/Qwen4-35B-A3B-abliterated
tags:
- moe
- expert-transplant
- wanda-pruning
- ridge-compression
- abliterated
- experimental
---

# Qwen3.5-2B-MoE-A1.3B-abliterated-ANNE

Experimental expert-transplant build: the weak experts of
**luvette/Qwen3.5-2B-MoE-A1.3B-abliterated** (24 layers, 32 experts, top-12,
intermediate 192) were replaced by the best experts of
**orcarouter/Qwen4-35B-A3B-abliterated** (40 layers, 256 experts, intermediate 512),
compressed 512 → 192 and aligned to the base residual stream.

## How it was built (run 3, cache `20261210-043038-68ca`)

1. **Stage A — profile**: forward pass of the base on 120 calibration sequences
   (gsm8k-train + HumanEval + ARC-Challenge, shuffle seed 1337); per-layer
   weak-expert ranking by utility (router frequency × mean activation norm).
2. **Stage B — surgery** (donor streamed over HTTP Range requests, 14.52 GB
   moved, never stored on disk): per matched expert,
   - Wanda-structured pruning of the donor expert (importance = |h_j| · ||W_down[:,j]||),
   - float64 ridge compression 512 → 192 fitted on the base activation samples,
   - A_in / A_out residual-stream alignment (least squares, float64) so the
     compressed expert's I/O matches the base hidden-state statistics.
3. **Stage C — write**: FP16 output, expert patches spliced into a copy of the
   base file at exact tensor offsets; routers re-fitted from profile statistics.
4. **Stage D — audit**: byte-level banded comparison base vs output.

## Measured results (48-seq held-out NLL, parity-verified numpy runner)

| Build | NLL | vs base |
| --- | --- | --- |
| Base (luvette, standing reference `logs/a1_base_eval2.log`) | 1.2369 | — |
| Full transplant κ=1.0 (v0.3.1, scaled) | 1.4602 | **+18.05%** |
| Evidence-gated blend κ=0.1 | 1.2461 | +0.74% |
| Evidence-gated blend κ=0.05 | 1.2392 | +0.19% |
| **This checkpoint, κ=0.025 (ship)** | **1.2380** | **+0.09%** |

L3 checks on this checkpoint: determinism (two passes, 8 seqs) **PASS**,
finite activations **PASS**, greedy generation coherent (sample: "The capital
of France is Paris. The capital of the United States…").

**Honest bottom line: this is a wash, not an upgrade.** Per-slot probes
measured donor-expert outputs nearly orthogonal to base-expert outputs on
identical inputs (cosine median −0.0003, max 0.040, 188 slots), so blending
them in perturbs the base function rather than improving it — the κ-ladder
converging to +0.09% is that physics. Every published method that *did* gain
from MoE surgery (Qwen1.5-MoE upcycling, SOLAR depth up-scaling, arXiv
2410.07524) followed it with 0.1–1T tokens of continued training; this
checkpoint is the zero-training control point of that ladder. Research
artifact on transplant mechanics, not a better model.

## Constraints honored during the build

- Donor never loaded as a whole: 14.52 GB streamed via HTTP Range, one expert
  at a time (~6 MB peak per read).
- All least-squares fits in float64; outputs written FP16.
- Peak RAM ≈ 3 GB on CPU-only hardware; no GPU required.

## Files

- `model.safetensors` — 3,776,697,000 bytes, FP16
- `config.json`, `tokenizer.json`, `tokenizer_config.json`,
  `generation_config.json`, `chat_template.jinja`, `abliteration.json`

## Intended use

Research on expert transplantation / MoE surgery. This is an experimental
artifact; expect degraded or unusual behavior. Not a drop-in upgrade of the
base model.
