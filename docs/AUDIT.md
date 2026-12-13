# ANNE Repository Audit — Expert Transplantation Overhaul, Stage 1

Date: 2026-12-12. Scope: entire repo as it exists in `anne_github/` today, plus the
recorded evidence of the three prior runs (v0.2 "immediate-implant" pipeline) that
produced the currently-uploaded HF model `VADAGIN/Qwen3.5-2B-MoE-A1.3B-abliterated-ANNE`.

Method per overhaul spec §3: inspect before changing; distinguish confirmed defects
from potential failure modes; preserve working functionality. This report is based on
complete reads of every module, the three run-evidence logs, the legacy writer
diagnostics (`mapshift.py`, `swaptest.py`, `forensics.py`), and — new this session —
a reference-verified forward-parity harness (`scripts/a1_*.py`).

---

## 1. Existing implementation behavior

### 1.1 What the repository contains

The repo contains a **wizard GUI + analysis layer**, but the code that produced the
uploaded model (the v0.2 transplant writer) was never committed; it is absent.
Recorded facts about it survive only in `state/run3_state.json` and evidence logs.

Current modules and what they actually do:

| Module | Real function | Verified state |
| --- | --- | --- |
| `anne/audit.py` | Local + donor safetensors header audit, compatibility display | Works; layer-0 inventory now handles split/fused/multimodal-prefix layouts (this session's fix) |
| `anne/donor.py` | `DonorStreamer`: HTTP-range streaming reads of donor shards; per-expert fused slices without materializing | Works; used by run3 for 14.5 GB streamed |
| `anne/extractor.py` | Streaming *sampling* extraction: layer-0 router + 2 expert metadata records; **no expert payloads stored**; `bytes_size` counts wrong dtype size | Runs, but is a metadata demo, not extraction |
| `anne/profiler.py` | Base-model router profiling on 120 calibration seqs (real forward); ranks weak slots by lowest selection frequency | Works — but selection by low frequency alone violates spec §9 |
| `anne/validate.py` | `remote_sha_check`, `local_header_audit`, `causality_probe` | Works |
| `anne/state.py` | Run-state manifest load/summary | Works |
| `anne_np/runner.py` | Full numpy forward for the base (NLL/generation) | **Had a real math bug — see §2.1**; now fixed and reference-verified |
| `anne_np/stfile.py` | safetensors memmap reader (BF16→F32 widening) | Works |
| `gui/wizard.py` | 11-step wizard; steps 1–4, 9 real; steps 5–8 cosmetic (arithmetic from recorded run-state; no compression/selection/implant code exists) | Threading model sound; display strings claim methods that do not exist |
| `scripts/run_full.sh` etc. | v0.2 pipeline entry points | The pipeline code itself is gone from the repo; scripts reference it |

### 1.2 What the v0.2 pipeline did (from run-state + logs, confirmed)

Stage A: profiled base router on 120 seqs; ranked **768 slots = 24 layers × 32
experts — every expert in the model** for eviction by lowest routing frequency.
Stage B: streamed donor (14.52 GB), pruned donor experts 512→192 channels by
"Wanda" weight-magnitude scoring, applied "float64 ridge projection + residual
stream alignment (A_in/A_out)" — **display strings only; no such code existed in
any committed version** (grep verified: no wanda/ridge/A_in/A_out functions).
Layer mapping: `24 target layers <- 40 donor layers` by **index arithmetic alone**
(`mapshift.py` documented the mapping as `target_layer = donor_layer * 24/40`).
Stage C: wrote output with **2328 tensor patches = 768 experts × 3 + 24 routers** —
i.e. it replaced every expert *and copied donor router weights over the target's*.
`forensics.py` then documented writer bugs: off-by-one patch placement, router rows
zeroed/duplicated, shared-expert range corruption.

### 1.3 Verification of the uploaded model at the time

`eval_all.log` + `probe.log` + `freqcheck.log` (all v0.2-era): pipeline's own
evaluator said base NLL 2.0271 (cached, from a *broken* numpy evaluator — §2.1);
independent numpy evaluator said 7.0273; ANNE output NLL 9.4584 (4-seq smoke);
ARC 3/20; router frequencies diverged from layer 0 (L1 err 0.27). Model was
uploaded anyway with a disclosure note. **Conclusion: the uploaded model is
regressive garbage — raw unaligned donor weights + foreign routers + writer
corruption. It must be replaced.**

---

## 2. Confirmed architectural assumptions & defects

### 2.1 CONFIRMED DEFECT — numpy evaluator (fixed this session)

`anne_np/runner.py` `linear_attn`: missing SiLU on the conv1d output before the
q/k/v split. HF reference (`modeling_qwen3_5_moe.py` `causal_conv1d_fn(...
activation=self.activation)`) applies SiLU. Affected all 18 linear-attention
layers of the base and every NLL/generation ever computed with `runner.py`
(including v0.2's "7.0273" and the pipeline's cached "2.0271" — both wrong).
Fixed; verified against HF reference module-by-module to rel 1e-6 on layers
0/1/3/10/23; 6-seq NLL parity torch-ref 1.1024 vs anne_np 1.1024.

### 2.2 CONFIRMED DEFECTS — v0.2 transplant design (root cause of broken model)

1. **No representation alignment existed.** Donor and target share hidden size
   2048, so weights were copied directly. Same width ≠ same basis; Qwen4's
   hyper-connected residual stream is a *different geometry* than Qwen3.5's plain
   residual stream. Copying unaligned expert weights across this boundary is
   the primary reason the output produces garbage.
2. **Donor router weights were transplanted into the target** (24 router patches).
   The target router — the component that decides *when* an expert fires — was
   replaced wholesale, discarding the target's routing calibration to its own
   (untouched) shared expert + attention stack. Spec §6 violation.
3. **Selection = lowest routing frequency, applied to 100% of experts.**
   Correlation was treated as causation; no ablation; no redundancy analysis.
4. **Layer mapping by index arithmetic** (`i*24/40`), not by measured compatibility.
5. **Compression before alignment consideration** — Wanda pruning by weight
   magnitude alone, unvalidated downstream (output NLL 9.46).
6. **Uniform-width assumption**: donor I=512 forced to target I=192 by channel
   deletion; no variable-width runtime; the donor's fused gate_up layout was
   forced into the target's split layout by blind slicing.
7. **Writer corruption**: documented off-by-one patches, router row zeroing,
   shared-expert range corruption (forensics.py) — and the output was uploaded
   anyway.

### 2.3 Potential failure modes (not present in code today, to be guarded against)

- Tokenizer mismatch pairing: currently N/A — donor and base share the same BPE
  vocabulary (verified: same tokenizer.json family, vocab 248320, both shipped by
  Qwen; `README-tokenizer.md` states "Qwen4 uses the same BPE vocabulary as the
  Qwen3.5 series"). Exact token alignment holds by construction.
- Transformation stacking: no transformations exist yet anywhere; the manifest
  subsystem (§10) will be built before any second-generation transplant runs.

---

## 3. Files and functions requiring modification

| File | Change |
| --- | --- |
| `anne_np/runner.py` | conv-SiLU fix (**done**) |
| `anne_np/donor_runner.py` | NEW: streaming numpy forward of the donor (layer-batched, HTTP-range), for paired activation capture |
| `anne/era.py` | NEW: ERA subsystem — paired activation capture, ridge/Procrustes/SVD/CCA solvers, compatibility verdicts |
| `anne/layers.py` | NEW: layer compatibility matrix + evidence-based mapping |
| `anne/router_compat.py` | NEW: target router analysis (measured, never modified) |
| `anne/ablation.py` | NEW: causal ablation for slot selection (reversible) |
| `anne/compress.py` | NEW: activation-aware channel importance + retention validation |
| `anne/manifest.py` | NEW: transformation provenance + safe composition |
| `anne/dryrun.py` | NEW: dry-run transplantation report generator |
| `anne/writer.py` | NEW: reversible atomic checkpoint writer (only touched tensors; original preserved) |
| `anne/evaluate.py` | NEW: whole-model benchmark + regression (NLL per domain, generation, router behavior) |
| `gui/wizard.py` | Compatibility report page with evidence inspection (§15); remove fake-method display strings |
| `scripts/verify_output.py` | Extend to run the 4-level validation battery |
| `tests/` | NEW: 17 synthetic categories + real-checkpoint integration tests |

## 4. Missing tests (all, per spec §17)

None exist. To be built: identical-model representations; same architecture
different hidden dims; same dims different bases; partial alignability;
rank-deficient data; ill-conditioned alignment; tokenizer mismatch; incorrect
layer matching; router incompatibility; output magnitude mismatch; compression
capability loss; variable-width execution; sequential transformations; failed
checkpoint writes; interrupted/resumed processing; real checkpoint loading;
whole-model inference after transplantation.

## 5. Proposed implementation sequence (following spec §19)

1. ✅ Audit (this report).
2. Activation capture + paired alignment (ERA) — needs donor forward; same-token
   pairing valid (shared BPE).
3. Layer compatibility matrix.
4. Expert output compatibility (architecture-specific semantics: SwiGLU per
   family, fused gate_up in donor vs split in target — handled structurally).
5. Router compatibility (analysis only; target router untouched).
6. Selection via causal ablation (low-frequency ≠ useless).
7. Compression with retention validation.
8. Variable-width runtime: not needed this pair (I=512→192 requires channel
   reduction; runtime stays stock). Documented decision.
9. Transformation manifest.
10. Dry-run + reversible writer (atomic, tmp+rename, never overwrites source).
11. Whole-model benchmark + regression battery.
12. GUI integration + tests throughout.

## 6. Preservation list (working functionality kept)

- `anne/donor.py` DonorStreamer (chunked range reads, header cache) — the
  backbone of donor activation capture.
- `anne/audit.py` header parsing + the inventory fix from this session.
- `anne/profiler.py` router profiling forward (reused for capture bookkeeping).
- `anne/validate.py` all three checks.
- `anne_np/stfile.py`, `anne_np/runner.py` (post-fix; now reference-verified).
- `anne_np/audit.py`, `diffprobe.py`, `freqcheck.py` as regression tooling.
- Wizard threading/queue pattern; real steps kept, cosmetic steps replaced.
