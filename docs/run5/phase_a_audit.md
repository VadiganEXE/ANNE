# ANNE v0.5 Real-Model Run — Phase A: Repository & Environment Audit

Date: 2026-12-14 (UTC) · Auditor: agent session (fresh takeover) · Repo: VadiganEXE/ANNE

Everything below was verified by direct execution this session, not from
previous reports. Evidence files are listed in §F.

## A. Repository state (verified live on GitHub)

- HEAD of `main`: `22bdef7` "Rank donor candidates by measured expert contribution".
- **PR #1** merged (`706b99f`, 2026-12-14T01:58Z) — fail-closed alignment + checkpoint pipeline.
- **PR #2** merged (`dd04154`, 2026-12-14T02:09Z) — three-phase workflow.
- **PR #3** merged (`60513df`, 2026-12-14T02:39Z) — dataset-driven streaming discovery.
  The previously "uncertain" merge status is resolved: the code IS on main.
- **PR #4** merged (`22bdef7`, 2026-12-14T02:41Z) — measured expert contribution ranking.
- Repository is public; last update is from today (2026-12-14).
- Local copies on this machine (`/home/z/my-project` root repo, `anne_github/`,
  `anne_repo/`) are **stale divergent lineages that were never the GitHub
  history** (no remotes configured; none of the PR merge commits present).
  They are superseded; nothing from them was pushed onto `main`.
- Unit tests: `14 passed in 0.69s` (synthetic: alignment math, gates,
  compression/padding, checkpoint writing, stream byte-extraction). Synthetic
  tests are not real-model evidence; they gate code correctness only.

## B. Code audit findings and repairs applied this session

The audit read the actual implementations end-to-end: `anne/functional_alignment.py`,
`anne/compression_frontier.py`, `anne/layer_selection.py`, `anne/checkpoint.py`,
`anne/donor.py` (DonorStreamer), `anne_np/donor_runner.py`, `anne_np/runner.py`,
`anne_np/stream_discovery.py`, `scripts/c1_capture.py`, `scripts/c1_compat_matrix.py`,
`scripts/select_pairs.py`, `scripts/ablation.py` (new), `scripts/c1_build_patches.py`,
`scripts/c1_write_checkpoint.py`, `scripts/c1_verify_checkpoint.py`,
`scripts/run_three_phases.py`, and all four docs.

Findings (all fixed in commit "Phase A audit + pipeline repairs", see §F):

1. **Donor mismatch (critical).** Every pipeline entry point defaulted to the
   old donor `orcarouter/Qwen4-35B-A3B-abliterated` while the tracked
   `donor_index.json` is verified (§D) to index `nokeepai/Qwen4-35B-A3B-Unbound`.
   Left unfixed, byte offsets from the new index would have been applied to the
   old donor's shards. Fixed defaults in `scripts/c1_capture.py`,
   `scripts/c1_build_patches.py`, `gui/wizard.py` (two places); `state/settings.json`
   now records the donor explicitly. Historical scripts (`c2_*`, `b2_*`, `run_full.sh`)
   keep their old-donor references as archived evidence of prior runs.
2. **Capture contract drift (crash).** `scripts/c1_capture.py` reads
   `cap['router_logits']`, but `MoE.__call__` only wrote `topk_idx`/`topk_w`/
   `contribution_l2_sum` after PR #4. Donor capture would have died with
   `KeyError` at the first layer. Fixed: `MoE` capture now provides
   `router_logits`.
3. **Missing script (orchestrator crash).** `run_three_phases.py` Phase 1e and
   `docs/PIPELINE.md` invoke `scripts/ablation.py`, which did not exist (only
   `anne/ablation.py`). Added a thin wrapper, matching the `scripts/select_pairs.py`
   pattern.
4. **Discovery statistics were not persisted by the capture path.** The GUI
   discovery pass (`anne_np/stream_discovery.py`) processes sequences one at a
   time through a full 40-layer forward — it re-fetches all ordinary weights
   per sequence (~128 GB total), infeasible on a constrained container. The
   layer-batched capture pass in `c1_capture.py` fetches each layer's weights
   once for all 64 sequences, but discarded the per-expert contribution data.
   Fixed: `MoE` capture now exposes per-selection weighted output norms
   (`expert_norms`), and donor captures persist `contribution_l2_sum` (256
   experts/layer) plus `dom_contribution_l2_sum` (per calibration domain).
   Phase C statistics now come from the same single streaming pass as the
   Phase D captures.

Verified-correct (no change needed): Ridge fit (eigendecomposition, spectral
floor), orthogonal Procrustes (SVD), train/held-out separation with fixed
permutation seeds, folded-weight parity check (≤1e-8), ascending width search
with zero-padding (correctly documented as non-physical compression),
fail-closed pair selection (e_in ≤ 0.25), transactional checkpoint writer
(offset validation, dtype-preserving encoding — **BF16 stays BF16**, the
F16-rounding quirk exists only in the legacy v0.4 comparison path), sha256
provenance chain from capture → matrix → patches → checkpoint → verification,
and the same-runner NLL gate (≤ +0.01).

Numerics note for all NLL numbers (including the 1.2369 standing baseline):
the numpy evaluator reads BF16 weights, widens to FP32, then rounds to FP16
— identically for base and candidate, so comparisons are same-runner fair;
absolute values carry that systematic rounding.

## C. Execution environment (measured this session)

| Resource | Intended profile | This container |
|---|---|---|
| CPU | — | 2 × Intel Xeon (logical) |
| RAM | < 24 GB | **4.14 GB total, no swap** (3.65 GB available) |
| GPU/VRAM | < 6 GB | **none** |
| Disk | NVMe | 10.5 GB total, 8.39 GB free |
| Stack | torch/CUDA optional | numpy 2.1.3, scipy 1.14.1, requests, huggingface_hub, tokenizers 0.23.3 (installed this session); **no torch/transformers** |

The pipeline is numpy-first by design and runs here, with these constraints:
- The donor (113.6 GB) can never be stored; only byte-range streaming (as required).
- HTTP range reads: status 206 confirmed on both models; single-stream 8.8–9.7 MB/s;
  **12-worker parallel expert windows: 48.8 MB/s aggregate** (measured this session,
  `scripts/bench_donor_stream.py`).
- Long runs must be resumable: donor capture checkpoints every layer
  (`state/capture/donor_ckpt/H_L.npz`), compat matrix checkpoints every 20 pairs.

## D. Model verification (live HF metadata, this session)

Target `luvette/Qwen3.5-2B-MoE-A1.3B-abliterated` (revision `e1f4895b`):
public, single `model.safetensors` = 3,776,699,672 bytes, BF16, 2672 tensors.
Qwen3_5MoeForCausalLM: 24 layers, hidden 2048, 32 experts, **top-12**, shared
expert width 32, MoE width 192, vocab 248320, **tied embeddings**, hybrid
linear/full attention (`layer_types` in config), 8 q-heads / 2 kv-heads.

Donor `nokeepai/Qwen4-35B-A3B-Unbound` (revision `51d1db69`): public, 33
shards, 113,646,722,552 bytes total, BF16. Qwen4MoeForConditionalGeneration:
40 layers, hidden 2048, **256 experts, top-8**, shared expert width 512, MoE
width 512 (fused gate_up 1024×2048 + down 2048×512 per expert = 6.3 MB),
vocab 248320, untied lm_head, PLE n-gram table ≈ 41 GB (128 shards ×
1250028 × 128, BF16), hyper-connections (4 × 2048 streams), linear attention
except every 4th layer, separate Qwen4Tokenizer.

`donor_index.json` (tracked) vs live nokeepai index: total_size
113,646,523,896 **equal**, full weight_map comparison **0 mismatches** — the
tracked index is current for the selected donor.

Tokenizer handling: calibration text is tokenized with the **target**
tokenizer and the same token IDs are run through both models (paired capture
requires identical tokens; donor vocab size equals target's but that is not
assumed to imply parity). A direct tokenization-parity check (both tokenizers
encoding representative text from each domain) is scheduled for Phase B once
both tokenizer files are local.

## E. Feasibility assessment for real-model execution here

- **Phase B (target baseline)**: target is one 3.78 GB file; baseline NLL uses
  the same numpy runner/eval set as post-transplant verification. Est. 20–60 min
  on 2 cores; resumable per sequence.
- **Phase C/D (donor streaming + captures)**: the previous real run on the old
  donor measured 66.65 GB streamed / 40 layers / ~72 s per layer on a stronger
  container (logs/c1_donor.log). At 48.8 MB/s network plus 2-core compute, the
  pass is expected to take ≈ 1–2.5 h here; per-layer resume makes it robust to
  container recycling. PLE rows (~107 K rows × 256 B) are fetched once and
  disk-cached.
- **RAM plan**: donor capture peak ≈ 2 GB (padded 4-stream states 1.07 GB +
  one 24-expert window ≈ 151 MB + per-layer ordinary weights ≈ 100 MB) — fits
  3.65 GB with margin. The all-256-experts fetch that previously OOM'd a 4 GB
  box is avoided by the windowed path.
- **Disk plan**: base 3.78 GB + captures ≈ 3.6 GB + candidate library (size
  capped per §E below) must stay under ~8.3 GB; capture files are deleted only
  after patches/checkpoint are built and hashes recorded, and the Phase F
  candidate checkpoint (3.78 GB) is budgeted by freeing captures first. If the
  Phase D gate rejects all 960 pairs (historical minimum e_in ≈ 1.60 vs
  threshold 0.25), no checkpoint is written and the candidate library becomes
  the primary deliverable.
- Candidate retention budget on this container: `keep_per_layer` will be set to
  fit ≈ 1–2 GB (e.g. 4–8 experts/layer ≈ 1–2 GB), with full per-expert
  statistics for ALL 256 experts × 40 layers retained regardless (tiny), so
  the selection remains inspectable even when tensors are not all retained.

## F. Evidence index

- `state/run5/env_audit.json` — hardware/dependency snapshot (this session).
- `state/run5/hf_meta.json` — live HF metadata verification for both models
  (configs, sizes, range-read tests, throughput, index comparison).
- `scripts/bench_donor_stream.py` + its output in this session's log —
  streaming benchmark on the new donor (48.8 MB/s, exact-dtype slices, finite
  decoded weights).
- Unit-test run: 14/14 pass after all repairs.
- Historical logs (pre-existing, old donor): `logs/c1_donor.log`,
  `logs/c1_target.log`, `logs/bench_net.log`.

## G. Next phases

Phase B: download target (sha-verified), tokenizer parity check, runner
selftest, resumable baseline NLL on the 48-sequence eval set, generation smoke
test. Then C (donor capture + discovery stats + candidate library), D
(compatibility matrix — the decisive gate), E–G as gates allow.
