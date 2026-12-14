# ANNE v0.5 Real-Model Run — Phases C & D: Donor Discovery, Alignment, and the Compatibility Gate

Date: 2026-12-14 (UTC) · Target: `luvette/Qwen3.5-2B-MoE-A1.3B-abliterated` ·
Donor: `nokeepai/Qwen4-35B-A3B-Unbound`

## A. Donor streaming — executed for real, end to end

- **PLE n-gram rows**: 107,215 unique rows fetched from the 41 GB table as
  scattered 256-byte range reads (32 keep-alive sessions), then disk-cached.
  The table itself was never downloaded.
- **Full 40-layer donor forward** over the 64-sequence calibration set
  (9,938 tokens; 16 per domain: gsm8k, humaneval, arc, wikitext; target
  tokenizer; token fingerprint shared with the target capture).
  Per layer ~67–85 s, ~1.67 GB streamed per layer, ≈ 67 GB total for the
  pass — all via 48 MB/s parallel byte ranges. **Zero complete shards and
  zero complete fused tensors were ever fetched or retained.** Resumed
  across 10 container-safe chunks via per-layer ragged state checkpoints.
- Router entropy per layer ≈ 5.29–5.44 (donor) vs 2.29–3.43 (target): the
  donor's 256-expert router is far more diffuse than the target's top-12.
- ~245–252 of 256 experts activate per layer on this calibration set.

## B. Discovery statistics and retained candidates (Phase C deliverables)

Collected for **all 256 experts × 40 layers** during the same streaming pass:
routing frequency, routing-weight sums, weighted output-contribution L2
(PR #4's metric), and all of the above split by calibration domain
(`state/capture/donor/L*.npz`).

Candidate library (`experts/streamed_candidates/candidate_library.json`):
- Selection = union of global contribution / routing-weight / frequency
  rankings plus per-domain coverage quotas (`select_candidates`, PR #3/#4 logic).
- **80 experts retained (top 2 per layer)** as exact source-dtype BF16 bytes
  with per-tensor SHA-256, shapes, and provenance — 503 MB, disk-capped for
  this container (1.6 GB free). Full statistics for every one of the 10,240
  experts are in the manifest, so the selection is inspectable and re-rankable
  without the tensors.
- Candidates are **provisional only**; none was transplanted (see §C).

## C. Compatibility gate (Phase D) — executed, and it failed closed

- Paired captures verified: identical token fingerprint, sample seed (11),
  sample count (4096) on both sides; model identities recorded.
- **960/960 target×donor layer pairs measured** (ridge fit on 2048 rows,
  held-out error on 1024 rows, per `c1_compat_matrix.py`).
- Result: **best held-out e_in = 1.5968 (target L02 → donor L00)**; the
  acceptance threshold is 0.25. All 24 target layers rejected. Every target
  layer's best donor layer is donor L0.
- `select_pairs.py` verdict: **"No compatible layer pair. No transplant is
  approved."** Per the three-phase contract, Phase 2 (patches), Phase 3
  (checkpoint write) and post-transplant evaluation **did not run**. No
  checkpoint was produced; the pristine target is untouched.
- Slot ranking (Phase 1e) completed for the record: the 8 lowest-causal-mass
  slots per layer carry ~1.5–21% of layer LOO mass with routing frequency
  ≈ 0.001 — nearly dead slots that would have been ideal graft sites had any
  donor expert been compatible.

## D. Why the gate fails — measured bottleneck analysis

All measurements from `state/run5/compat_diagnostics.json` on the real captures:

1. **The linear map does not generalize.** Train error 0.035 → held-out 1.60
   for the best pair: with 2048 samples in a 2048-dimensional space (n ≈ p),
   ridge interpolation memorizes the fit rows. But more data alone would not
   rescue the gate, because:
2. **The representation spaces are essentially unrelated.** Linear CKA ≈ 0.00;
   principal angles between the top-50 PCA subspaces are ≈ 73° (best pair) and
   ≈ 82–83° on average (90° = orthogonal). Whitened-ridge (conditioning-fixed)
   scores 2.02 — worse. This is not an ill-conditioning artifact.
3. **Layer-specific bases are the norm, not a cross-model quirk.** The
   same-model reference is equally bad: target L2 → target L0 held-out error
   is **1.49**, statistically indistinguishable from the best cross-model pair
   (1.60). Even a self-map (t2→t2) fit on 1024 rows yields 0.35 held-out error
   at this sample budget.
4. **Scale and spectrum.** Target MoE inputs have 2–4× the row norm of donor
   inputs (22–42 vs 9.8). Both spectra are broad (top-5 singular values within
   2×; top-10 dims carry only 4–11% of variance; effective rank ≈ 80–160
   dims) — no "massive activation" artifact; this is genuine basis mismatch.

### Interpretation

Input-space linear alignment (Ridge `A_in`) cannot bridge two independently
trained lineages (Qwen3.5-2B vs Qwen4-35B-A3B): their post-attention MoE
input geometries share almost no principal directions, and the only reason
early donor layers score "best" is their proximity to the shared BPE
embedding geometry. This measurement corroborates, with a corrected and
fail-closed pipeline, two earlier independent findings:

- the v0.4 κ-blend ladder (state/v04_kappa_ladder.json): every κ > 0 graft
  degraded NLL monotonically (κ=1.0: +18.05%, κ=0.025: +0.09%), i.e. any
  donor injection hurt in proportion to its weight;
- the literature reviewed earlier (Qwen1.5-MoE upcycling, SOLAR DUS, survey
  2410.07524): expert grafting works when models share an initialization
  lineage, or when the graft is followed by continued training. Neither
  condition holds for a zero-backprop, closed-form transplant across these
  two lineages.

## E. Technically justified next steps (ranked by evidence)

1. **Same-lineage donor (upcycling direction).** Re-run this exact pipeline
   with a donor that shares the target's initialization (another
   Qwen3.5-2B-MoE-family checkpoint). The CKA / principal-angle probe now in
   `scripts/diagnose_compat.py` is a 30-second pre-filter: run it before any
   full donor pass.
2. **Accept that zero-backprop cross-lineage grafting requires a post-graft
   training phase.** Keep ANNE's extraction/selection/checkpoint machinery
   (all of it executed and verified in this run), and add a short post-graft
   distillation stage — the constraint that is unsatisfiable here is the
   closed-form/no-backprop contract itself, not the tooling.
3. **More calibration data + richer alignment (kernel ridge / small MLP map)
   would fix the sample-starvation term (finding 1) but not the basis-mismatch
   term (findings 2–3).** Not recommended as the immediate next step.

## F. Status against the run plan

| Phase | Status |
|---|---|
| A audit, environment, model verification | executed, committed |
| B target baseline (sha-verified, NLL 1.236852, domains, gen smoke) | executed, committed |
| C donor streaming + discovery + candidate retention | executed (this doc) |
| D paired alignment + 960-pair matrix + gate | executed — **gate rejects all pairs** |
| E compression frontier / patch build | not run (gate failed — by design) |
| F checkpoint write | not run (nothing approved; base untouched) |
| G post-transplant eval | not run (no candidate exists) |

Experts selected for transplantation: **none** (0 of 10,240 measured; 80
provisional candidates retained on disk for future work). Output checkpoint:
**none produced — the correct fail-closed outcome.**
