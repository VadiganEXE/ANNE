# ANNE — 960-Pair Alignment Failure: Interim Investigation Report (Task 1 near-complete)

Date: 2026-12-14. Session continues from v0.5 evidence (`state/run5/`, HEAD `2ec755d`).

## Status

- **Task 1 (audit of measurements): COMPLETE** — findings below.
- **Task 2 (8-method comparison): instrumented** (`scripts/compare_alignment.py`, ready to run once donor capture finishes).
- **Task 3–5: pending** (blocked on donor capture completion, see "resume").
- Donor capture re-run reached layer 22/40 before an HF CDN network error killed it.
  All 22 layers + checkpoints are on disk; the script resumes from the newest
  layer with both a capture and a checkpoint (no recompute of finished layers).

## Task 1 findings — audit of the measurements

### What was measured (verified from code, both captures re-executed today)

- **Tensors captured**: at each layer, `X` (MoE-block input) and `h` (residual
  stream entering the MoE block), per token; plus router logits/probs, top-k
  selection, entropy, per-domain labels, and (donor) weighted per-expert output
  contribution. Stored: per-layer second-moments, means, and retained row
  samples `Xs`/`hs` (fp16), `sample_indices` (RandomState(11), identical
  target/donor).
- **Capture positions — equivalent?** Yes, verified functionally:
  - target `X` = `post_attention_layernorm(h)` — the exact MoE input;
  - donor `X` = `mixed2` = hyper-connection gated-residual mix of `hyper_in2`
    — the exact input the donor MoE block receives (`moe_hc(x)` before
    `moe(mixed2)`). Both are "the tensor the router and experts of that layer
    actually consume". Positions are correct.
- **Token pairing**: identical token IDs, same order (fingerprint-checked
  manifests). Tokenizers verified byte-identical on 13/13 calibration cases
  (v0.5 `state/run5/tokenizer_parity.json`: vocab 248077 both, all
  `identical: true`). Padding/invalid tokens: none — sequences ≥16 tokens,
  truncated to 512, all real tokens; domain split 16 seqs × 4 domains,
  9938 tokens total, seed 7.
- **Scale handling**: raw activations, no centering/whitening; the metric is a
  *relative* error so global scale cancels, but per-row scale mismatches
  (target row-norm ≈ 49 vs donor ≈ 9.8 at L0) remain inside the fit.
- **Held-out protocol**: fit rows vs held-out rows disjoint; same metric for
  all 960 pairs (`c1_compat_matrix.py`), fingerprint-gated, fail-closed.
- **One real methodology defect found (now fixed)**: the original gate fit a
  2048×2048 ridge map from only 2048 training rows **sampled from a 4096-row
  capture** — an underdetermined fit whose held-out error measures
  training-span miss, not model incompatibility. The v0.5 diagnostics'
  `self_layer_sanity` (target L2→L2, held-out 0.347 > 0.25 gate) proves the
  gate could not be passed even by a model mapping to itself.
  Fix applied today: `SAMPLE_TOKENS 4096 → 8192` in `scripts/c1_capture.py`;
  target re-captured (24/24 layers, verified), donor re-capture in progress
  (22/40). Compat fits must use ≥6144 fit rows vs 2048 dims.

### Why 960 pairs failed — evidence-backed decomposition

1. **Not a tokenizer/pairing failure** — token IDs are identical (verified).
2. **Partly a fit-adequacy artifact** (underdetermined ridge; fixed) — this
   inflated all errors, but does not by itself explain the *gap* to 0.25.
3. **Genuinely different representation geometry** (v0.5 diagnostics, real
   captures): CKA ≈ 0.0 for best pairs; principal angles 72–78° (top-10
   subspaces); effective ranks 0.04–0.07 of dimension; train 0.035 vs
   held-out 1.60 for t2→d0 (extreme overfit signature); same-model
   cross-layer references are also 1.5–3.9 — i.e., **cross-layer maps within
   ONE model fail as badly as cross-model**, so the 0.25 gate was never
   achievable by *any* linear map, including within the target itself
   (self-layer 0.347 floor under the old split).
4. **Interpretation**: the gate measured "is there a linear map between raw
   token-position activations of different (sub)networks". The answer is no —
   not cross-model, and not even cross-layer within a model. That does NOT
   establish that a donor *expert function* cannot be represented in the
   target basis (Tasks 3–5), which is the actual transplant question.

## Resume commands (next session, deterministic)

```bash
cd /home/z/my-project/ANNE
# 1) finish donor capture (resumes at L22):
python3 scripts/c1_capture.py donor
# 2) recompute the 960 matrix with overdetermined fits (6144/2048 split):
python3 scripts/c1_compat_matrix.py
# 3) 8-method controlled comparison (train/held-out separated):
python3 /home/z/my-project/scripts/compare_alignment.py pairs
python3 /home/z/my-project/scripts/compare_alignment.py controls
```

Target checkpoint verified byte-identical to baseline this session
(sha256 `bb167bbb…fa6`, 3,776,699,672 bytes). HF token staged at `ANNE/Hf.txt`
(gitignored, never committed). PLE row cache (107,215 rows) on disk at
`state/capture/ple_rows.npz`.
