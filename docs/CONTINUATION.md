# ANNE Overhaul — Session Continuation State

**Updated: 2026-12-12 (session 4).** This header supersedes older content
below. Work order: read this, then §1.

## Session 4 progress (verified facts)

**Target capture COMPLETE** (session 4 start): 24/24 layers in
state/capture/target/ (fp16 samples, 727MB).

**Streaming fixes (all measured, each one fixed a real stall):**
1. HF 429: /resolve quota is 5000 req/5min. Added `cdn_url()` — resolve each
   shard ONCE to its CDN URL; range reads hit the CDN directly. Resolver
   traffic: 33 total instead of ~107K. PLE row fetch went from failing to
   162 rows/s sustained (107,215 rows in 11 min, zero failures).
2. `requests.get()` opens a fresh TLS connection per call (~1s handshake):
   embed_rows for 9,938 tokens was stalled at 91KB/s. Added per-thread
   keep-alive session pool in DonorStreamer (`_session()`).
3. 1GB single range requests stall against the CDN (0 MB/s); 32MB chunks
   stream fine (10MB/s+ each, 6 workers = 54MB/s for a 1GB tensor).
   `tensor_bytes` now auto-chunks at 32MB.
4. MoE full_fetch redesigned twice more after OOMs at 64-seq scale:
   (a) whole-tensor fetch = 1.6GB resident -> OOM on 4GB box;
   (b) selection-first (fetch after routing) still 1.6GB when the router
       picks all 256 experts;
   FINAL: windowed — fetch 24 experts at a time, compute, free.
   Byte-exact vs serial slices (verified, np.array_equal), 10x faster
   (174.8s -> 18.0s on a 64-token call).
5. Capture loop was calling MoE PER SEQUENCE: 64 calls x up-to-80MB fetches
   = ~5GB/layer (67GB observed for L0). Fixed: one batched MoE call per
   layer (exact — routing and expert outputs are per-token).

**PLE rows disk-cached** (state/capture/ple_rows.npz): 107,215 rows,
reload in ~2s instead of 11 min re-fetch.

## Resume point (next session)

1. `ls state/capture/donor/` — a capture run was live when session 4 ended
   (restarted 3x after OOM/stall fixes; final launch healthy at 720MB RSS).
   L0 file may or may not exist. The script is NOT resumable per layer yet:
   if files are missing, re-run `python3 scripts/c1_capture.py donor`
   (PLE cache makes the 11-min fetch free now). L0 with all fixes should
   take ~2-4 min/layer (the 1001s L0 included the 67GB redundant fetch).
   Budget: 40 layers x ~3min ~ 2h if 3min/layer holds.
2. If a layer is much slower than expected, profile with py-spy (installed):
   the likely compute floor is the per-token delta-rule Python loop
   (LinearAttn T=512 measured 1.31s — ~56 min for 30 linear layers total).
   The fix (later, speed overhaul): chunked delta rule like the base
   runner's linear_attn (CH=64, solve_triangular) — math-preserving,
   verified pattern already in anne_np/runner.py.
3. After 40 donor layers: `python3 -m anne.era` (24x40 compat matrix),
   router analysis, ablation selection, compression, dry-run, writer,
   4-level validation, benchmark vs base NLL 1.2369, then speed overhaul
   (much of it is already done — items 1-5 above), GUI report, HF replace.

## Standing constraints (unchanged)
Base = luvette/Qwen3.5-2B-MoE-A1.3B-abliterated (sha bb167bbb...);
donor = orcarouter/Qwen4-35B-A3B-abliterated; shared BPE; HF token
anne_repo/Hf.txt; delete old HF repo only after replacement verifies;
benchmark gate = base NLL 1.2369 (48 seqs); evaluator parity anne_np 1.1024
= torch 1.1024 (6-seq subset).

---

## Session 3 (reference)


1. **Donor forward (anne_np/donor_runner.py) — COMPLETE, REFERENCE-VERIFIED.**
   Every block parity-tested vs the HF torch reference
   (scripts/b2_parity_donor.py, scripts/b2b_parity_ple.py):
   - GatedResidual mixed/inj/hyper: 1e-6
   - LinearAttn: 5e-5. Two parity bugs found by testing, both fixed:
     (a) z-gate is SIGMOID (output_gate_type='sigmoid'), not silu;
     (b) delta-rule reference ORDER: decay S; kv_mem read with **k**;
     delta=(v-kv_mem)*beta; S += k⊗delta; output read with **q** AFTER
     update. q scaled 128^-0.5 after l2norm.
   - FullAttn + QSA-indexer equivalence (T<=2048): 4e-6
   - Router idx+weights: exact; fused expert slice: 1.5e-6
   - Shared expert: exact; MoE composition (on-demand slices): exact
   - ModelMixer: 1e-6; PLE full layer w/ real hash rows: 1e-6
   - anne/donor.py gained tensor_i64 + embed_rows (run-grouped rows);
     PLE row fetcher: scattered 256-byte rows, 8 keep-alive sessions
     (~110 unique rows for 10K tokens in ~10s).
   - MoE now fetches per-expert slices ON DEMAND (8MB peak vs 1GB);
     for the 64-seq capture most experts get hit anyway — see resume note.

2. **ERA subsystem (anne/era.py) — WRITTEN + SYNTHETIC-VALIDATED.**
   SVD-based ridge (no explicit inverse); fit_A_in (target MoE-input ->
   donor MoE-input); fit_A_out (donor output -> target residual h —
   residual-stream alignment, NOT imitation of replaced expert); procrustes;
   effective ranks; 5-level verdict. Synthetic: rotated-same-subspace 4e-5,
   rank-50 0.0, independent spaces 1.05 (correctly rejected).

3. **Capture (scripts/c1_capture.py).** 64 seqs / 9,938 tokens / 4 domains
   (16 each), seed 7; eval set (48, seed 1337) untouched. Per layer:
   X = MoE input, h = residual entering MoE, router logits; dumps
   Sxx/Sxh/means/per-domain selection counts/entropy/4096-token retained
   samples -> state/capture/{target,donor}/L{L}.npz. Target side ~45 s/layer.

## Resume point (next session, in order)

1. Check state/capture/target/L*.npz (24 files; script is idempotent —
   re-run `python3 scripts/c1_capture.py target` only if missing).
2. BEFORE the donor capture: give MoE a full_fetch mode (two large parallel
   range reads of the fused tensors per layer instead of per-expert serial
   8MB slices). Observed: serial slices ~3 MB/s vs 50.3 MB/s parallel
   (scripts/bench_net.sh) — the first speed-overhaul lever (~17x on
   streaming). With 64 seqs the router hits most experts, so slices degrade
   to serial-everything today.
3. Run `python3 scripts/c1_capture.py donor` (~15-30 min after the fix).
4. `python3 -m anne.era` -> 24x40 layer compat matrix + per-pair verdicts.
5. Router analysis from capture sel_counts; ablation selection; compression
   (activation-aware channel importance from X samples); dry-run; writer;
   4-level validation; benchmark vs base NLL 1.2369. Only after the model is
   verified working: speed overhaul (10x/30x analysis with 2-core floor
   proof + 6+-core scaling table), GUI compat report, tests, then delete the
   old HF repo and upload the verified replacement.

## Standing constraints (still valid)
Base = luvette/Qwen3.5-2B-MoE-A1.3B-abliterated (sha bb167bbb... verified);
donor = orcarouter/Qwen4-35B-A3B-abliterated; shared BPE; HF token
anne_repo/Hf.txt; delete old HF repo only after the replacement verifies;
benchmark gate = base NLL 1.2369 (48 seqs, fixed evaluator); evaluator
parity: anne_np 1.1024 = torch 1.1024 (6-seq subset).

---

## Older sessions (1-2) — reference


---

## 1. Verified ground truth established this session (do not re-derive)

### 1.1 The root cause of the broken uploaded model (confirmed)
The v0.2 pipeline that produced `VADAGIN/Qwen3.5-2B-MoE-A1.3B-abliterated-ANNE`
(1) copied raw unaligned donor expert weights (same hidden size 2048, *different
representation basis* — Qwen4 hyper-connected geometry vs Qwen3.5 plain residual),
(2) transplanted the donor's 24 routers over the target's, (3) replaced 100% of
target experts selected only by low routing frequency, (4) mapped layers by index
arithmetic `i*24/40`, (5) had documented writer corruption (off-by-one patches,
router rows zeroed/duplicated). Output NLL 9.46 (broken evaluator, see 1.2).
**The HF model is regressive garbage; it still stands (deletion is pending — the
replacement isn't ready, so deleting now would leave nothing at all).**

### 1.2 The evaluator bug (fixed + reference-verified)
`anne_np/runner.py` `linear_attn` was missing SiLU on the conv1d output before
the q/k/v split. HF reference applies SiLU (`causal_conv1d_fn(..., activation=
self.activation)`). This corrupted all 18 linear-attention layers and every NLL
the project ever computed (the "7.0273" and cached "2.0271" were both invalid).
Fixed this session; verified module-by-module vs HF reference (rel 1e-6, layers
0/1/3/10/23 of the base; probes in `scripts/a1_localize.py`, `scripts/a1_drill_attn.py`,
`scripts/a1_parity_stream.py`).

**Correct baselines (fixed evaluator):**
- Base 48-seq NLL (gsm8k+humaneval+arc eval set, seed 1337 slice [120:168]):
  **1.2369** (`logs/a1_base_eval2.log`)
- 6-seq parity: torch reference 1.1024 vs anne_np 1.1024 (exact)
- BF16→F16 weight rounding is NLL-neutral at 4 decimals
- Base weights sha256 `bb167bbb2ff4e180c64448f2b71d44fc4f0f8916de745d5e6f9cb01c931d3fa6`
  == HF LFS oid (verified after re-download; the 3.78GB file does NOT survive
  sandbox recycles — re-fetch with `bash scripts/dl_base.sh` if missing)

### 1.3 Tokenizer fact (kills the tokenizer-mismatch risk class)
Donor and base share the same BPE vocabulary (Qwen4 README: "Qwen4 uses the same
BPE vocabulary as the Qwen3.5 series"; both vocab 248320, hidden 2048). One
tokenization (base tokenizer.json) is valid input for BOTH models → exact
token-position pairing for ERA by construction. Test category §17.7 is N/A for
this pair but still needs a synthetic test.

### 1.4 Architecture facts
**Base/target** (luvette/Qwen3.5-2B-MoE-A1.3B-abliterated): 24 layers, hidden
2048, 32 experts/layer I=192 split tensors (experts.{e}.{gate,up,down}_proj),
top-12 normalized softmax router, shared expert I=32 + sigmoid gate, hybrid
18 linear-attention (GatedDeltaNet 16 v-heads=16 k-heads, conv 6144 with SiLU,
gated RMSNorm no +1) / 6 full-attention (8 q-heads with per-head 256-dim gate
on q_proj's second half, 2 kv-heads ×4 repeat, q/k RMSNorm (1+w), partial rope
64/256 pairs (j,j+32), sigmoid output gate pre-o_proj), tied embeddings,
`model.language_model.` prefix, BF16.

**Donor** (orcarouter/Qwen4-35B-A3B-abliterated): 40 layers, hidden 2048,
256 experts/layer I=512 FUSED (`mlp.experts.gate_up_proj` [256,1024,2048] +
`mlp.experts.down_proj` [256,2048,512], chunk(2)→gate|up), top-8 normalized
softmax router (norm_topk_prob default True), shared expert I=512 + sigmoid
gate, hyper-connections hc_count=4 (state [T,4,2048]; per-layer attn + mlp
GatedResidual: grouped RMSNorm(1+w) on 8192, lowrank 256 mixer, sigmoid up,
mean over 4 streams; inject = `2*sigmoid(block_inject/4)`; model-level mixer
use_combine=False at output), 30 linear-attention (32 v-heads, 16 k-heads —
repeat_interleave 2; conv_dim 8192 with SiLU; A_log/dt_bias [32]; gated norm
`w*x*silu(z)` NO +1 — weight init ones) / 10 full-attention (16 q-heads with
per-head gate, 2 kv-heads ×8 repeat, QSA indexer budget 2048 compress 4 — for
prefill T≤2048 it selects all complete groups, so causal full attention is
exact; assert T≤2048), PLE at layer 1 only, untied lm_head [248320,2048],
`model.language_model.` prefix, BF16. MTP layers exist (`mtp.*`) — ignore.

**PLE n-gram hash (fully reverse-engineered; constants from shard 33, I64):**
- `layer_multipliers = [23703573157769, 20109073645365, 8052911324071]` (m0,m1,m2)
- `head_vocab_sizes` (16 primes): [10000019, 10000079, 10000103, 10000121,
  10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247,
  10000253, 10000261, 10000271, 10000303, 10000339]
- `head_offsets`: [0, 10000019, 20000098, 30000201, 40000322, 50000461,
  60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912,
  130002173, 140002444, 150002747]
- heads 0-7 = bigrams (`m0*t[t] ^ m1*t[t-1]`), heads 8-15 = trigrams (also m2*t[t-2]);
  `_shift_right_ignore_eos`: positions before segment start (after EOS 248044)
  → EOS; row(head h) = `head_offsets[h] + (mixed mod head_vocab_sizes[h])`
- table = concat(shard_0..shard_127, dim 0) → [16,000,352+ per-shard sums ×
  128 dims]; row r lives in shard_k = r // 1250028 at in-shard row r % 1250028;
  row bytes = 256 (128 × BF16); rows needed are deterministic from token ids.
- PLE forward: emb (T,16,128)→flatten (T,2048); key_proj (8192,2048); value_proj
  (2048,2048); norm_key/norm_query grouped RMSNorm(1+w) on 8192; gate =
  `(key*query).sum/√2048` → `abs.clamp_min(1e-6).sqrt()*sign` → sigmoid × value
  → per-stream; norm_conv grouped; depthwise conv1d kernel 4 dilation 3
  (short_conv_state_len 9) with SiLU; output = gated + conv(gated_normed).

### 1.5 Network / environment facts
- 6 parallel HTTP-range streams to HF: **50.3 MB/s** sustained (`logs/bench_net.log`)
- **HF does NOT support multi-range requests** (416) — PLE rows must be fetched
  as individual 256-byte range requests, 8 keep-alive sessions, ~110K unique
  rows for an 8K-token capture ≈ minutes. `DonorStreamer` needs a
  `fetch_rows(shard, row_list)` helper added.
- Box: 4GB RAM (2.8GB available), 2 cores, disk 9.9G with 2.5G free at session
  end. torch 2.15 cpu + transformers 5.27.1 + pyarrow installed. Full-model
  torch load OOMs — use layer-streamed modules (pattern in
  `scripts/a1_parity_stream.py`).
- Base+donor capture per layer fits RAM: donor layer ≈ 1.5GB weights (fused
  experts 256×512), streamed layer-batched; all seqs run through one layer at
  a time (pattern already proven by run3's 14.5GB stream and profiler).

### 1.6 Design decisions already made (keep unless disproved)
1. **ERA is per-layer-pair, not per-expert**: all experts in a layer share the
   MoE input space and write into the same residual stream. A_in/A_out learned
   once per (target layer L, donor layer D) pair from sufficient statistics
   (2048×2048 covariances + retained samples). d_T=d_D=2048 → A_in/A_out fold
   exactly into the three expert weight matrices (W'@A_in etc.) → output
   checkpoint loads in the STOCK runtime. No variable-width machinery needed
   this pair (donor I=512 → target I=192 via activation-aware channel
   selection at transplant time). Document as a decision.
2. **Target router untouched** (spec §6): measured, never modified.
3. **Capture set**: 64 seqs, 4 domains × 16 (gsm8k, humaneval, arc,
  wikitext — wikitext added this session, `datasets/wikitext_ids.npy` 1398
  seqs available), same token ids both models, ≤512 tokens each. Held-out
  eval stays the 48-seq slice.
4. Calibration/held-out separation preserved (spec §4.1).

## 2. What is DONE (implemented and tested)
- §19.1 audit → `docs/AUDIT.md` (complete: behavior, confirmed defects,
  potential modes, files-to-change, missing tests, sequence).
- Evaluator repair + reference parity (1.2 above) — the foundation for every
  future "it works" claim.
- Base NLL baseline 1.2369 (48 seqs) + weights sha verification.
- wikitext domain added; datasets rebuilt for capture use.
- Donor full config + all PLE hash constants recovered (1.4).
- Network characterization (1.5).
- Wizard steps 1-4/9 already real; `anne/audit.py` inventory fix (split/fused/
  multimodal-prefix) from earlier session stands.

## 3. What is NOT done (in order; pick up here)
1. **`anne_np/donor_runner.py`** — streaming numpy donor forward. Write it from
   the reference math (all in `refs/modeling_qwen4_exp.py`, shapes in §1.4
   above; layer-batched via DonorStreamer; PLE row fetch via hash; QSA
   equivalence assert T≤2048). Then parity-check vs HF reference the same way
   as the base (layer-streamed torch modules — reuse
   `scripts/a1_parity_stream.py` pattern with qwen4_exp classes, untied head).
2. **Capture runs** (Phase C): target states from local base; donor states
   streamed; record per-layer: MoE input X (pre-expert, post-norm), residual
   stream h (post-attn add), router logits, expert-selection masks, per-expert
   contributions for the shared-expert+topk semantics; sufficient statistics
   XᵀX, XᵀY + 8K retained paired samples per layer pair.
3. **ERA subsystem `anne/era.py`** (§4): ridge (SVD/QR solvers, no explicit
   inverse), Procrustes, SVD low-rank, CCA analysis; 5-level verdicts; compare
   methods by held-out error; λ recorded; ill-conditioning detection.
4. **Layer compatibility matrix `anne/layers.py`** (§5): 24×40 C[i,j] from
   hidden-state geometry (covariance similarity, effective rank, alignment
   stability), evidence-based mapping, store with evidence in manifest.
5. **Router analysis `anne/router_compat.py`** (§6): target router selection
   frequencies by domain, routing entropy, where transplanted experts would
   actually fire; verify donor experts are reachable through the target router.
6. **Ablation selection `anne/ablation.py`** (§9, §12): causal ablation of
   candidate target experts (zero-weight, measure ΔNLL per domain), reversible;
   select slots by measured damage + redundancy, NOT frequency alone.
7. **Compression `anne/compress.py`** (§8): activation-aware channel importance
   `‖W_d[:,j]‖₂ × E|silu(g_j x)⊙(u_j x)|` from captured activations, then
   validate retention on held-out NLL per domain.
8. **Manifest `anne/manifest.py`** (§10) + **dry-run `anne/dryrun.py`** (§13)
   + **writer `anne/writer.py`** (§14): atomic tmp+rename, only touched
   tensors patched, original preserved, provenance chain recorded.
9. **Evaluation `anne/evaluate.py`** (§11): 4-level validation battery;
   regression gate vs base 1.2369.
10. **GUI** (§15): compatibility report page with evidence inspection; remove
    the fake-method strings (lines ~743-744, 855-865 cosmetic steps).
11. **Tests `tests/`** (§17): 17 categories, synthetic + real integration.
12. **Then** the real run, verify (fix until non-regressing), delete old HF
    repo, upload, record video, push GitHub, zip to download/.

## 4. Key file map
- `docs/AUDIT.md` — the §3 audit report (deliverable #1 of spec §20)
- `scripts/a1_parity_stream.py` — layer-streamed torch reference pattern
- `scripts/a1_localize.py`, `scripts/a1_drill_attn.py` — block-level parity probes
- `scripts/bench_net.sh` — network benchmark
- `scripts/dl_base.sh` — base re-download (resume-capable)
- `logs/a1_base_eval2.log` — the 1.2369 baseline evidence
- `donor_index.json` — donor weight_map (all 1466 tensors)
- `state/donor_hdrs/` — cached shard headers
- `datasets/` — gsm8k/humaneval/arc jsonl + eval_seqs.npy (48, held out) +
  wikitext (new)
- Evidence of v0.2 failure: `logs/eval_all.log`, `probe.log`, `freqcheck.log`,
  `state/run3_state.json`

## 5. Watch out
- 3.78GB base weights vanish on sandbox recycle — re-run `scripts/dl_base.sh`
  and re-verify sha before any run.
- Full torch model load OOMs (4GB box) — always layer-stream.
- `anne/extractor.py` `bytes_size` counts wrong dtype size (unfixed, cosmetic).
- HF token at `/home/z/my-project/anne_repo/Hf.txt` (37 bytes). HF namespace:
  VADAGIN. Old repo to delete only AFTER the replacement is verified:
  `VADAGIN/Qwen3.5-2B-MoE-A1.3B-abliterated-ANNE`.
- Generation smoke (3 prompts × 12 greedy tokens) was launched at session end;
  check `logs/a1_base_eval2.log` tail — if it didn't finish, re-run
  `python3 anne_np/runner.py gen basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated`.
