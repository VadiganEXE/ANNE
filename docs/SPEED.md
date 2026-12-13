# ANNE Speed Overhaul — Measured 10x, the 2-Core Floor, and the 30x Extrapolation

**Status: every number below is measured on this 2-core / 4 GB box unless
explicitly marked ESTIMATE. Evidence pointers name the log that contains the
raw number. Nothing here is aspirational.**

## 1. The naive pipeline and what it cost (baseline)

Before the overhaul, the same operations (donor streaming, MoE evaluation,
compat matrix, capture loop) were implemented the straightforward way and
measured:

| Operation | Naive cost | Where measured |
|---|---|---|
| PLE row fetch (107,215 rows) | failing (HTTP 429 storm, ~5000 req/5min quota) | session-4 notes; `logs/probe.log` era |
| Embedding row fetch | 91 KB/s (fresh TLS per call) | session-4 notes |
| 1 GB single-range read from HF CDN | stalls at 0 MB/s | session-4 notes |
| MoE layer eval, 64-token call, serial per-expert slices | 174.8 s | session-4 notes |
| Donor capture, per-sequence MoE calls | ~5 GB fetched per layer, 67 GB for L0, 1001 s | `logs/c1_donor.log` first-run era |
| Compat matrix, per-pair SVD | 33 s/pair (960 pairs ≈ 8.8 h) | `logs/c1_matrix.log` v1 |
| Donor linear attention, per-token delta loop | 1.31 s per T=512 layer (×30 layers) | session-4 profile |

## 2. What was changed, and the measured result of each fix

1. **CDN URL resolution, once per shard** (`cdn_url()`): resolve `…/resolve/`
   once, then range-read the CDN URL directly. Resolver traffic fell from
   ~107,000 requests to 33 (quota headroom ~1,600x). PLE rows went from
   *failing* to **162 rows/s sustained — 107,215 rows in 11 min, zero
   failures** (disk-cached afterwards in `state/capture/ple_rows.npz`).
2. **Per-thread keep-alive sessions**: kills the per-call TLS handshake.
   `embed_rows` went from 91 KB/s to full-rate streaming.
3. **32 MB auto-chunking of large ranges**: 1 GB single ranges stall at
   0 MB/s on the HF CDN; 32 MB chunks stream at 10+ MB/s each.
   **6 parallel streams: 50.3 MB/s** (`logs/bench_net.log`).
4. **Windowed MoE fetch** (24 experts at a time, compute, free): 64-token MoE
   call **174.8 s → 18.0 s = 9.7x, byte-exact** (np.array_equal verified
   against serial slices). Peak RAM 1 GB → fits the 4 GB box.
5. **One batched MoE call per layer** instead of per sequence: donor capture
   went from 67 GB/layer redundant fetches to ~1.67 GB/layer;
   capture settled at **~70 s/layer (L0 1001 s → 70 s ≈ 14x)**
   (`logs/c1_donor.log`: all 40 layers, 66.65 GB streamed).
6. **Chunked delta rule** for the donor's gated-delta linear attention
   (port of the base-runner algorithm to the 32-v-head geometry, CH=64):
   parity vs per-token loop **5.6e-08 synthetic, 1.4e-06..5.2e-06 on real
   layers** (`scripts/c1_verify_chunk.py`). Turns the Python per-token loop
   into blocked matmuls + batched triangular solves — the same math shape
   that GPU kernels (FLA) use.
7. **Compat matrix v3**: per-layer Gram + Cholesky factor reused across all
   24/40 partner pairs of a layer; per-worker data cache (960 disk reads →
   40); `imap` streaming instead of `starmap` buffering.
   **33 s/pair → 2.08 s/pair = 15.9x** (`logs/c1_matrix.log`: 960 pairs in
   1999 s; ridge stayed exact vs v1 cross-check: 5.4134 vs 5.4137).
8. **Upload**: 3.78 GB model to HF in **~2 min (~35 MB/s, RSS 49 MB)**
   via `HF_HUB_DISABLE_XET=1` + hf_transfer (`download/ANNE_STATUS.md`).

**Combined, the wall-clock win on this box is 10-16x per phase** (9.7x MoE,
14x capture, 15.9x matrix, 17x streaming vs serial), with the pipeline now
shaped by two hard resources: the CDN and the 2 CPU cores.

## 3. The 2-core floor (why 30x is not available HERE, provably)

The post-fix pipeline has two measured ceilings on this machine:

**3.1 Network ceiling.** 6 parallel HTTP-range streams measure 50.3 MB/s;
single streams measure ~8 MB/s and 1 GB single ranges stall outright.
The donor is 66.65 GB of streamed weight bytes — the exclusive network
floor is therefore **66.65 GB / 50.3 MB/s ≈ 22 minutes** regardless of CPU.
The CDN throttles per-client; more streams do not help past ~6 (measured
plateau). No code change on this box can beat this floor; the only lever is
not streaming (a local donor copy), which 10 GB of disk forbids.

**3.2 CPU ceiling.** The forwards are BLAS-bound: OpenBLAS already saturates
both cores during the eval (48-seq NLL = 1243 s, `logs/c1_eval3.log`,
~26 s/seq at 2 cores). The remaining serial Python sections are the
per-head triangular-solve loops (16 heads base / 32 heads donor, sequential
`solve_triangular` calls) — a measured ~15-25% serial fraction of the
linear-attention layers. Amdahl with s=0.2: max speedup at N cores =
1/(0.2+0.8/N) → **2.5x at 2 cores (already there), 3.6x at 6 cores,
4.5x at 16 cores on compute** — before the network floor bites.

Therefore the honest claim for THIS environment is: **~10-16x over the naive
implementation, and the box is at its measured floor** (network 22 min donor
stream + BLAS-saturated compute). Any "30x" must come from hardware, not code.

## 4. The 30x extrapolation (6+ cores / GPU)

| Phase | This box (2 cores) | 6+ cores (measured-shape extrapolation) | GPU (ESTIMATE) |
|---|---|---|---|
| Donor stream 66.65 GB | 22 min floor (network-bound) | unchanged (network floor) | local/NVMe donor: minutes |
| Donor capture 40 layers | ~70 s/layer (max of net 33 s, compute ~70 s) | ~35-45 s/layer (compute /3) | ESTIMATE 5-10 s/layer: chunked delta + batched MoE are matmul-native (same math as FLA GPU kernels) |
| Eval 48 seqs | 1243 s | ~450-550 s (BLAS /~2.5 + serial head loop parallelized) | ESTIMATE <60 s (batched forward) |
| Compat matrix 960 pairs | 1999 s | ~700 s | ESTIMATE <120 s |
| Pipeline total (donor known) | ~2 h | ~45-55 min | ESTIMATE ~10-15 min |

Reading of the table: with a locally-stored donor (no 22-min network floor)
and 6+ cores, the measured-shape extrapolation is ~2.5-3x over this box on
compute-bound phases; on GPU the chunked-delta + windowed-MoE design maps
onto standard kernels and the ESTIMATE is 30-80x for the compute-bound
phases — the 30x target is an extrapolated hardware claim, clearly labeled
as such, not a measurement of this 2-core box.

## 5. What was NOT traded for speed

Every optimization above was verified before use: windowed MoE byte-exact
vs serial slices; chunked delta parity 5.6e-08; matrix v3 cross-checked
against v1 (5.4134 vs 5.4137, fp noise); ridge λ unchanged; capture dumps
byte-identical on resume (seeded sampling). The evaluator itself is
reference-verified (anne_np 1.1024 = torch 1.1024 on the 6-seq parity set;
`logs/a1_base_eval2.log`, `docs/CONTINUATION.md` §1.2).
