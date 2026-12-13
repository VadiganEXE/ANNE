"""Empirical probe of my numpy forward on the BASE model (no torch needed).

Tests:
 1. CAUSALITY: forward(ids[:t]) must equal forward(ids) at position t-1 for all t.
    Catches off-by-one conv indexing, RoPE/attention mask leaks, delta-rule
    chunk-boundary errors.
 2. NORM TRAJECTORY: per-layer mean||h|| (residual stream) vs the ORIGINAL
    profile's mean_norm per layer -> localizes first divergent subsystem.
 3. LAST-TOKEN LOGITS: top-5 next-token probs + NLL of the actual next token.
"""
import json
import sys

import numpy as np

sys.path.insert(0, '/home/z/my-project/anne_repo')
from anne_np.runner import Runner, rmsnorm, P, silu

BASE = '/home/z/my-project/anne_repo/basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated'
r = Runner(BASE)
tp = json.load(open('/home/z/my-project/anne_repo/cache/20261210-043038-68ca/target_profile.json'))

seqs = np.load('/home/z/my-project/anne_repo/datasets/eval_seqs.npy', allow_pickle=True)
ids = np.asarray(seqs[0])          # 219 tokens, gsm8k-style
print(f"probe seq len {len(ids)}")


def forward_traced(ids):
    """Forward returning h and per-layer stats."""
    stats = []
    h = r.embed_rows(ids)
    stats.append(('embed', float(np.linalg.norm(h, axis=1).mean()), float(np.abs(h).max())))
    for L in range(24):
        cos, sin = r.rope_tables(len(ids))
        hn = rmsnorm(h, r.w(P + f'layers.{L}.input_layernorm.weight'))
        if L in r.linear_layers:
            a = r.linear_attn(hn, L)
        else:
            a = r.full_attn(hn, L, cos, sin)
        h = h + a
        hn2 = rmsnorm(h, r.w(P + f'layers.{L}.post_attention_layernorm.weight'))
        m = r.moe(hn2, L)
        h = h + m
        stats.append((f'L{L}', float(np.linalg.norm(h, axis=1).mean()), float(np.abs(h).max())))
    hf = r.final_norm(h)
    return h, hf, stats


h, hf, stats = forward_traced(ids)

print('\n=== per-layer mean||h|| (mine) vs original profile mean_norm ===')
for L in range(24):
    mine = stats[L + 1][1]
    orig_raw = tp['layers'][str(L)].get('mean_norm')
    orig = float(np.mean(orig_raw)) if isinstance(orig_raw, (list, np.ndarray)) and len(orig_raw) else (float(orig_raw) if orig_raw else None)
    ratio = (mine / orig) if orig else float('nan')
    print(f'layer {L:2d}: mine {mine:8.2f}  orig {orig:8.2f}  ratio {ratio:6.3f}  max|h| {stats[L+1][2]:8.2f}')

# attention-only and moe contributions per layer (how much each block moves h)
print('\n=== causality test ===')
bad = 0
for t in (8, 33, 64, 65, 100, 150, 219):
    if t > len(ids):
        continue
    hp, _, _ = forward_traced(ids[:t])
    ref = h[t - 1]           # h AFTER all 24 layers at position t-1 (residual, pre final norm)
    d = float(np.abs(hp[-1] - ref).max()) / (float(np.abs(ref).max()) + 1e-9)
    flag = ' <-- NON-CAUSAL' if d > 1e-3 else ''
    print(f'prefix t={t:3d}: rel diff at t-1 = {d:8.6f}{flag}')
    if d > 1e-3:
        bad += 1

print('\n=== last-token logits ===')
hh = hf[-1:]
nxt = r.argmax_vocab(hh)
logits_sorted = []
# top-5 via blockwise argmax trick: compute full logZ style scan for top5
# simple: gather all vocab scores in blocks, keep top5
best = []
for v0 in range(0, 248320, 32768):
    v1 = min(v0 + 32768, 248320)
    W = r._embed_rows_raw(v0, v1)
    Z = hh @ W.T
    idx = np.argsort(-Z[0])[:5]
    for j in idx:
        best.append((float(Z[0, j]), int(v0 + j)))
    del Z, W
best.sort(reverse=True)
print('top-5 next tokens:', best[:5])
lp = r.logZ_targets(hf[:-1], np.asarray(ids[1:], np.int64))
print(f'seq NLL = {lp.mean():.4f} (first 8 positions: {np.round(lp[:8], 3)})')
print(f'position NLL min/max = {lp.min():.3f}/{lp.max():.3f}')
print('causality failures:', bad)
