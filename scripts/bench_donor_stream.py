#!/usr/bin/env python3
"""Parallel byte-range throughput benchmark against the new donor (Phase A).

Validates the DonorStreamer end-to-end on nokeepai/Qwen4-35B-A3B-Unbound:
shard header parsing, expert-slice parallel fetch, ordinary tensor fetch,
BF16 widening, and aggregate throughput. Zero full-shard downloads.
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/z/my-project/ANNE')
from anne.donor import DonorStreamer
from anne_np.donor_runner import MoE

ROOT = Path('/home/z/my-project/ANNE')
GU = 'model.language_model.layers.20.mlp.experts.gate_up_proj'
DN = 'model.language_model.layers.20.mlp.experts.down_proj'

s = DonorStreamer('nokeepai/Qwen4-35B-A3B-Unbound', ROOT / 'donor_index.json',
                  cache_dir=ROOT / 'state/donor_hdrs')
print('donor streamer ready:', s.describe())

t0 = time.time()
s.shard_header(s.weight_map[GU])
print(f"header fetch (gate_up shard): {time.time()-t0:.1f}s")
t0 = time.time()
s.shard_header(s.weight_map[DN])
print(f"header fetch (down shard):    {time.time()-t0:.1f}s")

moe = MoE(s, 20)          # fetches router (1MB) + shared expert (~5.3MB)
print(f"MoE ordinary tensors fetched: {s.bytes_read/1e6:.0f} MB cumulative")

# exact-dtype single expert slice (what candidate retention stores)
t0 = time.time()
raw = s.tensor_slice_bytes(GU, 0)
print(f"tensor_slice_bytes(E0): {len(raw)} bytes in {time.time()-t0:.1f}s "
      f"(expected {1024*2048*2})")

# windowed parallel fetch of 24 experts — the capture-pass pattern
b0, r0 = s.bytes_read, s.requests_made
t0 = time.time()
bufs = moe._fetch_selected(list(range(24)), workers=12)
dt = time.time() - t0
mb = (s.bytes_read - b0) / 1e6
print(f"24-expert parallel window: {mb:.0f} MB in {dt:.1f}s "
      f"= {mb/dt:.1f} MB/s aggregate ({s.requests_made - r0} range requests)")

# decode one fetched expert and sanity-check numerics
w = moe._bf16_to_f32(bufs[('gu', 0)], 1024, 2048)
d = moe._bf16_to_f32(bufs[('dn', 0)], 2048, 512)
print(f"expert 0 gate_up {w.shape} finite={bool(np.isfinite(w).all())} "
      f"mean|w|={float(np.abs(w).mean()):.5f}")
print(f"expert 0 down    {d.shape} finite={bool(np.isfinite(d).all())} "
      f"mean|w|={float(np.abs(d).mean()):.5f}")

# ordinary attention tensor via chunked tensor_bytes (32MB chunks, 6 workers)
t0 = time.time()
qkv = s.tensor_f32('model.language_model.layers.20.linear_attn.in_proj_qkv.weight')
dt = time.time() - t0
print(f"in_proj_qkv fetch+widen: {dt:.1f}s -> {qkv.shape} "
      f"finite={bool(np.isfinite(qkv).all())}")

print('final:', s.describe())
print(f"peak RSS check: see container RAM; expert window bytes held: "
      f"{sum(len(v) for v in bufs.values())/1e6:.0f} MB")
