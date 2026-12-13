"""Forensics: what content sits at the suspect ranges of the output file?

For each suspect range R in OUT, test:
  A) does out[R] equal the FP16-converted BASE content of some OTHER tensor T?
     (pure stream-shift signature)
  B) does out[R] equal out[other tensor ranges]? (patch written at wrong range)
Print the file order of a layer so we can see adjacency.
"""
import sys, json, struct
sys.path.insert(0, '/home/z/my-project/anne_github')
from pathlib import Path
import numpy as np

BASE = Path('/home/z/my-project/anne_github/basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated')
OUT = Path('/home/z/my-project/anne_github/output/Qwen3.5-2B-MoE-A1.3B-abliterated-ANNE')

def load(p):
    with open(p, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        hdr = json.loads(f.read(n))
    ds = 8 + n
    mm = np.memmap(p, dtype=np.uint8, mode='r')
    return hdr, ds, mm

bh, bds, bmm = load(BASE / 'model.safetensors')
oh, ods, omm = load(OUT / 'model.safetensors')

def rng(h, ds, k):
    s, e = h[k]['data_offsets']
    return ds + s, ds + e

def u16(h, ds, mm, k):
    a, b = rng(h, ds, k)
    return np.frombuffer(mm[a:b], dtype=np.uint16)

# ---- 1. file order of layer 0 and layer 5 (by offset) ----
for L in (0, 5):
    ks = [k for k in oh if f'.layers.{L}.' in k]
    ks.sort(key=lambda k: oh[k]['data_offsets'][0])
    print(f'=== layer {L} file order ===')
    for k in ks:
        s, e = oh[k]['data_offsets']
        print(f'  @{s:10d} len {e-s:8d}  {k.split("layers."+str(L)+".")[-1]}  {oh[k]["shape"]}')

# ---- 2. byte-match suspects against every tensor ----
def out_bytes(k):
    a, b = rng(oh, ods, k)
    return bytes(omm[a:b])

def base_f16_bytes(k):
    a, b = rng(bh, bds, k)
    raw = np.frombuffer(bmm[a:b], dtype=np.uint16)
    if bh[k]['dtype'] == 'BF16':
        f32 = (raw.astype(np.uint32) << 16).view(np.float32)
        return f32.astype(np.float16).tobytes()
    return raw.view(np.float16).tobytes()  # already F16 base? then pass through

suspects = [
    'model.language_model.layers.0.post_attention_layernorm.weight',
    'model.language_model.layers.0.mlp.shared_expert.gate_proj.weight',
    'model.language_model.layers.0.mlp.shared_expert.up_proj.weight',
    'model.language_model.layers.0.mlp.shared_expert.down_proj.weight',
    'model.language_model.layers.0.mlp.shared_expert_gate.weight',
    'model.language_model.layers.5.post_attention_layernorm.weight',
    'model.language_model.layers.23.mlp.shared_expert.gate_proj.weight',
]
all_keys = [k for k in oh.keys() if k != '__metadata__']
for s in suspects:
    ob = out_bytes(s)
    a, b = rng(oh, ods, s)
    print(f'\n--- suspect {s.split("layers.")[-1]} range [{a-ods}:{b-ods}] len {len(ob)}')
    # A) match against converted base tensors
    hits = []
    for k in all_keys:
        if k == s:
            continue
        n = rng(bh, bds, k)[1] - rng(bh, bds, k)[0]
        if n != len(ob):
            continue
        if base_f16_bytes(k) == ob:
            hits.append(('CONVERTED-BASE', k))
    # B) match against other output tensors (same size)
    for k in all_keys:
        if k == s:
            continue
        if rng(oh, ods, k)[1] - rng(oh, ods, k)[0] != len(ob):
            continue
        if out_bytes(k) == ob:
            hits.append(('OUT-DUPLICATE', k))
    for kind, k in hits:
        print(f'  MATCH {kind}: {k}')
    if not hits:
        print('  no full-tensor match; first 12 f16 values:',
              np.frombuffer(ob[:24], dtype=np.float16)[:12])
