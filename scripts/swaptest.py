"""Test the range-swap hypothesis: router patch content vs shared_expert ranges.

Checks, for layer 0 and 5:
  1. out[mlp.gate]            == converted_base[mlp.shared_expert.gate_proj]?  (zeros)
  2. out[mlp.gate]            == out[mlp.shared_expert.gate_proj]?
  3. out[shared_expert.gate]  == converted_base[mlp.gate]?
  4. out[post_attention_ln]   == out[mlp.gate][some row]?  (broadcast check)
  5. all-zero classification of every small tensor around the router range.
Also print out[mlp.gate] first row values for magnitude comparison.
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
    hdr.pop('__metadata__', None)
    ds = 8 + n
    mm = np.memmap(p, dtype=np.uint8, mode='r')
    return hdr, ds, mm

bh, bds, bmm = load(BASE / 'model.safetensors')
oh, ods, omm = load(OUT / 'model.safetensors')

def out_f16(k):
    a, b = oh[k]['data_offsets']
    return np.frombuffer(omm[a:b], dtype=np.uint16).view(np.float16).astype(np.float32).reshape(oh[k]['shape'])

def base_f16(k):
    a, b = bh[k]['data_offsets']
    raw = np.frombuffer(bmm[a:b], dtype=np.uint16)
    if bh[k]['dtype'] == 'BF16':
        return (raw.astype(np.uint32) << 16).view(np.float32).astype(np.float16).astype(np.float32).reshape(bh[k]['shape'])
    return raw.view(np.float16).astype(np.float32).reshape(bh[k]['shape'])

for L in (0, 5):
    P = f'model.language_model.layers.{L}.'
    gate = P + 'mlp.gate.weight'
    seg = P + 'mlp.shared_expert.gate_proj.weight'
    pal = P + 'post_attention_layernorm.weight'
    segate = P + 'mlp.shared_expert_gate.weight'
    og, obg, opal, oseg = out_f16(gate), out_f16(seg), out_f16(pal), out_f16(segate)
    bbg = base_f16(gate)
    print(f'=== layer {L} ===')
    print('out[mlp.gate] row0[:8] :', np.array2string(og[0,:8], precision=4), ' zero-rows:', int((np.abs(og).max(axis=1)==0).sum()), '/32')
    print('out[shared_exp.gate] row0[:8]:', np.array2string(obg[0,:8], precision=4))
    print('1. out[gate]==conv_base[shared.gate] (zeros)?', np.array_equal(og, base_f16(seg)))
    print('2. out[gate]==out[shared.gate]?', np.array_equal(og, obg))
    print('3. out[shared.gate]==conv_base[gate]?', np.array_equal(obg, bbg))
    # 4: is post_attention a row of the out router?
    row_match = [r for r in range(32) if np.array_equal(og[r], opal)]
    print('4. out[post_attn_ln] == some out[gate] row?', row_match, '| out[post_attn] all-zero:', bool((opal==0).all()), '| out[shared_gate] all-zero:', bool((oseg==0).all()))
    # 5: conv_base[post_attn] for reference
    print('   conv_base[post_attn][:6]:', np.array2string(base_f16(pal)[:6], precision=4))
    # does out[post_attn] match a row of out[shared.gate]?
    rm2 = [r for r in range(32) if np.array_equal(obg[r], opal)]
    print('   out[post_attn] == row of out[shared.gate]?', rm2)
