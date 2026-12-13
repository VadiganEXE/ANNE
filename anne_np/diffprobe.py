"""Direct numeric probe: what transformation maps base->output for
non-transplant tensors? Print raw u16 + f32 for a few tensors.
"""
import sys

import numpy as np

sys.path.insert(0, '.')
from anne_np.stfile import STFile

BASE = './basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated/model.safetensors'
OUT = '/tmp/my-project/anne_repo/output/Qwen3.5-2B-MoE-A1.3B-abliterated-ANNE/model.safetensors'

bf, of = STFile(BASE), STFile(OUT)


def _slabs(f, k, n=4096, rows=None):
    """Yield (r0, r1, raw_u16_band, f32_band) slabs; never full tensor."""
    m = f.meta(k)
    rows_total = m['shape'][0]
    row_n = int(np.prod(m['shape'][1:])) if len(m['shape']) > 1 else 1
    per_row = row_n * 2
    base_off = m['data_offsets'][0] + f.data_start
    step = max(1, min(rows_total, 16 * 1024 * 1024 // max(per_row, 1)))
    for r0 in range(0, rows_total, step):
        r1 = min(r0 + step, rows_total)
        buf = f.mm[base_off + r0 * per_row: base_off + r1 * per_row]
        raw = np.frombuffer(buf, dtype=np.uint16).reshape(r1 - r0, row_n)
        if m['dtype'] == 'BF16':
            f32b = (raw.astype(np.uint32) << 16).view(np.float32).astype(np.float16).astype(np.float32)
        else:
            f32b = raw.view(np.float16).astype(np.float32)
        yield r0, r1, raw, f32b


def show(k, n=8, row=0):
    bm, om = bf.meta(k), of.meta(k)
    print(f"--- {k}  base {bm['dtype']} {bm['shape']} -> out {om['dtype']}")
    # first band only, row 0
    r0, r1, braw, bf32b = next(_slabs(bf, k))
    _, _, oraw, of32b = next(_slabs(of, k))
    print("base u16 [r0,:n]:", braw[row, :n].tolist())
    print("out  u16 [r0,:n]:", oraw[row, :n].tolist())
    print("base f32[r0,:n] :", np.array2string(bf32b[row, :n], precision=5))
    print("out  f32[r0,:n] :", np.array2string(of32b[row, :n], precision=5))
    d = np.abs(bf32b[row] - of32b[row])
    print(f"row{row} max|d|={d.max():.6g}", f"argmax={int(d.argmax())}" if d.size else "")


show('model.language_model.layers.0.input_layernorm.weight')
show('model.language_model.layers.0.linear_attn.A_log')
show('model.language_model.layers.0.mlp.shared_expert.gate_proj.weight')
show('model.language_model.layers.3.self_attn.q_proj.weight', row=0)
show('model.language_model.embed_tokens.weight', row=0)

# embed row-wise diff stats over all rows (streamed, first band only stats over full tensor)
k = 'model.language_model.embed_tokens.weight'
brow = bf.meta(k)['shape'][0]
print("--- embed_tokens streamed diff ---")
mx = 0.0
argmx = None
for (r0, r1, braw, bf32b), (_, _, oraw, of32b) in zip(_slabs(bf, k), _slabs(of, k)):
    d = np.abs(bf32b - of32b)
    j = int(d.argmax())
    if d.max() > mx:
        mx = float(d.max())
        argmx = (r0 + j // bf.meta(k)['shape'][1], j % bf.meta(k)['shape'][1])
    if r0 == 0:
        print(f"  first band: base u16[0,:4]={braw[0,:4].tolist()} out u16[0,:4]={oraw[0,:4].tolist()}")
        print(f"              base f32[0,:4]={bf32b[0,:4]} out f32[0,:4]={of32b[0,:4]}")
print(f"embed max|d|={mx:.6g} at {argmx}")

# byte-identity scan: fraction of rows where base band bytes == out band bytes
k = 'model.language_model.layers.0.input_layernorm.weight'
print("--- input_layernorm u16 relation ---")
k0 = k
b_all = np.concatenate([s[2].ravel() for s in _slabs(bf, k0)][:1])
o_all = np.concatenate([s[2].ravel() for s in _slabs(of, k0)][:1])
print("len base:", len(b_all), "len out:", len(o_all))
print("verbatim equal?", np.array_equal(b_all, o_all))
w = (b_all.astype(np.uint32) << 16).view(np.float32).astype(np.float16).astype(np.float32)
v = o_all.view(np.float16).astype(np.float32)
print("f16(base_bf16)==out_f16?", np.array_equal(w, v))
diff_pos = np.nonzero(b_all != o_all)[0]
print("u16 differ at:", diff_pos[:12].tolist(), f"({len(diff_pos)} of {len(b_all)})")
for i in diff_pos[:6]:
    print(f"  idx {i}: base u16=0x{int(b_all[i]):04x} f32={w[i]:.6g} | out u16=0x{int(o_all[i]):04x} f32={v[i]:.6g}")
