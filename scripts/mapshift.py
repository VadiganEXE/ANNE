"""Map the exact off-by-one: for every patched range, which pattern lands there?

Out[experts.E.proj] = pat(L, si') for which si'?  Fit: out range of tensor t
contains pattern of tensor t+1 (next in generation order) vs t-1.
"""
import sys, json, struct
sys.path.insert(0, '/home/z/my-project/anne_github')
from pathlib import Path
import numpy as np

OUTROOT = Path('/home/z/my-project/anne_repo/output')
OUT = OUTROOT / "Qwen3.5-2B-MoE-A1.3B-abliterated-ANNE" / "model.safetensors"

with open(OUT, 'rb') as f:
    n = struct.unpack('<Q', f.read(8))[0]
    oh = json.loads(f.read(n)); oh.pop('__metadata__', None)
ods = 8 + n
omm = np.memmap(OUT, dtype=np.uint8, mode='r')

def out_f16(k):
    a, b = oh[k]['data_offsets']
    return np.frombuffer(omm[ods+a:ods+b], dtype=np.uint16).view(np.float16).astype(np.float32).reshape(oh[k]['shape'])

# pattern value of tensor (L, si, proj) as generated:
def pat(L, si, proj):
    return 512 + L*8 + si*1 + (0 if proj=='gate' else 1 if proj=='up' else 2)

L = 0
print("=== layer 0 experts: which pattern is where? ===")
for si in range(6):
    for proj in ('down', 'gate', 'up'):
        k = f'model.language_model.layers.{L}.mlp.experts.{si}.{proj}_proj.weight'
        v = out_f16(k).ravel()
        u = float(v[0])
        # which (si', proj') has pattern u?
        found = None
        for spi in range(32):
            for spr in ('gate','up','down'):
                if pat(L, spi, spr) == u:
                    found = (spi, spr); break
            if found: break
        uniform = bool((v == u).all())
        print(f"range experts.{si}.{proj}: value {u:.0f} = pattern of {found}  uniform={uniform}")
# router of layer 0: rows?
k = f'model.language_model.layers.{L}.mlp.gate.weight'
rv = out_f16(k)
print('router row values:', [float(rv[r,0]) for r in range(4)], '(pat_router: 1500+si)')
# uniform check across all 32 rows
print('router uniform rows:', [bool((rv[r]==rv[r,0]).all()) for r in range(32)][:8])
# is router row si == pat_router(L, si)?
print('router row si pattern match:', [bool((rv[si]==1500+si).all()) for si in range(4)])
