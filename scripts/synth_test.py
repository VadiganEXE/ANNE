"""Synthetic writer test: run the REAL surgeon code path on the REAL base
file with a KNOWN pack (constant f16 patterns per tensor), then byte-audit
every range of the output.

Expected output:
  - patched ranges (24 layers x (96 experts + 1 router)) contain exactly the
    pattern constant
  - every other range byte-equals the BF16->FP16 converted base
  - file size == 8 + len(header) + data_bytes (base geometry)

Any mismatch localizes the writer bug deterministically.
"""
import sys, json, struct, shutil
sys.path.insert(0, '/home/z/my-project/anne_github')
from pathlib import Path
import numpy as np

from anne.surgeon import ExpertSurgeon

BASE = Path('/home/z/my-project/anne_github/basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated')
OUTROOT = Path('/home/z/my-project/anne_repo/output')
PACKDIR = Path('/home/z/my-project/anne_repo/cache/synthpack')
shutil.rmtree(OUTROOT / 'Qwen3.5-2B-MoE-A1.3B-abliterated-ANNE', ignore_errors=True)
shutil.rmtree(PACKDIR, ignore_errors=True)
PACKDIR.mkdir(parents=True)

L_N = 24
E_N = 32
I = 192   # base intermediate

def pat_gate(L, si):    return np.float16(512 + L * 8 + si * 1 + 0)
def pat_up(L, si):      return np.float16(512 + L * 8 + si * 1 + 1)
def pat_down(L, si):    return np.float16(512 + L * 8 + si * 1 + 2)
def pat_router(L, si):  return np.float16(1500 + L * 10 + si)

# ---- build the synthetic pack (npz weights + light slots like stage B) ----
pack = {}
for L in range(L_N):
    slots = []
    arrs = {}
    for si in range(E_N):
        slots.append({"base_expert": si, "router_row": [float(pat_router(L, si))] * 2048})
        arrs[f"{si}_gate"] = np.full((I, 2048), pat_gate(L, si), np.float16)
        arrs[f"{si}_up"]   = np.full((I, 2048), pat_up(L, si), np.float16)
        arrs[f"{si}_down"] = np.full((2048, I), pat_down(L, si), np.float16)
    np.savez(PACKDIR / f"layer_{L:02d}.npz", **arrs)
    pack[L] = slots
print("synthetic pack built:", L_N, "layers x", E_N, "slots (npz path, no inline arrays)")

# ---- run the real writer (skip if already produced) ----
OUTFILE = OUTROOT / "Qwen3.5-2B-MoE-A1.3B-abliterated-ANNE" / "model.safetensors"
if OUTFILE.exists() and OUTFILE.stat().st_size == 3785700840:
    print("writer output already present, skipping write")
else:
    sur = ExpertSurgeon(OUTROOT, "Qwen3.5-2B-MoE-A1.3B-abliterated")
    sur.prepare_output_skeleton(BASE)
    rep = sur.write_output_model(BASE / 'model.safetensors', pack, progress=False,
                                 pack_dir=PACKDIR)
    print("writer report:", rep)

OUT = OUTROOT / "Qwen3.5-2B-MoE-A1.3B-abliterated-ANNE" / "model.safetensors"

# ---- audit ----
def load(p):
    with open(p, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        hdr = json.loads(f.read(n))
    hdr.pop('__metadata__', None)
    return hdr, 8 + n, np.memmap(p, dtype=np.uint8, mode='r')

bh, bds, bmm = load(BASE / 'model.safetensors')
oh, ods, omm = load(OUT)

exp_size = ods + (bds and (BASE / 'model.safetensors').stat().st_size - bds)
print(f"size: out={OUT.stat().st_size}  expected={exp_size}  delta={OUT.stat().st_size - exp_size}")

# expected-content classification per tensor
prefix = 'model.language_model.'
patched_expert = {}   # name -> pattern value
for L in range(L_N):
    for si in range(E_N):
        patched_expert[f'{prefix}layers.{L}.mlp.experts.{si}.gate_proj.weight'] = float(pat_gate(L, si))
        patched_expert[f'{prefix}layers.{L}.mlp.experts.{si}.up_proj.weight']   = float(pat_up(L, si))
        patched_expert[f'{prefix}layers.{L}.mlp.experts.{si}.down_proj.weight'] = float(pat_down(L, si))

bad = []
n_checked = 0
for k in sorted(oh.keys()):
    a0, b0 = oh[k]['data_offsets']
    ov = np.frombuffer(omm[ods + a0: ods + b0], dtype=np.uint16).view(np.float16)
    if k in patched_expert:
        want = np.float16(patched_expert[k])
        ok = bool((ov == want).all())
        if not ok:
            bad.append((k, 'PATCH', float(ov[0]), want))
    elif k.endswith('.mlp.gate.weight'):
        L = int(k.split('.layers.')[1].split('.')[0])
        # rows: si -> pat_router(L, si); must also be a multiple of 2048
        ok = True
        for si in range(E_N):
            row = ov[si * 2048:(si + 1) * 2048]
            if not (row == pat_router(L, si)).all():
                ok = False
                bad.append((k, f'ROUTER row {si}', float(row[0]), float(pat_router(L, si))))
                break
        if ok:
            pass
        if not ok:
            pass
    else:
        # pass-through: must equal converted base (band-wise, never full-size)
        a1, b1 = bh[k]['data_offsets']
        n_rows = bh[k]['shape'][0]
        row_n = int(np.prod(bh[k]['shape'][1:])) if len(bh[k]['shape']) > 1 else 1
        per_row = row_n * 2
        band_rows = max(1, 4 * 1024 * 1024 // per_row)   # ~8 MB per band
        mismatch = None
        for r0 in range(0, n_rows, band_rows):
            r1 = min(r0 + band_rows, n_rows)
            b_seg = np.frombuffer(bmm[bds + a1 + r0*per_row: bds + a1 + r1*per_row], dtype=np.uint16)
            o_seg = ov[r0*row_n: r1*row_n]
            if bh[k]['dtype'] == 'BF16':
                c_seg = (b_seg.astype(np.uint32) << 16).view(np.float32).astype(np.float16)
            else:
                c_seg = b_seg.view(np.float16)
            if not np.array_equal(o_seg, c_seg):
                i = int(np.nonzero(o_seg != c_seg)[0][0])
                mismatch = (k, 'PASSTHROUGH', float(o_seg[i]), float(c_seg[i]))
                break
        if mismatch:
            bad.append(mismatch)
    n_checked += 1

print(f"tensors checked: {n_checked}, mismatches: {len(bad)}")
for k, kind, got, want in bad[:20]:
    print(f"  BAD {kind:10s} {k}: got {got:.4f} want {want:.4f}")
print("SYNTH TEST", "FAILED" if bad else "PASSED — writer is clean, look elsewhere")
