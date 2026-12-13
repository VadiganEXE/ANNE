"""v0.4 evidence-gated blend: per-slot alpha interpolation toward base.

The pristine output model = full v0.3.1 transplant (alpha = 1.0 for every
one of the 192 slots). This script re-blends each slot toward base:

    W(a2) = (1-a2) * W_base + a2 * W_donor_folded

using the AFFINE TRANSITION from the slot's current blend state a1 (tracked
in state/v04_blend_state.json, initialized to 1.0 = pristine v0.3.1):

    W_donor = (V - (1-a1) W_base) / a1        (V = current file value)
    W(a2)  = (1-a2) W_base + a2 * W_donor

so ANY kappa ladder (0.10 -> 0.25 -> ...) can be walked in place, in both
directions, without ever needing the pristine donor tensors again.

- a2 = 0 reverts the slot to BYTE-IDENTICAL base (raw base bytes copied).
- All writes are in-place bf16 (same byte count, offsets never shift).
- Per-slot alphas come from state/v04_slot_stats.json (kappa/d_rel, capped
  at 1; n<30 rows -> 0).
- L2 zones are respected by construction: only the 576 transplanted expert
  tensors are ever touched.
"""
import argparse
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, '.')
from anne_np.stfile import STFile

BASE = 'basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated/model.safetensors'
OUT = Path('output/Qwen3.5-2B-MoE-A1.3B-abliterated-ANNE/model.safetensors')
STATS = 'state/v04_slot_stats.json'
STATE = Path('state/v04_blend_state.json')

meta = json.loads(str(np.load('state/v03_patches.npz', allow_pickle=True)['meta']))
patches = meta['patches']
assert len(patches) == 192

MATS = ['gate_proj.weight', 'up_proj.weight', 'down_proj.weight']
PFX = 'model.language_model.layers.{L}.mlp.experts.{s}.'


def f32_to_bf16(x):
    uu = np.ascontiguousarray(x, np.float32).view(np.uint32)
    r = ((uu >> 16) & 1) + 0x7FFF
    return ((uu + r) >> 16).astype('<u2')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kappa', type=float, required=True)
    ap.add_argument('--dry', action='store_true')
    args = ap.parse_args()
    k = str(args.kappa)

    stats = json.loads(Path(STATS).read_text())
    target = {}
    for p in patches:
        key = f"{p['layer']},{p['slot']}"
        st = stats['slots'].get(key)
        if st is None:
            # slot never fired in the probe (e.g. the L23 dead expert):
            # no measured evidence -> revert to base (alpha 0)
            target[key] = 0.0
        elif args.kappa in st['alpha']:
            target[key] = float(st['alpha'][args.kappa])
        elif st.get('d_rel') is not None:
            # kappa not in the probe's grid (bug class that destroyed v0.3.1
            # on 2026-12-13): compute from the stored d_rel instead of
            # silently defaulting to 0
            target[key] = float(min(1.0, args.kappa / st['d_rel']))
        else:
            target[key] = 0.0

    if STATE.exists():
        cur = json.loads(STATE.read_text())
    else:
        cur = {f"{p['layer']},{p['slot']}": 1.0 for p in patches}
    assert set(cur) == set(target), 'blend state slot set mismatch'

    moved = [(kk, cur[kk], target[kk]) for kk in target if cur[kk] != target[kk]]
    n_alpha = sum(1 for _, _, a in moved if a > 0)
    print(f'kappa={args.kappa}: {len(moved)} slots to adjust '
          f'({n_alpha} keep donor at alpha>0, {len(moved)-n_alpha} revert to base)', flush=True)
    if args.dry:
        for kk, a1, a2 in moved[:20]:
            print(f'  {kk}: {a1:.3f} -> {a2:.3f}')
        return

    sb = STFile(BASE)
    with open(OUT, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        hdr = json.loads(f.read(n))
    he = 8 + n

    t0 = time.time()
    nwrite = 0
    with open(OUT, 'r+b') as fo:
        for p in patches:
            L, s = p['layer'], p['slot']
            key = f'{L},{s}'
            a1, a2 = cur[key], target[key]
            if a1 == a2:
                continue
            for m in MATS:
                name = PFX.format(L=L, s=s) + m
                meta_v = hdr[name]
                a, b = meta_v['data_offsets']
                off = he + a
                assert (b - a) == int(np.prod(meta_v['shape'])) * 2, 'byte width mismatch'
                Wb = sb.f32(name)
                if a2 == 0.0:
                    newraw = np.frombuffer(sb.raw(name), dtype='<u2')
                else:
                    with open(OUT, 'rb') as fr:
                        fr.seek(off)
                        raw = fr.read(b - a)
                    V = (np.frombuffer(raw, '<u2').astype(np.uint32) << 16).view(np.float32)
                    V = V.reshape(meta_v['shape'])
                    if a1 == 1.0:
                        Wd = V
                    else:
                        Wd = (V - (1.0 - a1) * Wb) / a1
                    Wnew = (1.0 - a2) * Wb + a2 * Wd
                    newraw = f32_to_bf16(Wnew.reshape(-1))
                fo.seek(off)
                fo.write(np.ascontiguousarray(newraw).tobytes())
                nwrite += 1
            cur[key] = a2
            STATE.write_text(json.dumps(cur, indent=1))
    print(f'wrote {nwrite} tensors in place ({time.time()-t0:.0f}s); '
          f'state saved (kappa={args.kappa})', flush=True)

    kept = [kk for kk, a in target.items() if a > 0]
    print(f'slots with donor content at alpha>0: {len(kept)}/192', flush=True)
    Path('state/v04_blend_summary.json').write_text(json.dumps(dict(
        kappa=args.kappa, n_active=len(kept), n_reverted=192 - len(kept),
        alpha_hist={str(round(a, 3)): sum(1 for x in target.values() if round(x, 3) == round(a, 3))
                    for a in sorted(set(target.values()))},
    ), indent=1))


if __name__ == '__main__':
    main()
