"""Standalone stage-D audit: base vs output, banded, memory-safe.

Expects exactly the transplanted set to differ:
  768 experts x 3 tensors + 24 routers = 2328 changed tensors.
Everything else must be byte-identical or BF16->F16 rounding only.

Usage: python -m anne_np.audit
"""
import sys

import numpy as np

sys.path.insert(0, '.')
from anne_np.stfile import STFile

BASE = './basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated/model.safetensors'
OUT = '/tmp/my-project/anne_repo/output/Qwen3.5-2B-MoE-A1.3B-abliterated-ANNE/model.safetensors'


def u16_bands(f, k, max_bytes=16 * 1024 * 1024):
    """Yield (r0, r1, u16-band-of-rows) never materializing the full tensor."""
    m = f.meta(k)
    s = m['data_offsets'][0] + f.data_start
    rows = m['shape'][0]
    row_n = int(np.prod(m['shape'][1:])) if len(m['shape']) > 1 else 1
    per_row = row_n * 2
    step = max(1, min(rows, max_bytes // max(per_row, 1)))
    for r0 in range(0, rows, step):
        r1 = min(r0 + step, rows)
        buf = f.mm[s + r0 * per_row: s + r1 * per_row]
        band = np.frombuffer(buf, dtype=np.uint16).reshape(r1 - r0, row_n)
        yield r0, r1, band


def band_f32(band, dtype):
    if dtype == 'BF16':
        return (band.astype(np.uint32) << 16).view(np.float32).astype(np.float16).astype(np.float32)
    return band.view(np.float16).astype(np.float32)


def main():
    bf, of = STFile(BASE), STFile(OUT)
    kb, ko = bf.keys(), of.keys()
    assert kb == ko, f"name sets differ: {len(kb)} vs {len(ko)}"
    print(f"tensors: {len(kb)} | out size {of.mm.shape[0]:,} | base size {bf.mm.shape[0]:,}")

    n_same = n_round = n_diff = 0
    diff_names, round_names = [], []
    for k in sorted(kb):
        bm, om = bf.meta(k), of.meta(k)
        assert om['shape'] == bm['shape'], f"{k} shape differs"
        assert om['dtype'] == 'F16', f"{k} output dtype {om['dtype']} != F16"
        bdt = bm['dtype']
        status = 'same'
        for (r0, r1, bu), (_, _, ou) in zip(u16_bands(bf, k), u16_bands(of, k)):
            if bu.tobytes() == ou.tobytes():
                continue  # byte-identical band
            a, b = band_f32(bu, bdt), band_f32(ou, 'F16')
            denom = max(float(np.abs(a).max()), 1e-9)
            if float(np.abs(a - b).max() / denom) > 0.01:
                status = 'diff'
                break
            status = 'round'  # within BF16->F16 rounding so far
        if status == 'diff':
            n_diff += 1
            diff_names.append(k)
        elif status == 'round':
            n_round += 1
            round_names.append(k)
        else:
            n_same += 1

    print(f"byte-identical: {n_same} | rounding-only: {n_round} | really-changed: {n_diff}")
    print(f"changed total: {n_diff} (expected 2328 = 768*3 + 24)")
    if diff_names:
        print("changed sample:", diff_names[:4], "…", diff_names[-3:])

    bad = [k for k in diff_names if '.experts.' not in k and 'mlp.gate.weight' not in k]
    print("changed outside experts/routers:", bad if bad else "none")
    missing = 2328 - n_diff
    if missing:
        print(f"!! deviation from 2328: {missing:+d}")

    rname = 'model.language_model.layers.0.mlp.gate.weight'
    br, orr = bf.f32(rname), of.f32(rname)
    changed_rows = [e for e in range(32) if not np.allclose(br[e], orr[e], atol=1e-3)]
    print(f"layer0 router rows changed: {len(changed_rows)}/32")

    n_params = sum(int(np.prod(of.meta(k)['shape'])) for k in ko)
    print(f"params: {n_params:,}")
    ok = (n_diff == 2328) and not bad and (len(changed_rows) == 32)
    print("AUDIT " + ("PASS" if ok else "FAIL"))


if __name__ == '__main__':
    main()
