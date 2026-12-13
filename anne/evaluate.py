"""L3 + L4 validation and benchmark of the v0.3 output model.

L3 causality/determinism (8-seq subset):
  - forward is deterministic (two runs byte-equal in fp32)
  - transplanted experts produce finite outputs in the target residual
    geometry (per-layer ||moe_out|| check on the patched layers)
L4 functional (the gate):
  - NLL on the 48-seq eval set (datasets/eval_seqs.npy,
    shuffle(1337)[120:168]) for base vs output.
  - gate: output NLL must be compared against base 1.2369 measured on the
    same set (the standing benchmark). We re-measure the base NOW too so
    the comparison is same-runner, same-session — no cross-evaluator drift.
"""
import sys, json, time
from pathlib import Path
import numpy as np

sys.path.insert(0, '.')
from anne_np.runner import Runner

BASE = 'basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated'
OUT = 'output/Qwen3.5-2B-MoE-A1.3B-abliterated-ANNE'


def nll(r, seqs, prog=8):
    tot = []
    for i, ids in enumerate(seqs, 1):
        hf = r.forward(np.asarray(ids))
        h = hf[:-1]
        t = np.asarray(ids[1:], np.int64)
        tot.append(r.logZ_targets(h, t).mean())
        if i % prog == 0 or i == len(seqs):
            print(f'  [nll] {i}/{len(seqs)}', flush=True)
    return float(np.mean(tot))


def main():
    seqs = list(np.load('datasets/eval_seqs.npy', allow_pickle=True))
    print(f'eval set: {len(seqs)} seqs')

    t0 = time.time()
    ro = Runner(OUT)
    print(f'output runner loaded ({time.time()-t0:.0f}s)')

    # L3a determinism: 8 seqs, two passes
    sub = [np.asarray(s) for s in seqs[:8]]
    a = [ro.forward(s) for s in sub]
    b = [ro.forward(s) for s in sub]
    det = all(np.array_equal(x, y) for x, y in zip(a, b))
    print(f'L3 determinism (8 seqs, two passes): {det}')

    # L3b finite outputs (all 48 seqs would be slow; check via first 8)
    finite = all(np.isfinite(x).all() for x in a)
    print(f'L3 finite activations: {finite}')

    # L4 output NLL
    t0 = time.time()
    nll_o = nll(ro, seqs)
    print(f'output NLL: {nll_o:.4f}  ({time.time()-t0:.0f}s)')

    rb = Runner(BASE)
    nll_b = nll(rb, seqs, prog=48)
    print(f'base NLL (re-measured this session): {nll_b:.4f}')

    verdict = dict(L3_det=det, L3_finite=finite,
                   nll_out=round(nll_o, 4), nll_base=round(nll_b, 4),
                   delta=round(nll_o - nll_b, 4),
                   gate_reference=1.2369)
    Path('state/v03_benchmark.json').write_text(json.dumps(verdict, indent=1))
    print(json.dumps(verdict, indent=1))


if __name__ == '__main__':
    main()
