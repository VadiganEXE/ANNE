"""Final v0.4 gate: L3 determinism/finite + full 48-seq NLL on the blended model.

Writes state/v04_benchmark.json. Gate reference: base NLL 1.2369 (48 seqs,
standing evidence logs/a1_base_eval2.log, runner parity-verified vs torch).
"""
import json
import sys
import time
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
        tot.append(r.logZ_targets(hf[:-1], np.asarray(ids[1:], np.int64)).mean())
        if i % prog == 0 or i == len(seqs):
            print(f'  [nll] {i}/{len(seqs)}', flush=True)
    return float(np.mean(tot))


def main():
    seqs = [np.asarray(s) for s in np.load('datasets/eval_seqs.npy', allow_pickle=True)]
    print(f'final gate: {len(seqs)} seqs', flush=True)
    t0 = time.time()
    ro = Runner(OUT)
    print(f'output runner loaded ({time.time()-t0:.0f}s)', flush=True)

    sub = seqs[:8]
    a = [ro.forward(s) for s in sub]
    b = [ro.forward(s) for s in sub]
    det = all(np.array_equal(x, y) for x, y in zip(a, b))
    fin = all(np.isfinite(x).all() for x in a)
    print(f'L3 determinism (8 seqs, two passes): {det}', flush=True)
    print(f'L3 finite activations: {fin}', flush=True)

    t0 = time.time()
    v = nll(ro, seqs)
    print(f'OUTPUT NLL (48 seqs): {v:.4f}  ({time.time()-t0:.0f}s)', flush=True)

    kappa = json.loads(Path('state/v04_blend_summary.json').read_text())['kappa'] \
        if Path('state/v04_blend_summary.json').exists() else None
    doc = dict(nll_out=round(v, 4), nll_base_reference=1.2369,
               delta=round(v - 1.2369, 4), delta_pct=round(100 * (v - 1.2369) / 1.2369, 2),
               kappa=kappa, L3_det=det, L3_finite=fin)
    Path('state/v04_benchmark.json').write_text(json.dumps(doc, indent=1))
    print(json.dumps(doc, indent=1), flush=True)


if __name__ == '__main__':
    main()
