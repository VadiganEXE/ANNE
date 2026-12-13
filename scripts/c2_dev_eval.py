"""Dev-slice NLL (16 held-out seqs, eval_seqs[0:16]) for kappa-ladder decisions.

Usage: python3 scripts/c2_dev_eval.py MODEL_DIR [N_SEQS]
Prints NLL and appends one JSON line to state/v04_dev_log.jsonl.
The final gate stays the full 48-seq eval; this slice only picks kappa.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, '.')
from anne_np.runner import Runner


def nll(r, seqs, prog=8):
    tot = []
    for i, ids in enumerate(seqs, 1):
        hf = r.forward(np.asarray(ids))
        tot.append(r.logZ_targets(hf[:-1], np.asarray(ids[1:], np.int64)).mean())
        if i % prog == 0 or i == len(seqs):
            print(f'  [nll] {i}/{len(seqs)}', flush=True)
    return float(np.mean(tot))


def main():
    mdir = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    seqs = [np.asarray(s) for s in np.load('datasets/eval_seqs.npy', allow_pickle=True)][:n]
    t0 = time.time()
    r = Runner(mdir)
    v = nll(r, seqs)
    print(f'DEV NLL[{mdir}] ({n} seqs): {v:.4f}  ({time.time()-t0:.0f}s)', flush=True)
    rec = dict(model=mdir, n_seqs=n, nll=v, t=time.time())
    with open('state/v04_dev_log.jsonl', 'a') as f:
        f.write(json.dumps(rec) + '\n')


if __name__ == '__main__':
    main()
