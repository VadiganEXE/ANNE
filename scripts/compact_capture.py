"""Compact target capture for disk (writer needs 3.78G contiguous).

Keeps ALL routing evidence (router_probs, topk, sel_counts, entropy,
dom_of_token, mu_x, mu_h, N) — these are the measured facts behind
router_analysis.json + ablation_slots.json + the matrix.
Drops the big sample arrays Xs/hs (32MB/layer; re-derivable: the capture
pipeline is deterministic — same seqs, same seed, same weights).
Result: 727MB -> ~25MB, frees ~700MB for the v0.3 writer.

Never touches state/capture JSONs (matrix, pairs, ablation, router).
"""
import numpy as np
from pathlib import Path

CAP = Path('state/capture/target')


def compact_layer(p):
    z = np.load(p)
    keep = {}
    for k in ('mu_x', 'mu_h', 'N', 'router_probs', 'entropy',
              'sel_counts', 'topk', 'dom_of_token'):
        keep[k] = z[k]
    tmp = p.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **keep)
    tmp.replace(p)
    return p.stat().st_size


def main():
    tot0 = sum((CAP / f'L{t}.npz').stat().st_size for t in range(24))
    for t in range(24):
        sz = compact_layer(CAP / f'L{t}.npz')
        print(f'L{t}: {sz/1e6:.1f}MB', flush=True)
    tot1 = sum((CAP / f'L{t}.npz').stat().st_size for t in range(24))
    print(f'total: {tot0/1e6:.0f}MB -> {tot1/1e6:.0f}MB '
          f'(freed {(tot0-tot1)/1e9:.2f}GB)')


if __name__ == '__main__':
    main()
