"""Control experiment for the ERA matrix: is cross-side e_in ~5.4 just
"unrelated layers" noise, or meaningful distance?

Same-side pairs (different layers, same model) as controls:
  target L0 -> L12, L0 -> L23   (within target, 12/23 layers apart)
  donor  L0 -> L20, L0 -> L39   (within donor)
Cross-side pair (the matrix case): target L0 -> donor L5.
Also adjacent-layer same-side (expect LOW e_in - smooth drift):
  target L0 -> L1, donor L0 -> L1.

If same-side distant layers also score e_in >> 1, the cross-side
ranking among donors carries little signal; if adjacent same-side is
low (0.1-0.8) while distant same-side is high, the scale is meaningful
and the donor ranking is usable.
"""
import sys
import numpy as np

CAP = 'state/capture'
FIT, HOLD, LAM = 2048, 1024, 1e-4


def load(side, L, hs=False):
    z = np.load(f'{CAP}/{side}/L{L}.npz')
    out = dict(Xs=z['Xs'].astype(np.float32))
    if hs:
        out['hs'] = z['hs'].astype(np.float32)
    return out


def ridge_e(Xa, Xb, Ya=None):
    """e_in of mapping A-side rows -> B-side rows (ridge, held-out).
    If Ya given, maps A rows -> Y (A_out style)."""
    A = Xa[:FIT]
    B = Ya[:FIT] if Ya is not None else Xb[:FIT]
    Sxx = np.asarray(A.T @ A, np.float64)
    Sxy = np.asarray(A.T @ B, np.float64)
    M = Sxx + LAM * (np.trace(Sxx) / Sxx.shape[0]) * np.eye(Sxx.shape[0])
    W = np.linalg.solve(M, Sxy)
    n = FIT + HOLD
    Bt = Ya[FIT:n] if Ya is not None else Xb[FIT:n]
    return float(np.linalg.norm(Xa[FIT:n] @ W - Bt)
                 / max(np.linalg.norm(Bt), 1e-9))


def main():
    t0, t1, t12, t23 = (load('target', L) for L in (0, 1, 12, 23))
    d0, d1, d5, d20, d39 = (load('donor', L) for L in (0, 1, 5, 20, 39))
    tests = [
        ('target L0 -> L1   (adjacent, same side)', t0, t1),
        ('donor  L0 -> L1   (adjacent, same side)', d0, d1),
        ('target L0 -> L12  (same side, 12 apart)', t0, t12),
        ('target L0 -> L23  (same side, 23 apart)', t0, t23),
        ('donor  L0 -> L20  (same side, 20 apart)', d0, d20),
        ('donor  L0 -> L39  (same side, 39 apart)', d0, d39),
        ('target L0 -> donor L5 (CROSS, matrix case)', t0, d5),
    ]
    for name, A, B in tests:
        print(f'{name}: e_in={ridge_e(A["Xs"], B["Xs"]):.4f}', flush=True)
    # identity control: same layer onto itself must be ~0
    print(f'identity target L0 -> L0: e_in={ridge_e(t0["Xs"], t0["Xs"]):.6f}')


if __name__ == '__main__':
    main()
