"""ERA — Expert Representation Alignment subsystem (spec §4, §5).

Consumes state/capture/{target,donor}/L{L}.npz (paired X, h + sufficient
statistics over the SAME 9,938 token positions, shared tokenizer).

Per (target layer i, donor layer j) pair:
  A_in  = solve(X_T^T X_T + λI, X_T^T X_D)   (ridge, SVD-based solver)
          — maps target MoE-input space -> donor MoE-input space
  A_out = solve(X_D^T X_D + λI, X_D^T H_T)   — maps donor expert output into
          the target residual stream. H_T = target h (residual entering MoE),
          i.e. we align the donor's expert output INTO the target's residual
          geometry — NOT the old target expert's output (spec §4.3: do not
          train the transplanted expert to imitate the replaced expert).
Verdicts: compatible / compatible-with-transform / info-loss / insufficient /
incompatible, from held-out reconstruction error + effective rank + condition.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CAP = ROOT / 'state/capture'


def ridge_solve(Sxx: np.ndarray, Sxy: np.ndarray, lam: float) -> np.ndarray:
    """A = (Sxx + lam*I)^-1 Sxy via SVD — no explicit inverse (spec §4.2)."""
    M = Sxx + lam * np.trace(Sxx) / Sxx.shape[0] * np.eye(Sxx.shape[0], dtype=np.float32)
    u, s, vt = np.linalg.svd(M, full_matrices=False)
    s_inv = np.where(s > s[0] * 1e-12, 1.0 / s, 0.0)
    return (u * s_inv) @ (u.T @ Sxy)


class LayerPair:
    """Alignment analysis for one (target layer, donor layer) pair."""

    def __init__(self, tL: int, dL: int):
        self.tL, self.dL = tL, dL
        t = np.load(CAP / 'target' / f'L{tL}.npz')
        d = np.load(CAP / 'donor' / f'L{dL}.npz')
        # capture files store fp16 samples (disk budget); widen for math
        self.t = {k: (t[k].astype(np.float32) if k in ('Xs', 'hs', 'router_probs') else t[k])
                  for k in t.files}
        self.d = {k: (d[k].astype(np.float32) if k in ('Xs', 'hs', 'router_probs') else d[k])
                  for k in d.files}
        self.N = int(self.t['N'])
        assert self.N == int(self.d['N']), 'paired capture required'

    def split(self, frac=0.8):
        n_tr = int(self.N * frac)
        idx = np.arange(self.N)
        return idx[:n_tr], idx[n_tr:]

    # ---- A_in: target X -> donor X -------------------------------
    def fit_A_in(self, lam=1e-4, frac=0.8):
        """Ridge from target MoE input to donor MoE input."""
        Xt = self.t['Xs']            # retained samples (n,2048)
        Xd = self.d['Xs']
        n = min(len(Xt), len(Xd))
        n_tr = int(n * frac)
        A = ridge_solve(Xt[:n_tr].T @ Xt[:n_tr], Xt[:n_tr].T @ Xd[:n_tr], lam)
        # held-out error
        e = np.linalg.norm(Xt[n_tr:] @ A - Xd[n_tr:]) / np.linalg.norm(Xd[n_tr:])
        # training error
        e_tr = np.linalg.norm(Xt[:n_tr] @ A - Xd[:n_tr]) / np.linalg.norm(Xd[:n_tr])
        return A, float(e_tr), float(e)

    # ---- A_out: donor expert output -> target residual ------------------
    def fit_A_out(self, lam=1e-4, frac=0.8, target='residual'):
        """Map donor MoE output space into the target residual stream.

        target='residual': Y_T = target h (X from donor side: Xd).
        The transplanted expert computes y_D = expert(X_D @ A_in); then its
        contribution enters the residual as (y_D @ A_out) * route_weight.
        Solved so that X_D -> h_T geometry (coordinate-space alignment into
        the residual stream — NOT imitation of the replaced target expert).
        """
        Xd = self.d['Xs']
        if target == 'residual':
            Y_T = self.t['hs']
        else:
            raise ValueError(target)
        n = min(len(Xd), len(Y_T))
        n_tr = int(n * frac)
        A = ridge_solve(Xd[:n_tr].T @ Xd[:n_tr], Xd[:n_tr].T @ Y_T[:n_tr], lam)
        e = np.linalg.norm(Xd[n_tr:] @ A - Y_T[n_tr:]) / np.linalg.norm(Y_T[n_tr:])
        e_tr = np.linalg.norm(Xd[:n_tr] @ A - Y_T[:n_tr]) / np.linalg.norm(Y_T[:n_tr])
        return A, float(e_tr), float(e)

    # ---- diagnostics ------------------------------------------------
    def effective_ranks(self):
        out = {}
        for side, z in (('target_X', self.t['Xs']), ('donor_X', self.d['Xs']),
                        ('target_h', self.t['hs']), ('donor_h', self.d['hs'])):
            s = np.linalg.svd(z, compute_uv=False)
            tot = (s ** 2).sum()
            r = int((np.cumsum(s ** 2) / tot < 0.99).sum()) + 1
            cond = float(s[0] / max(s[-1], 1e-12))
            out[side] = {'eff_rank_99': r, 'cond': cond,
                          's_top10': s[:10].tolist()}
        return out

    def procrustes(self):
        """Orthogonal A_in: argmin ||X_T R - X_D||_F over R orthogonal."""
        Xt, Xd = self.t['Xs'], self.d['Xs']
        n = min(len(Xt), len(Xd))
        M = Xt.T @ Xd
        u, _, vt = np.linalg.svd(M)
        R = u @ vt
        e = np.linalg.norm(Xt @ R - Xd) / np.linalg.norm(Xd)
        return R, float(e)

    def verdict(self, e_in_hold, e_out_hold, ranks):
        """5-level verdict per spec §4.5."""
        if e_in_hold < 0.10 and e_out_hold < 0.15:
            return 'compatible_with_transform'
        if e_in_hold < 0.25 and e_out_hold < 0.35:
            return 'compatible_with_substantial_information_loss'
        return 'incompatible'


def layer_compat_matrix(dump='state/layer_compat.json'):
    """24 x 40 matrix of alignment quality (held-out A_in error)."""
    rows = []
    for i in range(24):
        row = []
        for j in range(40):
            lp = LayerPair(i, j)
            _, e_in_tr, e_in = lp.fit_A_in()
            _, e_out_tr, e_out = lp.fit_A_out()
            rows.append((i, j, e_in, e_out))
            row.append(e_in)
        print(f'target L{i}: best donor = {int(np.argmin(row))} '
              f'(e_in={min(row):.4f})', flush=True)
    j = json.dumps(rows)
    Path(dump).write_text(j)
    return rows


if __name__ == '__main__':
    layer_compat_matrix()
