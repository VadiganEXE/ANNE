#!/usr/bin/env python3
"""Phase D diagnostics: WHY does the input-space compatibility gate fail?

Measurements (all on the real paired captures, numpy only):
 1. train vs held-out ridge error for the best pairs (no-relation vs overfit)
 2. same-model cross-layer reference errors (target->target, donor->donor)
 3. self-layer sanity (split consistency)
 4. linear CKA between paired MoE inputs
 5. scale/norm stats: per-row norms, per-dim variance concentration,
    top singular values, participation ratio (effective rank)
 6. principal angles between top-50 PCA subspaces
 7. whitened-ridge variant (PCA-whiten both sides, then ridge)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path('/home/z/my-project/ANNE')
CAP = ROOT / 'state/capture'
FIT, HOLD, LAM = 2048, 1024, 1e-4
OUT = ROOT / 'state/run5/compat_diagnostics.json'


def load(side, L):
    with np.load(CAP / side / f'L{L}.npz') as z:
        return z['Xs'].astype(np.float32)


def ridge_err(xtr, ytr, xho, yho, lam=LAM):
    gram = xtr.T @ xtr
    reg = gram + lam * (np.trace(gram) / gram.shape[0]) * np.eye(gram.shape[0], dtype=np.float32)
    A = np.linalg.solve(reg, xtr.T @ ytr)
    etr = float(np.linalg.norm(xtr @ A - ytr) / max(np.linalg.norm(ytr), 1e-9))
    eho = float(np.linalg.norm(xho @ A - yho) / max(np.linalg.norm(yho), 1e-9))
    return etr, eho, A


def cka(x, y):
    x = x - x.mean(0)
    y = y - y.mean(0)
    xc = x - x.mean(0)
    yc = y - y.mean(0)
    a = xc.T @ xc
    b = yc.T @ yc
    h = xc.T @ yc
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    return float(np.linalg.norm(h) / (na * nb + 1e-12))


def principal_angles(x, y, k=50):
    ux = np.linalg.svd(x - x.mean(0), full_matrices=False)[2][:k]   # (k,2048)
    uy = np.linalg.svd(y - y.mean(0), full_matrices=False)[2][:k]
    s = np.linalg.svd(ux @ uy.T, compute_uv=False)
    return np.rad2deg(np.arccos(np.clip(s, -1, 1)))


def participation(x):
    v = np.linalg.svd(x - x.mean(0), compute_uv=False) ** 2
    return float((v.sum() ** 2) / (v.shape[0] * (v ** 2).sum() + 1e-12))


def stats(x):
    row_norms = np.linalg.norm(x, axis=1)
    v = x.var(0)
    top = np.sort(v)[::-1]
    s = np.linalg.svd(x - x.mean(0), compute_uv=False)
    return {
        'mean_row_norm': float(row_norms.mean()),
        'max_row_norm': float(row_norms.max()),
        'row_norm_p99': float(np.percentile(row_norms, 99)),
        'top1_dim_var_fraction': float(top[0] / v.sum()),
        'top10_dim_var_fraction': float(top[:10].sum() / v.sum()),
        'sv_top5': [round(float(q), 1) for q in s[:5]],
        'effective_rank': participation(x),
    }


def main():
    R = {'config': {'fit_rows': FIT, 'hold_rows': HOLD, 'ridge': LAM}}

    # split definition identical to c1_compat_matrix
    xtr_t = {L: load('target', L)[:FIT] for L in (0, 2, 12)}
    xho_t = {L: load('target', L)[FIT:FIT + HOLD] for L in (0, 2, 12)}
    xtr_d = {L: load('donor', L)[:FIT] for L in (0, 2, 12)}
    xho_d = {L: load('donor', L)[FIT:FIT + HOLD] for L in (0, 2, 12)}

    # 1. best cross pairs: train vs held-out
    R['cross_pairs'] = {}
    for t, d in ((2, 0), (0, 0), (12, 0), (2, 2), (12, 12)):
        etr, eho, _ = ridge_err(xtr_t[t], xtr_d[d], xho_t[t], xho_d[d])
        R['cross_pairs'][f't{t}->d{d}'] = {'train_e_in': round(etr, 4),
                                           'heldout_e_in': round(eho, 4)}
        print(f"t{t:2d}->d{d:2d}: train={etr:.4f} heldout={eho:.4f}")

    # 2. same-model cross-layer references (target L2 -> all target layers)
    R['same_model_reference'] = {'target_L2_to_target': {}, 'donor_L0_to_donor': {}}
    for L in range(0, 24, 4):
        etr, eho, _ = ridge_err(xtr_t[2], load('target', L)[:FIT],
                                xho_t[2], load('target', L)[FIT:FIT + HOLD])
        R['same_model_reference']['target_L2_to_target'][f'L{L}'] = round(eho, 4)
        print(f"target L2 -> target L{L:2d}: heldout={eho:.4f}")
    for L in range(0, 40, 8):
        etr, eho, _ = ridge_err(xtr_d[0], load('donor', L)[:FIT],
                                xho_d[0], load('donor', L)[FIT:FIT + HOLD])
        R['same_model_reference']['donor_L0_to_donor'][f'L{L}'] = round(eho, 4)
        print(f"donor  L0 -> donor  L{L:2d}: heldout={eho:.4f}")

    # 3. self-layer sanity: fit on rows 0:1024 of t2, eval on held rows of t2
    etr, eho, _ = ridge_err(xtr_t[2][:1024], xtr_t[2][:1024],
                            xho_t[2], xho_t[2])
    R['self_layer_sanity'] = {'train_e_in': round(etr, 4), 'heldout_e_in': round(eho, 4)}
    print(f"self t2->t2: train={etr:.6f} heldout={eho:.6f}")

    # 4-6. distribution geometry for the best pair and endpoints
    R['geometry'] = {}
    for t, d in ((0, 0), (2, 0), (12, 0)):
        xt, xd = xtr_t[t], xtr_d[d]
        ang = principal_angles(xt, xd)
        R['geometry'][f't{t}_vs_d{d}'] = {
            'cka': round(cka(xt, xd), 4),
            'principal_angles_top10_deg': [round(float(a), 1) for a in ang[:10]],
            'principal_angles_mean50_deg': round(float(ang.mean()), 1),
            'target_stats': stats(xt),
            'donor_stats': stats(xd),
        }
        g = R['geometry'][f't{t}_vs_d{d}']
        print(f"t{t} vs d{d}: CKA={g['cka']} angle_top1={g['principal_angles_top10_deg'][0]}"
              f" mean50={g['principal_angles_mean50_deg']}")
        print(f"   target eff.rank={g['target_stats']['effective_rank']:.0f} "
              f"rownorm={g['target_stats']['mean_row_norm']:.1f} "
              f"top1dim={g['target_stats']['top1_dim_var_fraction']:.3f}")
        print(f"   donor  eff.rank={g['donor_stats']['effective_rank']:.0f} "
              f"rownorm={g['donor_stats']['mean_row_norm']:.1f} "
              f"top1dim={g['donor_stats']['top1_dim_var_fraction']:.3f}")

    # 7. whitened ridge variant for the best pair
    def whiten(x, eps=1e-6):
        mu = x.mean(0)
        xc = x - mu
        U, S, Vt = np.linalg.svd(xc, full_matrices=False)
        W = Vt.T @ np.diag(1.0 / (S[:Vt.shape[0]] / np.sqrt(x.shape[0]) + eps))
        return xc @ W, (mu, W)

    xw, (mu, W) = whiten(xtr_t[2])
    yw, (mud, Wd) = whiten(xtr_d[0])
    gram = xw.T @ xw
    reg = gram + 1e-3 * np.eye(2048, dtype=np.float32)
    A = np.linalg.solve(reg, xw.T @ yw)
    # map held-out: whiten with train stats
    xh = (xho_t[2] - mu) @ W
    yh = (xho_d[0] - mud) @ Wd
    e = float(np.linalg.norm(xh @ A - yh) / np.linalg.norm(yh))
    R['whitened_ridge_best_pair'] = {'heldout_e_in_whitened_space': round(e, 4)}
    print(f"whitened ridge t2->d0 (whitened space): heldout={e:.4f}")

    OUT.write_text(json.dumps(R, indent=2))
    print(f"\nwritten: {OUT}")


if __name__ == '__main__':
    main()
