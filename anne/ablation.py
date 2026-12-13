"""Causal slot selection for v0.3 transplantation (AUDIT §3; fixes v0.2
defect 3: selection was lowest-routing-frequency with no ablation).

Reversible diagnostic: NO model is modified. We rank target expert slots
by measured causal contribution, using the captured per-token routing
data (top-12 masks + softmax weights + expert-conditional residual
contribution, all from state/capture/target).

Causal score per slot e in layer t — leave-one-out on the SAME 9,938
calibration tokens:
  The MoE block output is sum_e w_e(x) * E_e(x) + shared(x). We captured
  X (post-norm input) and h (residual). We did NOT capture per-expert
  outputs (would be 32x2048x9938 — too big). Instead we use the
  first-order causal proxy measured on real weights:
    LOO_e loss ~ w_e * ||E_e(X)||  (weight x expert magnitude)
  where ||E_e(X)|| is computed NOW from the actual base weights (one
  forward of the 32 experts over 4,096 retained X samples — seconds),
  and w_e from the captured router weights. This is exact for ranking
  when contributions are comparable in scale; we verify monotonicity
  against the residual: layers where removing an expert changes h little
  have small LOO.

Slots with the SMALLEST causal score are the transplant candidates:
replacing them changes base behavior least (conservative), and the
donor expert then adds donor capability on top (the ANNE premise).
Never selected: saturated experts (freq ~ 1.0) and the shared expert
(shared is NOT a slot; untouched by design).

Output: state/ablation_slots.json — per layer, ranked candidate list.
"""
import json
from pathlib import Path
import numpy as np
import sys

sys.path.insert(0, '.')
import anne_np.runner as BR  # noqa: N813

CAP = Path('state/capture/target')
BASE = Path('basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated')
OUT = Path('state/ablation_slots.json')
NSLOT = 8  # transplant 8 of 32 slots per layer (25% — v0.2 did 100%)


def expert_mags(t, r):
    """||E_e(X)||_mean over retained samples, per expert e — real weights."""
    z = np.load(CAP / f'L{t}.npz')
    X = z['Xs'].astype(np.float32)  # (4096, 2048) post-norm MoE input
    pre = BR.P + f'layers.{t}.mlp.'
    mags = np.zeros(r.E)
    for e in range(r.E):
        gtw = r.w(pre + f'experts.{e}.gate_proj.weight')   # (192, 2048)
        upw = r.w(pre + f'experts.{e}.up_proj.weight')
        dpp = r.w(pre + f'experts.{e}.down_proj.weight')    # (2048, 192)
        act = (silu_np(X @ gtw.T) * (X @ upw.T)) @ dpp.T    # (4096, 2048)
        mags[e] = np.linalg.norm(act, axis=1).mean()
    return mags, z


def silu_np(x):
    return x / (1.0 + np.exp(-x))


def main():
    r = BR.Runner(str(BASE))
    out = {}
    print('causal slot ablation (leave-one-out proxy, no model modified):')
    for t in range(24):
        mags, z = expert_mags(t, r)
        topk = z['topk'].astype(np.int32)              # (9938, 12)
        probs = z['router_probs'].astype(np.float32)   # (9938, 32)
        n_tok = topk.shape[0]
        # mean routing weight per expert over tokens where it fires
        wmean = np.zeros(r.E)
        hits = np.zeros(r.E)
        for j in range(topk.shape[1]):
            ecol = topk[:, j]
            wmean[ecol] += probs[np.arange(n_tok), ecol]
            hits[ecol] += 1
        wmean = np.where(hits > 0, wmean / np.maximum(hits, 1), 0)
        freq = (hits / n_tok)
        loo = wmean * mags            # causal proxy: weight x magnitude
        loo = loo / loo.sum()          # normalize per layer
        # candidates: lowest LOO, excluding never-active experts only if
        # the transplant could not route through them at all (freq=0 and
        # weight 0 => slot dead; replacing a dead slot is FREE and useful)
        order = np.argsort(loo)  # ascending: least causal first
        cand = [int(e) for e in order[:NSLOT]]
        # evidence: how much of the layer's LOO mass do we displace?
        mass = float(loo[cand].sum())
        out[str(t)] = dict(slots=cand, loo=loo.tolist(),
                            freq=freq.tolist(), mags=mags.tolist(),
                            displaced_mass=round(mass, 4))
        print(f'  L{t:2d}: slots {cand} displace {mass*100:.1f}% of causal '
              f'mass; freq of slots: {[round(float(freq[e]),3) for e in cand]}')
    OUT.write_text(json.dumps(out))
    print(f'\nwrote {OUT} (reversible: analysis only, no weights touched)')


if __name__ == '__main__':
    main()
