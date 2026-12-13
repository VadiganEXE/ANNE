"""Target router analysis — measured, never modified (AUDIT §3).

v0.2 defect 2 was transplanting donor router weights into the target.
v0.3 rule: the target router is untouched; we only MEASURE it to decide
which expert slots are candidates for transplantation.

Per target layer, from state/capture/target/L{t}.npz (router probs over
the same 9,938 calibration tokens):
  - activation frequency of each expert (how often in top-12)
  - mean routing weight when active
  - per-domain activation profile (4 domains x 32 experts)
  - redundancy: for each expert, correlation of its activation mask with
    the OR of others' (an expert whose mask is contained in the union of
    others' masks is functionally covered)

Output: state/router_analysis.json + console report.
Read by ablation.py (candidate pool) and dryrun.py (evidence).
"""
import json
from pathlib import Path
import numpy as np

CAP = Path('state/capture/target')
OUT = Path('state/router_analysis.json')
DOMS = ['arc', 'gsm8k', 'humaneval', 'wikitext']  # sorted(set) order in capture


def analyze_layer(t):
    z = np.load(CAP / f'L{t}.npz')
    topk = z['topk'].astype(np.int32)          # (9938, 12) expert ids
    probs = z['router_probs'].astype(np.float32)  # (9938, 32) softmax
    dom = z['dom_of_token'].astype(np.int8)    # (9938,)
    E = probs.shape[1]
    n_tok = topk.shape[0]
    # activation mask per expert
    masks = np.zeros((n_tok, E), bool)
    for j in range(topk.shape[1]):
        masks[np.arange(n_tok), topk[:, j]] = True
    freq = masks.mean(0)                                   # (E,)
    wact = np.zeros(E)
    for j in range(topk.shape[1]):
        wact[topk[:, j]] += probs[np.arange(n_tok), topk[:, j]]
    wact = np.where(freq > 0, wact / np.maximum(freq * n_tok, 1), 0)
    # per-domain frequency
    domfreq = np.zeros((len(DOMS), E))
    for d in range(len(DOMS)):
        m = dom == d
        if m.any():
            domfreq[d] = masks[m].mean(0)
    # redundancy: mask overlap with union of OTHER experts' masks
    others = np.zeros_like(masks)
    sat = np.zeros(E)
    for e in range(E):
        oth = masks.copy(); oth[:, e] = False
        covered = masks[:, e] & oth.any(1)     # active while another is too
        sat[e] = covered.sum() / max(masks[:, e].sum(), 1)
    return dict(freq=freq.tolist(), wact=wact.tolist(),
                domfreq=domfreq.tolist(), coverage=sat.tolist())


def main():
    out = {}
    for t in range(24):
        out[str(t)] = analyze_layer(t)
    OUT.write_text(json.dumps(out))
    # console digest: per layer, the most/least used experts
    print('target router analysis (measured; router weights untouched):')
    for t in range(24):
        a = out[str(t)]
        freq = np.array(a['freq'])
        cov = np.array(a['coverage'])
        top3 = np.argsort(-freq)[:3]
        bot3 = np.argsort(freq)[:3]
        print(f'  L{t:2d}: top experts {[(int(e), round(float(freq[e]),3)) for e in top3]}  '
              f'bottom {[(int(e), round(float(freq[e]),3)) for e in bot3]}  '
              f'mean coverage {cov.mean():.2f}')
    print(f'\nwrote {OUT}')


if __name__ == '__main__':
    main()
