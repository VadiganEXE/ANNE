"""v0.4 slot-alignment probe.

For every transplanted (layer, slot), run the BASE model forward on
calibration seqs (24 seqs, 6 per domain, seed-7 capture set) and measure,
on the tokens where the target router actually selected the slot:

  y_b = base expert function output   (what the base model computes)
  y_t = v0.3.1 transplanted expert output (folded A_in/A_out + calibrated
        down_proj, exactly as shipped in the output safetensors)

both computed on the SAME input rows x (base-model MoE input), weighted by
the squared router weight (damage weighting: the slot's MoE contribution is
w_s * y). Accumulate sufficient statistics:

  n, sw2, s_bb = sum w^2 |y_b|^2, s_tt = sum w^2 |y_t|^2, s_bt = sum w^2 y_b.y_t

Derived per slot:
  cos  = s_bt / sqrt(s_bb*s_tt)          direction alignment in target residual space
  d_rel = sqrt((s_bb+s_tt-2 s_bt)/s_bb)  relative replacement distance
  alpha(kappa) = min(1, kappa/d_rel)     blend weight s.t. first-order
                                          perturbation <= kappa * |y_b|

Slots with n < 30 rows: alpha = 0 (insufficient evidence -> revert to base).

Output: state/v04_slot_stats.json
"""
import json
import sys
import time

import numpy as np

sys.path.insert(0, '.')
from anne_np.runner import Runner, silu, P
from anne_np.stfile import STFile

BASE = 'basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated'
OUT = 'output/Qwen3.5-2B-MoE-A1.3B-abliterated-ANNE'
KAPPAS = [0.05, 0.10, 0.25]

meta = json.loads(str(np.load('state/v03_patches.npz', allow_pickle=True)['meta']))
patches = meta['patches']
assert len(patches) == 192, len(patches)
slots_by_layer = {}
for p in patches:
    slots_by_layer.setdefault(p['layer'], {})[int(p['slot'])] = p
print(f'{len(slots_by_layer)} layers with transplanted slots', flush=True)


class ProbeRunner(Runner):
    def __init__(self, model_dir, out_file):
        super().__init__(model_dir)
        self.outst = STFile(out_file)
        self.stats = {}

    def moe(self, h, L):
        pre = P + f'layers.{L}.mlp.'
        slots = slots_by_layer.get(L, {})
        seq = h.shape[0]
        # shared expert (identical to base Runner.moe)
        gw = self.w(pre + 'shared_expert.gate_proj.weight').T
        up = self.w(pre + 'shared_expert.up_proj.weight').T
        dn = self.w(pre + 'shared_expert.down_proj.weight').T
        sh = (silu(h @ gw) * (h @ up)) @ dn
        sg = self.w(pre + 'shared_expert_gate.weight').T
        gate = 1.0 / (1.0 + np.exp(-(h @ sg)))
        out = sh * gate
        # router (identical)
        logits = h @ self.w(pre + 'gate.weight').T
        probs = np.exp(logits - logits.max(-1, keepdims=True))
        probs = probs / probs.sum(-1, keepdims=True)
        idx = np.argsort(-probs, 1, kind='stable')[:, :self.topk]
        val = np.take_along_axis(probs, idx, 1)
        val = val / val.sum(1, keepdims=True)
        emask = idx[:, None, :] == np.arange(self.E)[None, :, None]
        hits = emask.any(-1)
        acc = np.zeros((seq, 2048), np.float32)
        for e in range(self.E):
            tok = hits[:, e]
            if not tok.any():
                continue
            xh = h[tok]
            gtw = self.w(pre + f'experts.{e}.gate_proj.weight')
            upw = self.w(pre + f'experts.{e}.up_proj.weight')
            dpp = self.w(pre + f'experts.{e}.down_proj.weight')
            y_e = (silu(xh @ gtw.T) * (xh @ upw.T)) @ dpp.T
            pos = np.nonzero(tok)[0]
            jj = np.nonzero(idx[pos] == e)[1]
            wts = val[pos, jj][:, None]
            acc[pos] += y_e * wts
            if e in slots:
                og = self.outst.f32(pre + f'experts.{e}.gate_proj.weight')
                ou = self.outst.f32(pre + f'experts.{e}.up_proj.weight')
                od = self.outst.f32(pre + f'experts.{e}.down_proj.weight')
                y_t = (silu(xh @ og.T) * (xh @ ou.T)) @ od.T
                w = wts[:, 0]
                w2 = (w * w).astype(np.float64)
                st = self.stats.setdefault((L, e), dict(n=0, sw2=0.0, sw=0.0,
                                                        s_bb=0.0, s_tt=0.0, s_bt=0.0))
                st['n'] += int(len(pos))
                st['sw2'] += float(w2.sum())
                st['sw'] += float(w.sum())
                st['s_bb'] += float((w2[:, None] * y_e * y_e).sum())
                st['s_tt'] += float((w2[:, None] * y_t * y_t).sum())
                st['s_bt'] += float((w2[:, None] * y_e * y_t).sum())
        return out + acc


def main():
    seqs = list(np.load('state/capture/seqs.npy', allow_pickle=True))
    pick = list(range(0, 6)) + list(range(16, 22)) + list(range(32, 38)) + list(range(48, 54))
    probe_seqs = [np.asarray(seqs[i]) for i in pick]
    ntok = sum(len(s) for s in probe_seqs)
    print(f'probe: {len(probe_seqs)} seqs / {ntok} tokens (6 per domain)', flush=True)

    r = ProbeRunner(BASE, OUT + '/model.safetensors')
    t0 = time.time()
    for i, ids in enumerate(probe_seqs, 1):
        r.forward(ids)
        print(f'  fwd {i}/{len(probe_seqs)} ({time.time()-t0:.0f}s, '
              f'{len(r.stats)} slot-stats)', flush=True)

    out = {}
    for (L, e), st in sorted(r.stats.items()):
        n = st['n']
        if n < 30 or st['s_bb'] <= 0:
            cos, d_rel, alphas = None, None, {k: 0.0 for k in KAPPAS}
        else:
            cos = st['s_bt'] / np.sqrt(st['s_bb'] * st['s_tt'])
            d_rel = float(np.sqrt(max(st['s_bb'] + st['s_tt'] - 2.0 * st['s_bt'], 0.0) / st['s_bb']))
            alphas = {k: float(min(1.0, k / d_rel)) for k in KAPPAS}
        out[f'{L},{e}'] = dict(
            n=n, fire_w=float(st['sw'] / max(n, 1)),
            cos=None if cos is None else float(cos),
            d_rel=d_rel,
            alpha={str(k): v for k, v in alphas.items()},
        )
    doc = dict(
        method='per-slot router-weight^2 weighted alignment of base vs v0.3.1 '
               'expert functions on the same base-model routed rows; '
               'alpha=kappa/d_rel capped at 1; n<30 -> alpha 0',
        kappas=KAPPAS,
        probe_seqs=pick, tokens=int(ntok),
        slots=out,
    )
    import pathlib
    pathlib.Path('state/v04_slot_stats.json').write_text(json.dumps(doc, indent=1))

    # summary
    for k in KAPPAS:
        a = np.array([s['alpha'][str(k)] for s in out.values()])
        kept = int((a > 0).sum())
        print(f'kappa={k}: {kept}/192 slots active, mean alpha {a.mean():.3f}, '
              f'alpha=1 slots {int((a >= 1.0).sum())}', flush=True)
    cs = [s['cos'] for s in out.values() if s['cos'] is not None]
    print(f'cos: mean {np.mean(cs):.3f} median {np.median(cs):.3f} '
          f'max {np.max(cs):.3f} min {np.min(cs):.3f} (n>=30 slots: {len(cs)})', flush=True)
    print(f'done in {time.time()-t0:.0f}s -> state/v04_slot_stats.json', flush=True)


if __name__ == '__main__':
    main()
