"""Runtime diagnosis of the v0.3 functional failure (NLL 12.49 vs base 1.2369).

Hypothesis: A_slot was fit to the WRONG TARGET — the full pre-MoE residual
h (per_layer_h in capture = residual BEFORE the MoE adds its output). At
runtime an expert contributes w_e * E_e(x) to the residual UPDATE — an
increment of modest scale. A slot whose transplanted expert emits
h-scale output injects garbage ~10x the intended magnitude; on slots
that fire on ~100% of tokens (the near-null expert-31 slots selected in
L12/13/16) that garbage hits every token.

Measure on 2 eval seqs, per layer:
  - ||h|| base vs output model (residual growth)
  - mean transplanted-expert output ||E'|| at runtime vs base expert ||E||
  - the MoE increment scale the base model actually uses per layer
Verdict printed at the end.
"""
import sys, json
from pathlib import Path
import numpy as np

sys.path.insert(0, '.')
from anne_np.runner import Runner, P, rmsnorm

BASE = 'basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated'
OUT = 'output/Qwen3.5-2B-MoE-A1.3B-abliterated-ANNE'
SLOTS = json.loads(Path('state/ablation_slots.json').read_text())


def probe(model_dir, ids_list):
    r = Runner(model_dir)
    rows = []
    for ids in ids_list:
        h = r.embed_rows(np.asarray(ids))
        for L in range(r.L):
            cos, sin = Runner.rope_tables(len(ids))
            hn = rmsnorm(h, r.w(P + f'layers.{L}.input_layernorm.weight'))
            if L in r.linear_layers:
                a = r.linear_attn(hn, L)
            else:
                a = r.full_attn(hn, L, cos, sin)
            h = h + a
            X = rmsnorm(h, r.w(P + f'layers.{L}.post_attention_layernorm.weight'))
            pre = P + f'layers.{L}.mlp.'
            # base-style routing (identical both models — router untouched)
            logits = X @ r.w(pre + 'gate.weight').T
            probs = np.exp(logits - logits.max(-1, keepdims=True))
            probs = probs / probs.sum(-1, keepdims=True)
            idx = np.argsort(-probs, 1, kind='stable')[:, :r.topk]
            val = np.take_along_axis(probs, idx, 1)
            val = val / val.sum(1, keepdims=True)
            # expert outputs for the slots of this layer
            sl = SLOTS[str(L)]['slots']
            mag_t, mag_b = [], []
            n_fire = []
            for e in sl:
                fire = (idx == e).any(1)
                n_fire.append(int(fire.sum()))
                if not fire.any():
                    mag_t.append(0.0); mag_b.append(0.0)
                    continue
                xh = X[fire]
                gtw = r.w(pre + f'experts.{e}.gate_proj.weight')
                upw = r.w(pre + f'experts.{e}.up_proj.weight')
                dpp = r.w(pre + f'experts.{e}.down_proj.weight')
                act = (xh @ gtw.T)
                act = act / (1.0 + np.exp(-act)) * (xh @ upw.T)
                y = act @ dpp.T
                mag_t.append(float(np.linalg.norm(y, axis=1).mean()))
                mag_b.append(0.0)  # placeholder; base mag computed in base pass
            # MoE increment scale (base model measures the *base* experts;
            # for the output model this includes transplanted ones — the
            # number we want for comparison is the increment norm)
            out_full = r.moe(X, L)
            rows.append(dict(
                layer=L, hnorm=float(np.linalg.norm(h, axis=1).mean()),
                moe_out=float(np.linalg.norm(out_full, axis=1).mean()),
                slot_fire=n_fire, slot_mag=mag_t))
        break  # one seq is enough for magnitudes
    return rows, r


def main():
    seqs = list(np.load('datasets/eval_seqs.npy', allow_pickle=True))
    sub = [np.asarray(seqs[0]), np.asarray(seqs[1])]
    ro, _ = probe(OUT, sub)
    rb, _ = probe(BASE, sub)
    print('L  ||h||base ||h||out  moe_out(b) moe_out(o)  fire(sum) mag_t(0) [transplant runtime mag]')
    for a, b in zip(rb, ro):
        L = a['layer']
        print(f"L{L:2d} {a['hnorm']:8.2f} {b['hnorm']:8.2f}  "
              f"{a['moe_out']:9.3f} {b['moe_out']:9.3f}  "
              f"{sum(b['slot_fire']):4d}/512  "
              f"{max(b['slot_mag']) if b['slot_mag'] else 0:9.3f}")
    # the verdict numbers
    hb = np.array([a['hnorm'] for a in rb]); ho = np.array([b['hnorm'] for b in ro])
    mb = np.array([a['moe_out'] for a in rb]); mo = np.array([b['moe_out'] for b in ro])
    print(f'\nresidual ||h|| growth: base {hb[-1]/hb[0]:.1f}x, output {ho[-1]/ho[0]:.1f}x')
    print(f'moe increment: base mean {mb.mean():.2f}, output mean {mo.mean():.2f} '
          f'(ratio {mo.mean()/mb.mean():.2f}x)')
    Path('state/v03_diag.json').write_text(json.dumps(
        dict(base=rb, out=ro), indent=1))


if __name__ == '__main__':
    main()
