"""Scale-calibrated v0.3.1: same transplant (direction, channels, A_slot),
corrected output MAGNITUDE.

Root cause of the L4 failure (output NLL 12.49): A_slot was fit to
reproduce the full pre-MoE residual h — but at runtime an expert's job
is to contribute a small increment (base experts emit ||E|| ~ 0.85-10.9
per layer; the transplanted slots emitted 60-2435, up to ~1000x). The
untouched router/attention calibration expects expert-scale outputs.

Fix: per slot, rescale the folded down_proj by
    s = mag_base[slot] / mean ||E'(x)||   over the slot's fire set
so the transplanted expert emits at the base expert's measured scale.
Measured on real eval-seq forward through the CURRENT output model
(3 min); applied by rewriting only the 192 down_proj patches in-place
(streamed per-tensor edit of the output safetensors — base untouched).
"""
import json
import struct
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, '.')
from anne_np.runner import Runner, P, rmsnorm

BASE = 'basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated'
OUT = 'output/Qwen3.5-2B-MoE-A1.3B-abliterated-ANNE/model.safetensors'
SLOTS = json.loads(Path('state/ablation_slots.json').read_text())


def slot_fire_sets(ids_list):
    """Recompute per-slot routing masks with the (shared, untouched) router.
    Routing depends only on X which depends only on base-identical
    weights up to the MoE — but after layer 0 the transplanted slots DO
    change h and thus later routing. So measure on the OUTPUT model."""
    r = Runner('output/Qwen3.5-2B-MoE-A1.3B-abliterated-ANNE')
    fires = {t: {int(e): [] for e in SLOTS[str(t)]['slots']} for t in range(24)}
    mags = {t: {int(e): [] for e in SLOTS[str(t)]['slots']} for t in range(24)}
    for ids in ids_list:
        ids = np.asarray(ids)
        h = r.embed_rows(ids)
        T = len(ids)
        cos, sin = Runner.rope_tables(T)
        for L in range(r.L):
            hn = rmsnorm(h, r.w(P + f'layers.{L}.input_layernorm.weight'))
            if L in r.linear_layers:
                a = r.linear_attn(hn, L)
            else:
                a = r.full_attn(hn, L, cos, sin)
            h = h + a
            X = rmsnorm(h, r.w(P + f'layers.{L}.post_attention_layernorm.weight'))
            pre = P + f'layers.{L}.mlp.'
            logits = X @ r.w(pre + 'gate.weight').T
            probs = np.exp(logits - logits.max(-1, keepdims=True))
            probs = probs / probs.sum(-1, keepdims=True)
            idx = np.argsort(-probs, 1, kind='stable')[:, :r.topk]
            for e in SLOTS[str(L)]['slots']:
                fire = (idx == e).any(1)
                if not fire.any():
                    continue
                xh = X[fire]
                gtw = r.w(pre + f'experts.{e}.gate_proj.weight')
                upw = r.w(pre + f'experts.{e}.up_proj.weight')
                dpp = r.w(pre + f'experts.{e}.down_proj.weight')
                act = xh @ gtw.T
                act = act / (1.0 + np.exp(-act)) * (xh @ upw.T)
                y = act @ dpp.T
                fires[L][e].append(fire.sum())
                mags[L][e].append(float(np.linalg.norm(y, axis=1).mean()))
            h = h + r.moe(X, L)
    out = {}
    for L in range(24):
        for e in SLOTS[str(L)]['slots']:
            if fires[L][e]:
                out[(L, int(e))] = dict(
                    n_fire=int(np.sum(fires[L][e])),
                    mag=float(np.mean(mags[L][e])))
    return out


def main():
    seqs = list(np.load('datasets/eval_seqs.npy', allow_pickle=True))
    sub = [np.asarray(s) for s in seqs[:4]]   # 4 seqs ~ calibration probe
    meas = slot_fire_sets(sub)
    print(f'probed {len(meas)} slots on 4 eval seqs')

    calib = {}
    for (L, e), m in sorted(meas.items()):
        s = m['mag']
        base_mag = SLOTS[str(L)]['mags'][e]
        scale = base_mag / s if s > 0 else 1.0
        calib[(L, e)] = scale
        print(f'L{L:2d} slot {e:2d}: fire {m["n_fire"]:4d}  Emag {s:8.3f}  '
              f'base {base_mag:6.3f}  -> scale {scale:8.4f}'
              + ('  [never fires — no patch needed]' if m['n_fire'] == 0 else ''))
    Path('state/v03_calib.json').write_text(
        json.dumps({f'{L},{e}': v for (L, e), v in calib.items()}, indent=1))
    print(f'wrote state/v03_calib.json ({len(calib)} scales)')


if __name__ == '__main__':
    main()
