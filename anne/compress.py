"""v0.3 compression + channel mapping — the transplant math core.

For each (target layer t, donor layer d) pair from transplant_pairs.json
and each ablation-selected slot e in layer t:
  1. pick donor expert g (which of the donor's 256 experts feeds slot e)
     by measured routing overlap: donor expert whose top-8 mask co-fires
     most with the target slot's token set (fallback: round-robin over
     donor experts by donor routing weight on those tokens).
  2. channel selection 512 -> 192: activation-aware. Score each donor
     channel c by E[|act_c|] over the slot's tokens (real donor activations
     from the captured donor layer data), keep top-192. This replaces
     v0.2's Wanda weight-magnitude scoring (defect 5: compression before
     alignment, unvalidated downstream).
  3. A_slot fit: ridge from the DONOR expert's 512-dim output space (rows:
     the slot's tokens, donor expert activations) into the TARGET residual
     geometry — target layer's hs at those tokens (spec §4.3: never imitate
     the replaced target expert; align into the residual stream).
       A_slot (2048 x 192) = argmin ||Hs_d[:, sel_chans] A - Hs_t||
     where Hs_d = donor expert output (pre-down) rows for the slot tokens,
     Hs_t = target hs rows at the same tokens.
  4. fold into weights (zero runtime overhead): the transplanted expert is
       E'(x) = A_slot^T ... no — folded properly:
     transplanted weights for slot e:
       gate' = gate_proj[sel_chans, :]      (192, 2048) from donor expert g
       up'   = up_proj[sel_chans, :]
       down' = A_slot @ down_proj[sel_chans, :]   (2048x192 @ 192x512 -> 2048x512)
     Wait — A_slot maps 192-dim output to 2048 residual; down' must be
     (2048, 192): down' = A_slot (2048,192) directly replaces down_proj,
     because after channel selection the expert output IS 192-dim:
       E'(x) = (silu(x@gate')*(x@up')) @ A_slot^T? No: down_proj layout is
       (2048, 192) = (out, in). A_slot is (2048, 192) mapping expert-out
       (192) -> residual (2048). So down' = A_slot, and
       E'(x) = (silu(x@gate'.T)*(x@up'.T)) @ A_slot.T ... check: x@gate'.T
       is (n,192); *up' -> (n,192); @ A_slot.T is wrong — A_slot is
       (2048,192), so we need (n,192)@(192,2048): A_slot.T is (192,2048).
       down' stored as (2048,192) means E'(x) = act @ down'.T = act @ (A_slot)
       ... (n,192)@(192,2048) needs down'.T (192,2048) i.e. down' (2048,192).
       => down' = A_slot exactly in the target layout. Clean.

Everything is folded into the three standard weight matrices; the output
model runs on UNMODIFIED stock inference code. No runtime variable-width
machinery (AUDIT noted it as not needed for this pair once folded).

Deliverable per layer: list of patch dicts {tensor, shape, dtype} +
evidence (channel scores, A_slot conditioning). writer.py consumes these.
"""
import json
from pathlib import Path
import numpy as np
import sys

sys.path.insert(0, '.')
from anne.donor import DonorStreamer

ROOT = Path('.')
CAP = ROOT / 'state/capture'
REPO = 'orcarouter/Qwen4-35B-A3B-abliterated'
PAIRS = json.loads((ROOT / 'state/transplant_pairs.json').read_text())
SLOTS = json.loads((ROOT / 'state/ablation_slots.json').read_text())
TOKF = open('/home/z/my-project/anne_repo/Hf.txt').read().strip()

# The retained 4096 rows of Xs/hs = RandomState(11).choice(9938, 4096):
# deterministic, identical across all layers and both sides (same N=9938).
# slot token positions live in 9938-space; map to 4096-space once.
RET_IDX = np.random.RandomState(11).choice(9938, 4096, replace=False)
POS_OF = {int(v): i for i, v in enumerate(RET_IDX)}

# donor expert fetch layout (donor_runner.MoEB): pre = ...mlp.
D_PRE = 'model.language_model.layers.{L}.mlp.'
LAM = 1e-4


def slot_tokens(t, e, max_tok=4096):
    """Tokens where target expert e fires (from captured top-12)."""
    z = np.load(CAP / 'target' / f'L{t}.npz')
    topk = z['topk'].astype(np.int32)
    tok = np.where((topk == e).any(1))[0]
    if len(tok) > max_tok:
        tok = tok[:max_tok]
    return tok


def donor_expert_pick(d, tok_count, used, k=1):
    """Choose donor expert indices for the slots of pair (·, d).

    Measured: donor router probs (9938, 256) captured at layer d.
    We want, for each target slot, a donor expert that is ACTIVE and
    high-weight on the same calibration tokens. Slots in one layer share
    the same token set (the layer's tokens that route to ANY selected
    slot differ per slot though). Selection per slot e:
      score_g = sum over slot tokens of donor_prob[token, g]
    pick argmax over donor experts not yet used for this layer; each
    slot gets a distinct donor expert (a layer has up to 8 slots, donor
    has 256 — no scarcity).
    """
    z = np.load(CAP / 'donor' / f'L{d}.npz')
    probs = z['router_probs'].astype(np.float32)  # (9938, 256)
    return z, probs


def build_layer(t, streamer):
    d = PAIRS[str(t)]['donor']
    slots = SLOTS[str(t)]['slots']
    zt = np.load(CAP / 'target' / f'L{t}.npz')
    Xt = zt['Xs'].astype(np.float32)   # (4096, 2048)
    Ht = zt['hs'].astype(np.float32)   # (4096, 2048)
    zd, dprobs = donor_expert_pick(d, 0, None)
    # donor Xs rows are the SAME token positions (9938-capacity; Xs is the
    # 4096 retained subset with seed 11 — identical across layers/sides)
    Xd = zd['Xs'].astype(np.float32)   # (4096, 2048)

    pre = D_PRE.format(L=d)
    # fetch donor router weights + all 256 experts' gate/up/down for the
    # channels we need: streaming per expert (2.6MB each fp32)
    patches = []
    evidence = []
    used_donor = set()
    for e in slots:
        # slot's token set: positions (9938-space) where target expert e fires
        zt_topk = zt['topk'].astype(np.int32)
        all_tok = np.where((zt_topk == e).any(1))[0]        # into 9938
        slot_rows = np.array([POS_OF[int(x)] for x in all_tok if int(x) in POS_OF])
        if len(slot_rows) < 64:
            # too few live rows for a stable fit; fall back to nearest
            # neighbors in retained space: rows of tokens adjacent in seq
            # order is unavailable here — use ALL retained rows (the fit
            # then covers general positions; honest but weaker)
            slot_rows = np.arange(4096)
        # donor expert choice: max donor routing weight on slot tokens
        score = dprobs[all_tok].sum(0)                     # (256,)
        order = np.argsort(-score)
        g = int(next(x for x in order if int(x) not in used_donor))
        used_donor.add(g)
        # donor expert activations on slot rows: gate/up (512) -> act (192 after sel)
        gu = streamer.tensor_slice_f32(pre + 'experts.gate_up_proj', g)  # (1024,2048) fp32

        # gu rows: [512 gate | 512 up]
        act_full = silu(Xd[slot_rows] @ gu[:512].T) * (Xd[slot_rows] @ gu[512:].T)  # (n,512)
        # channel scores: E|act| over slot tokens
        csc = np.abs(act_full).mean(0)                     # (512,)
        sel = np.argsort(-csc)[:192]                       # top-192 channels
        sel.sort()
        act_sel = act_full[:, sel]                         # (n,192)
        # A_slot: maps 192-dim expert output -> 2048 target residual.
        # Weight layout of down_proj is (out=2048, in=192) so we need
        # A stored as (2048, 192): solve in transposed form.
        #   min || act_sel @ W - Y ||, W (192,2048)  ->  down' = W.T (2048,192)
        Y = Ht[slot_rows]                                  # (n,2048)
        Sxx = act_sel.T @ act_sel                          # (192,192)
        W = np.linalg.solve(
            Sxx + LAM * (np.trace(Sxx) / Sxx.shape[0]) * np.eye(192, dtype=np.float32),
            act_sel.T @ Y)                                 # (192,2048)
        fit_err = float(np.linalg.norm(act_sel @ W - Y) / max(np.linalg.norm(Y), 1e-9))
        cond = float(np.linalg.cond(Sxx + LAM * (np.trace(Sxx)/192) * np.eye(192)))
        # patches in target layout, all fp16 for the output model:
        #   gate' (192,2048) = donor gate rows of selected channels
        #   up'   (192,2048) = donor up rows of selected channels
        #   down' (2048,192) = W.T = A_slot, the folded alignment map
        # At runtime the transplanted expert computes
        #   E'(x) = (silu(x@gate')*(x@up')) @ down'.T
        #         = act(192) @ W  ->  2048 residual: exactly the fit.
        # The donor's own down_proj is never used — A_slot absorbs it by
        # being fit directly on pre-down activations -> target residual.
        gate_p = gu[:512][sel]                             # (192,2048)
        up_p = gu[512:][sel]                               # (192,2048)
        down_p = np.ascontiguousarray(W.T).astype(np.float32)  # (2048,192)
        patches.append(dict(
            layer=t, slot=int(e), donor_expert=g, donor_layer=d,
            gate=gate_p.astype(np.float16), up=up_p.astype(np.float16),
            down=down_p.astype(np.float16)))
        evidence.append(dict(
            layer=t, slot=int(e), donor_expert=g, n_fit=len(slot_rows),
            fit_err=round(fit_err, 4), cond=round(cond, 2),
            chan_score_top=float(csc[sel].min()), chan_score_cut=float(csc[np.argsort(-csc)[192]])))
        del gu, act_full, act_sel
    return patches, evidence


def silu(x):
    return x / (1.0 + np.exp(-x))


def main():
    raise RuntimeError(
        "Legacy transplant path disabled: its input transform is not folded "
        "into donor gate/up weights and its output fit uses target residual "
        "inputs rather than target expert outputs. Use anne.functional_alignment "
        "for validated functional-replacement patches; writer integration is "
        "not yet complete. See docs/FUNCTIONAL_ALIGNMENT.md."
    )
    s = DonorStreamer(REPO, ROOT / 'donor_index.json', token=TOKF,
                      cache_dir=ROOT / 'state/donor_hdrs')
    all_patches, all_evid = [], []
    for t in range(24):
        p, ev = build_layer(t, s)
        all_patches.extend(p)
        all_evid.extend(ev)
        print(f'layer {t}: {len(p)} slots patched', flush=True)
    np.savez_compressed(ROOT / 'state/v03_patches.npz',
                        meta=json.dumps(
                            dict(patches=[{k: v for k, v in p.items()
                                          if k not in ('gate', 'up', 'down')}
                                         for p in all_patches],
                                 evidence=all_evid)))
    # weights separately (fp16 arrays big): save as one npz keyed by layer/slot
    w = {}
    for p in all_patches:
        w[f'g{p["layer"]}_{p["slot"]}'] = p['gate']
        w[f'u{p["layer"]}_{p["slot"]}'] = p['up']
        w[f'd{p["layer"]}_{p["slot"]}'] = p['down']
    np.savez_compressed(ROOT / 'state/v03_weights.npz', **w)
    print(f'wrote state/v03_patches.npz + v03_weights.npz '
          f'({len(all_patches)} transplants)')


if __name__ == '__main__':
    main()
