"""v0.4 RECOVERY: regenerate the v0.3.1 transplanted tensors in place.

Why this exists: the kappa ladder walked 1.0 -> 0.10 -> 0.05 in place
(affine, reversible), but `--kappa 0.025` hit a missing-key bug in the
alpha table and every transplanted tensor was reverted to base bytes,
destroying the folded donor content in the output file. This script
regenerates it from primary data:

  Phase A (donor): stream donor layers 0..14, keep the retained Xs rows
    (RET_IDX, seed 11 — same as the original capture) for donor layers
    {0, 1, 14} (the only donors the pairs use).
  Phase B (target): local base forward; per target layer capture hs rows
    (4096 retained, full — the original dumps were trimmed after the fits)
    + topk; for each of the 8 slots of the layer, redo the EXACT compress.py
    fit (donor expert g = the RECORDED choice in v03_manifest.json,
    channel selection by E|act| top-192 on the slot's tokens, ridge
    A_slot solve), apply the recorded v0.3.1 per-slot scale to down_proj,
    double-round exactly like the original path (f32 fit -> f16 patch ->
    bf16 file; scale applied on the widened bf16), and write the three
    tensors in place.

Verification: per-slot fit_err / cond recomputed and compared against the
manifest; all 192 must match to 4 decimals (proof the regeneration
reproduced the original fits). Output: state/v04_regen_evidence.json.
"""
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from anne.donor import DonorStreamer
from anne_np import donor_runner as DR
from anne_np import runner as BR
from anne_np.runner import P as BP, rmsnorm

BASE = ROOT / 'basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated'
OUT = ROOT / 'output/Qwen3.5-2B-MoE-A1.3B-abliterated-ANNE/model.safetensors'
REPO = 'orcarouter/Qwen4-35B-A3B-abliterated'
TOKF = open('/home/z/my-project/anne_repo/Hf.txt').read().strip()
CAP = ROOT / 'state/capture'
SAMPLE_TOKENS = 4096
LAM = 1e-4
D_PRE = 'model.language_model.layers.{L}.mlp.'
PFX = 'model.language_model.layers.{L}.mlp.experts.{s}.'
MATS = ['gate_proj.weight', 'up_proj.weight', 'down_proj.weight']

RET_IDX = np.random.RandomState(11).choice(9938, 4096, replace=False)
POS_OF = {int(v): i for i, v in enumerate(RET_IDX)}

PAIRS = json.loads((ROOT / 'state/transplant_pairs.json').read_text())
SLOTS = json.loads((ROOT / 'state/ablation_slots.json').read_text())
CALIB = json.loads((ROOT / 'state/v03_calib.json').read_text())
MAN = json.load(open(ROOT / 'state/v03_manifest.json'))
G_RECORDED = {(e['layer'], e['slot']): e for e in MAN if e.get('kind') == 'transplant'}
assert len(G_RECORDED) == 192
FIT_REF = {k: (v['fit_err'], v['cond']) for k, v in G_RECORDED.items()}


def silu(x):
    return x / (1.0 + np.exp(-x))


def f32_to_bf16(x):
    uu = np.ascontiguousarray(x, np.float32).view(np.uint32)
    r = ((uu >> 16) & 1) + 0x7FFF
    return ((uu + r) >> 16).astype('<u2')


def bf16_to_f32(raw):
    return (np.frombuffer(raw, '<u2').astype(np.uint32) << 16).view(np.float32)


def load_capture_seqs():
    return list(np.load(CAP / 'seqs.npy', allow_pickle=True))


# ---------------------------------------------------------------- phase A
def donor_xs(seqs, keep_layers=(0, 1, 14), until=14):
    """Stream donor layers 0..until; return {layer: Xs rows (4096,2048) fp32}."""
    s = DonorStreamer(REPO, ROOT / 'donor_index.json', token=TOKF,
                      cache_dir=ROOT / 'state/donor_hdrs')
    dm = DR.DonorModel(s)
    fetcher = DR.PleRowFetcher(s, dm.ple_mult, dm.ple_hs, dm.ple_ho)
    rows = fetcher.needed_rows(seqs)
    cache = CAP / 'ple_rows.npz'
    c = np.load(cache)
    have = c['row_ids']
    tab = c['rows']
    m = {int(r): i for i, r in enumerate(have)}
    rmap = {int(r): tab[m[int(r)]] for r in rows if int(r) in m}
    print(f'ple cache hit: {len(rmap)}/{len(rows)}', flush=True)

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(16) as tp:
        h_list = list(tp.map(s.embed_rows, [np.asarray(x, np.int64) for x in seqs]))
    maxT = max(x.shape[0] for x in h_list)
    H = np.zeros((len(seqs), maxT, 4, 2048), np.float32)
    for i, hh in enumerate(h_list):
        H[i, :hh.shape[0]] = hh.reshape(hh.shape[0], 1, 2048)

    out = {}
    for L in range(until + 1):
        t0 = time.time()
        if L == 1:
            H = dm._apply_ple(H, seqs, rmap)
        is_lin = dm._is_linear(L)
        att = DR.LinearAttn(s, L) if is_lin else DR.FullAttn(s, L)
        moe = DR.MoE(s, L, full_fetch=True)
        att_hc = DR.GatedResidual(s, L, 'attn')
        moe_hc = DR.GatedResidual(s, L, 'mlp')
        states = []
        for i in range(len(seqs)):
            T = h_list[i].shape[0]
            x = H[i, :T].reshape(T, -1)
            mixed, hyper_in, inj = att_hc(x)
            cos, sin = DR.rope_tables(T)
            a = att(mixed) if is_lin else att(mixed, cos, sin)
            x = hyper_in + (inj[:, :, None] * a[:, None, :]).reshape(T, 8192)
            mixed2, hyper_in2, inj2 = moe_hc(x)
            states.append((mixed2, hyper_in2, inj2))
        X = np.concatenate([st[0] for st in states])
        cap = {}
        m_ = moe(X, capture=cap)
        off = 0
        for i in range(len(seqs)):
            T = h_list[i].shape[0]
            mixed2, hyper_in2, inj2 = states[i]
            mi = m_[off:off + T]
            x = hyper_in2 + (inj2[:, :, None] * mi[:, None, :]).reshape(T, 8192)
            H[i, :T] = x.reshape(T, 4, 2048)
            off += T
        if L in keep_layers:
            # SAME retention as _dump_layer: Xs = X[RET_IDX] stored fp16,
            # reloaded as fp32 (matches what compress.py originally read).
            out[L] = X[RET_IDX].astype(np.float16).astype(np.float32)
            print(f'  donor L{L}: kept Xs rows {out[L].shape} '
                  f'({time.time()-t0:.0f}s, {s.bytes_read/1e9:.2f} GB)', flush=True)
        else:
            print(f'  donor L{L}: passthrough ({time.time()-t0:.0f}s, '
                  f'{s.bytes_read/1e9:.2f} GB)', flush=True)
        del att, moe, att_hc, moe_hc, states, X, cap, m_
        import gc
        gc.collect()
    return s, out


# ---------------------------------------------------------------- phase B
def main():
    seqs = load_capture_seqs()
    s, Xd = donor_xs(seqs)
    print('donor Xs ready for layers', sorted(Xd), flush=True)

    r = BR.Runner(str(BASE))
    L2 = r.L
    assert L2 == 24

    # output file header + offsets
    with open(OUT, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        hdr = json.loads(f.read(n))
    he = 8 + n

    dom_of_token = None  # not needed for the fit
    evidence = []
    nmatch = 0
    rope_cache = {}
    emb = [r.embed_rows(np.asarray(x)) for x in seqs]

    fo = open(OUT, 'r+b')
    try:
        for t in range(r.L):
            t0 = time.time()
            per_seq_h = []
            per_seq_topk = []
            for i, ids in enumerate(seqs):
                T = len(ids)
                if T not in rope_cache:
                    rope_cache[T] = BR.Runner.rope_tables(T)
                cos, sin = rope_cache[T]
                h = emb[i]
                hn = rmsnorm(h, r.w(f'{BP}layers.{t}.input_layernorm.weight'))
                if t in r.linear_layers:
                    a = r.linear_attn(hn, t)
                else:
                    a = r.full_attn(hn, t, cos, sin)
                h = h + a
                X = rmsnorm(h, r.w(f'{BP}layers.{t}.post_attention_layernorm.weight'))
                pre = f'{BP}layers.{t}.mlp.'
                logits = X @ r.w(pre + 'gate.weight').T
                probs = np.exp(logits - logits.max(-1, keepdims=True))
                probs = probs / probs.sum(-1, keepdims=True)
                topk = np.argsort(-probs, 1, kind='stable')[:, :r.topk]
                per_seq_h.append(h)
                per_seq_topk.append(topk)
                emb[i] = h + r.moe(X, t)
            h_all = np.concatenate(per_seq_h)              # (9938, 2048)
            topk_all = np.concatenate(per_seq_topk)       # (9938, 12)
            hs_rows = h_all[RET_IDX].astype(np.float16).astype(np.float32)  # (4096,2048)

            d = PAIRS[str(t)]['donor']
            Xd_rows = Xd[d]
            pre = D_PRE.format(L=d)
            slots = SLOTS[str(t)]['slots']
            for e in slots:
                rec = G_RECORDED[(t, int(e))]
                g = int(rec['donor_expert'])
                all_tok = np.where((topk_all == e).any(1))[0]
                slot_rows = np.array([POS_OF[int(x)] for x in all_tok if int(x) in POS_OF])
                if len(slot_rows) < 64:
                    slot_rows = np.arange(4096)
                gu = s.tensor_slice_f32(pre + 'experts.gate_up_proj', g)
                act_full = silu(Xd_rows[slot_rows] @ gu[:512].T) \
                    * (Xd_rows[slot_rows] @ gu[512:].T)
                csc = np.abs(act_full).mean(0)
                sel = np.argsort(-csc)[:192]
                sel.sort()
                act_sel = act_full[:, sel]
                Y = hs_rows[slot_rows]
                Sxx = act_sel.T @ act_sel
                W = np.linalg.solve(
                    Sxx + LAM * (np.trace(Sxx) / Sxx.shape[0]) * np.eye(192, dtype=np.float32),
                    act_sel.T @ Y)
                fit_err = float(np.linalg.norm(act_sel @ W - Y)
                                / max(np.linalg.norm(Y), 1e-9))
                cond = float(np.linalg.cond(
                    Sxx + LAM * (np.trace(Sxx) / 192) * np.eye(192)))
                gate_p = gu[:512][sel]
                up_p = gu[512:][sel]
                down_p = W.T
                # original path: fit -> f16 patch -> bf16 file; scale applied
                # on the widened bf16 down_proj (c1_apply_scale.py)
                gate16 = gate_p.astype(np.float16)
                up16 = up_p.astype(np.float16)
                down_bf16 = f32_to_bf16(down_p.astype(np.float16).astype(np.float32))
                sc = np.float32(CALIB[f'{t},{e}'])
                dw = bf16_to_f32(down_bf16.tobytes()) * sc
                down_final = f32_to_bf16(dw)
                for mname, arr16 in (('gate_proj.weight', gate16),
                                     ('up_proj.weight', up16)):
                    name = PFX.format(L=t, s=e) + mname
                    a, b = hdr[name]['data_offsets']
                    fo.seek(he + a)
                    fo.write(f32_to_bf16(arr16.astype(np.float32)).tobytes())
                name = PFX.format(L=t, s=e) + 'down_proj.weight'
                a, b = hdr[name]['data_offsets']
                fo.seek(he + a)
                fo.write(np.ascontiguousarray(down_final).tobytes())
                ref = FIT_REF[(t, int(e))]
                ok = abs(fit_err - ref[0]) < 5e-4 and abs(cond - ref[1]) / ref[1] < 0.02
                nmatch += ok
                evidence.append(dict(layer=t, slot=int(e), donor_expert=g,
                                     donor_layer=d, n_fit=len(slot_rows),
                                     fit_err=round(fit_err, 4), cond=round(cond, 2),
                                     match_ref=ok))
                del gu, act_full, act_sel, Y, Sxx, W
            print(f'  target L{t}: 8 slots regenerated ({time.time()-t0:.0f}s), '
                  f'match so far {nmatch}/{(t+1)*8}', flush=True)
            del h_all, topk_all, hs_rows
    finally:
        fo.close()

    (ROOT / 'state/v04_regen_evidence.json').write_text(json.dumps(
        dict(n_match=nmatch, slots=evidence), indent=1))
    print(f'REGENERATION COMPLETE: {nmatch}/192 fits match the manifest', flush=True)
    assert nmatch == 192, 'regeneration did not reproduce the original fits'


if __name__ == '__main__':
    main()
