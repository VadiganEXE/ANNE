"""Phase C: paired activation capture for ERA + layer compat + router analysis.

64 sequences (16 per domain: gsm8k, humaneval, arc, wikitext), same token ids
through target (local base, verified runner) and donor (streamed, verified
runner). Single pass per model; per-layer statistics are written to
state/capture/{target,donor}/L{L}.npz immediately, then dropped.

Capture points per layer (identical functional position in both models):
  X = MoE input  (target: post_attention_layernorm(h); donor: mlp-hc mixed2)
  h = residual stream entering the MoE block (target: h; donor: hyper_in2)
  router logits at X
Per-layer outputs (fp32):
  Sxx=X^T X, Sxh=X^T h, Sxl=X^T logits... (kept minimal: Sxx, Sxh, means, N)
  per-domain selection counts (top-k), routing entropy
  4096-token retained samples of X and h for held-out alignment error
"""
import json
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

from anne.config import cfg
from anne.capture_manifest import (CAPTURE_SCHEMA_VERSION, SAMPLE_INDEX_SEED,
                                   capture_file_valid, manifests_compatible)
cfg.load_token()
CAP = ROOT / 'state/capture'
BASE = Path(cfg.base_model_path) if cfg.base_model_path else ROOT / 'basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated'
REPO = cfg.donor_repo or 'nokeepai/Qwen4-35B-A3B-Unbound'
TOKF = cfg.hf_token
SAMPLE_TOKENS = 8192


def load_capture_seqs(n_per_domain=16, seed=7):
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(BASE / 'tokenizer.json'))
    ds = {
        'gsm8k': [json.loads(l)['text'] for l in open(ROOT / 'datasets/gsm8k.jsonl')],
        'humaneval': [json.loads(l)['text'] for l in open(ROOT / 'datasets/humaneval.jsonl')],
        'arc': [json.loads(l)['text'] for l in open(ROOT / 'datasets/arc.jsonl')],
        'wikitext': [json.loads(l)['text'] for l in open(ROOT / 'datasets/wikitext.jsonl')],
    }
    r = np.random.RandomState(seed)
    seqs, doms = [], []
    for name, texts in ds.items():
        pick = r.choice(len(texts), n_per_domain, replace=False)
        for i in pick:
            ids = tk.encode(texts[int(i)], add_special_tokens=False).ids
            if len(ids) >= 16:
                seqs.append(np.array(ids[:512], np.int64))
                doms.append(name)
    return seqs, doms


def _dump_layer(npz, X, h, logits, dom_of_token, topk_n, contrib=None, dom_contrib=None):
    """Write one layer's capture file (contrib: per-expert weighted output
    contribution; dom_contrib: the same split by calibration domain)."""
    N = X.shape[0]
    Sxx = np.asarray(X.T @ X, np.float32)
    Sxh = np.asarray(X.T @ h, np.float32)
    probs = np.exp(logits - logits.max(-1, keepdims=True))
    probs = probs / probs.sum(-1, keepdims=True)
    ent = -(probs * np.log(probs + 1e-12)).sum(-1)
    n_dom = int(dom_of_token.max()) + 1
    n_exp = logits.shape[1]
    topk = np.argsort(-probs, 1, kind='stable')[:, :topk_n]
    sel = np.zeros((n_dom, n_exp), np.int64)
    for d in range(n_dom):
        m = dom_of_token == d
        for e in range(n_exp):
            sel[d, e] = int((topk[m] == e).sum())
    keep = min(SAMPLE_TOKENS, N)
    idx = np.random.RandomState(SAMPLE_INDEX_SEED).choice(N, keep, replace=False)
    # disk budget: hs is the dominant term (donor: 4-stream 8192-wide).
    # Cap hs rows at HS_TOKENS (2048); regression fits fine at 2048 samples
    # (Xs keeps 4096). Roughly halves per-layer disk on the donor side.
    hkeep = min(2048, keep)
    hidx = idx[:hkeep] if hkeep < keep else idx
    extra = {}
    if contrib is not None:
        extra['contribution_l2_sum'] = np.asarray(contrib, np.float64)
    if dom_contrib is not None:
        extra['dom_contribution_l2_sum'] = np.asarray(dom_contrib, np.float64)
    npz = Path(npz)
    tmp = npz.with_name(npz.name + '.tmp.npz')
    np.savez_compressed(
        tmp,
        mu_x=X.mean(0), mu_h=h.mean(0), N=N,
        Xs=X[idx].astype(np.float16), hs=h[hidx].astype(np.float16),
        sample_indices=idx.astype(np.int32),
        router_probs=probs.astype(np.float16), entropy=ent.astype(np.float32),
        sel_counts=sel, topk=topk.astype(np.int16),
        dom_of_token=dom_of_token.astype(np.int8), **extra)
    tmp.replace(npz)
    return dict(N=N, mean_ent=float(ent.mean()))


def _write_capture_manifest(out, seqs, doms, model_identity):
    import hashlib
    digest = hashlib.sha256()
    for ids in seqs:
        digest.update(np.asarray([len(ids)], dtype='<u8').tobytes())
        digest.update(np.asarray(ids, dtype='<i8').tobytes())
    payload = {
        'token_fingerprint': digest.hexdigest(),
        'sequence_count': len(seqs),
        'token_count': int(sum(len(x) for x in seqs)),
        'domains': sorted(set(doms)),
        'capture_schema_version': CAPTURE_SCHEMA_VERSION,
        'sample_seed': 7,
        'sample_count': min(SAMPLE_TOKENS, int(sum(len(x) for x in seqs))),
        'sample_index_seed': SAMPLE_INDEX_SEED,
        'model_identity': model_identity,
    }
    (out / 'capture_manifest.json').write_text(json.dumps(payload, indent=2))
    return payload


def capture_target(seqs, doms, on_layer=None):
    """One pass, per-layer npz. Mirrors BR.Runner.forward exactly."""
    out = CAP / 'target'
    out.mkdir(parents=True, exist_ok=True)
    base_file = BASE / 'model.safetensors'
    base_stat = base_file.stat()
    manifest_path = out / 'capture_manifest.json'
    old_manifest = {}
    if manifest_path.exists():
        try:
            old_manifest = json.loads(manifest_path.read_text())
        except (OSError, json.JSONDecodeError):
            old_manifest = {}
    new_manifest = _write_capture_manifest(
        out, seqs, doms,
        f"{base_file.resolve()}:{base_stat.st_size}:{base_stat.st_mtime_ns}"
    )
    if not manifests_compatible(old_manifest, new_manifest):
        for old_capture in out.glob('L*.npz'):
            old_capture.unlink()
        ck_dir = CAP / 'target_ckpt'
        if ck_dir.exists():
            for old_ckpt in ck_dir.glob('emb_*.npz'):
                old_ckpt.unlink()
    r = BR.Runner(str(BASE))
    dom_names = sorted(set(doms))
    dom_of_seq = np.array([dom_names.index(d) for d in doms])

    # concatenated state per layer: build token-aligned lists
    per_layer_X = [[] for _ in range(r.L)]
    per_layer_h = [[] for _ in range(r.L)]
    per_layer_logits = [[] for _ in range(r.L)]
    dom_of_token = np.concatenate([
        np.full(len(s), dom_of_seq[i], np.int8) for i, s in enumerate(seqs)])
    rope_cache = {}

    emb = [r.embed_rows(s) for s in seqs]
    # resumable: post-layer hidden-state checkpoints (ragged fp16, same
    # convention as the donor side); resume after the newest layer that has
    # BOTH a valid capture npz and a state checkpoint.
    ck = CAP / 'target_ckpt'
    ck.mkdir(parents=True, exist_ok=True)

    token_count = int(sum(len(x) for x in seqs))
    expected_count = min(SAMPLE_TOKENS, token_count)
    def _npz_ok(p):
        return capture_file_valid(p, token_count, expected_count)

    start = -1
    for L in range(r.L):
        ckpt = ck / f'emb_{L}.npz'
        if _npz_ok(out / f'L{L}.npz') and ckpt.exists():
            try:
                with np.load(ckpt, allow_pickle=False) as state:
                    valid_state = ('ragged' in state.files and 'lens' in state.files
                                   and np.array_equal(state['lens'], np.asarray([len(x) for x in seqs], np.int32))
                                   and state['ragged'].shape[0] == token_count)
            except (OSError, ValueError, KeyError):
                valid_state = False
            if valid_state:
                start = L
    if start >= 0 and not all(_npz_ok(out / f'L{L}.npz") for L in range(start + 1)):
        start = -1
        for old_ckpt in ck.glob('emb_*.npz'):
            old_ckpt.unlink()
    if start >= 0:
        c = np.load(ck / f'emb_{start}.npz')
        ragged, lens = c['ragged'].astype(np.float32), c['lens']
        off = 0
        for i in range(len(seqs)):
            T = int(lens[i])
            emb[i] = ragged[off:off + T]
            off += T
        for old in range(start):
            p = ck / f'emb_{old}.npz'
            if p.exists():
                p.unlink()
        print(f'  target: resuming after L{start} (ckpt '
              f'{ragged.nbytes/1e6:.0f}MB)', flush=True)
    for L in range(start + 1, r.L):
        t0 = time.time()
        for i, ids in enumerate(seqs):
            T = len(ids)
            if T not in rope_cache:
                rope_cache[T] = BR.Runner.rope_tables(T)
            cos, sin = rope_cache[T]
            h = emb[i]
            hn = rmsnorm(h, r.w(f'{BP}layers.{L}.input_layernorm.weight'))
            if L in r.linear_layers:
                a = r.linear_attn(hn, L)
            else:
                a = r.full_attn(hn, L, cos, sin)
            h = h + a
            X = rmsnorm(h, r.w(f'{BP}layers.{L}.post_attention_layernorm.weight'))
            per_layer_X[L].append(X)
            per_layer_h[L].append(h)
            # router logits only (need weights; compute directly)
            pre = f'{BP}layers.{L}.mlp.'
            logits = X @ r.w(pre + 'gate.weight').T
            per_layer_logits[L].append(logits)
            # MoE consume and update emb[i] (h updated by full moe incl shared)
            emb[i] = h + r.moe(X, L)
        X = np.concatenate(per_layer_X[L])
        h_ = np.concatenate(per_layer_h[L])
        lg = np.concatenate(per_layer_logits[L])
        info = _dump_layer(out / f'L{L}.npz', X, h_, lg, dom_of_token, r.topk)
        per_layer_X[L] = None
        per_layer_h[L] = None
        per_layer_logits[L] = None
        # post-layer state checkpoint (only the latest is kept)
        ragged = np.concatenate([e for e in emb])
        lens = np.array([len(e) for e in emb], np.int32)
        tmp = ck / f'emb_{L}.npz.new.npz'
        np.savez(tmp, ragged=ragged.astype(np.float16), lens=lens)
        tmp.replace(ck / f'emb_{L}.npz')
        for old in range(L):
            p = ck / f'emb_{old}.npz'
            if p.exists():
                p.unlink()
        if on_layer:
            on_layer(L, 'target', info)
        else:
            print(f'  target L{L}: N={info["N"]} ent={info["mean_ent"]:.3f} '
                  f'({time.time()-t0:.1f}s)', flush=True)


def capture_donor(seqs, doms, on_layer=None):
    """One pass through the donor with capture at mlp-hc points."""
    out = CAP / 'donor'
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / 'capture_manifest.json'
    old_manifest = {}
    if manifest_path.exists():
        try:
            old_manifest = json.loads(manifest_path.read_text())
        except (OSError, json.JSONDecodeError):
            old_manifest = {}
    index_stat = (ROOT / 'donor_index.json').stat()
    new_manifest = _write_capture_manifest(
        out, seqs, doms,
        f"{REPO}:{index_stat.st_size}:{index_stat.st_mtime_ns}"
    )
    if not manifests_compatible(old_manifest, new_manifest):
        ck_dir = CAP / 'donor_ckpt'
        if ck_dir.exists():
            for old_ckpt in ck_dir.glob('H_*.npz'):
                old_ckpt.unlink()
        for old_capture in out.glob('L*.npz'):
            old_capture.unlink()
    if not TOKF:
        raise RuntimeError('HF token missing; set HF_TOKEN or create Hf.txt')
    s = DonorStreamer(REPO, ROOT / 'donor_index.json', token=TOKF,
                      cache_dir=ROOT / 'state/donor_hdrs')
    dm = DR.DonorModel(s)
    fetcher = DR.PleRowFetcher(s, dm.ple_mult, dm.ple_hs, dm.ple_ho)
    rows = fetcher.needed_rows(seqs)
    # disk cache of the ngram rows: 107K rows x 256B, saves ~11 min re-fetch
    cache = CAP / 'ple_rows.npz'
    need = set(int(x) for x in rows)
    rmap = {}
    if cache.exists():
        c = np.load(cache)
        have = c['row_ids']
        tab = c['rows']
        m = {int(r): i for i, r in enumerate(have)}
        for r in need:
            if r in m:
                rmap[r] = tab[m[r]]
        print(f'ple cache hit: {len(rmap)}/{len(need)}', flush=True)
    missing = np.array(sorted(need - set(rmap)), np.int64)
    if len(missing):
        got = fetcher.fetch(missing, on_progress=lambda d, t:
            print(f'  ple rows {d}/{t} ({d/max(t,1)*100:.0f}%)', flush=True)
            if d % 20000 == 0 else None)
        rmap.update(got)
        ids = np.array(sorted(rmap), np.int64)
        np.savez(cache, row_ids=ids,
                 rows=np.stack([rmap[int(r)] for r in ids]))
    print(f'donor PLE rows ready: {len(rmap)} unique', flush=True)

    dom_names = sorted(set(doms))
    dom_of_seq = np.array([dom_names.index(d) for d in doms])
    dom_of_token = np.concatenate([
        np.full(len(s_), dom_of_seq[i], np.int8) for i, s_ in enumerate(seqs)])

    per_layer_X = [[] for _ in range(40)]
    per_layer_h = [[] for _ in range(40)]
    per_layer_logits = [[] for _ in range(40)]

    # re-implement the forward loop with capture (mirrors DonorModel.forward)
    # embeddings gathered in parallel across sequences (per-run range reads
    # are small; serial gather was the earlier stall)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(16) as tp:
        h_list = list(tp.map(s.embed_rows, [np.asarray(x, np.int64) for x in seqs]))
    maxT = max(x.shape[0] for x in h_list)
    H = np.zeros((len(seqs), maxT, 4, 2048), np.float32)
    for i, hh in enumerate(h_list):
        H[i, :hh.shape[0]] = hh.reshape(hh.shape[0], 1, 2048)

    ck = CAP / 'donor_ckpt'
    ck.mkdir(exist_ok=True)
    # resume scan: find the highest layer with BOTH its dump and checkpoint;
    # layers below it either have dumps already or are dead weight to redo.
    # (Fixes the old flaw where deleted older checkpoints forced recompute.)
    token_count = int(sum(len(x) for x in seqs))
    expected_count = min(SAMPLE_TOKENS, token_count)
    last_ok = -1
    for L in range(40):
        capture_ok = capture_file_valid(out / f'L{L}.npz', token_count, expected_count)
        checkpoint = ck / f'H_{L}.npz'
        checkpoint_ok = False
        if capture_ok and checkpoint.exists():
            try:
                with np.load(checkpoint, allow_pickle=False) as state:
                    checkpoint_ok = ('ragged' in state.files and 'lens' in state.files
                                     and np.array_equal(state['lens'], np.asarray([len(x) for x in seqs], np.int32))
                                     and state['ragged'].shape[0] == token_count * 4 * 2048)
            except (OSError, ValueError, KeyError):
                checkpoint_ok = False
        if capture_ok and checkpoint_ok:
            last_ok = L
    if last_ok >= 0 and not all(capture_file_valid(out / f'L{L}.npz', token_count, expected_count)
                                for L in range(last_ok + 1)):
        last_ok = -1
        for old_ckpt in ck.glob('H_*.npz'):
            old_ckpt.unlink()
    if last_ok >= 0:
        L = last_ok
        c = np.load(ck / f'H_{L}.npz')
        H = np.zeros((len(seqs), maxT, 4, 2048), np.float32)
        if 'ragged' in c.files:
            ragged, lens = c['ragged'], c['lens']
            ragged = ragged.astype(np.float32)
            off = 0
            for i in range(len(seqs)):
                T = int(lens[i])
                H[i, :T] = ragged[off:off + T].reshape(T, 4, 2048)
                off += T
            sz = ragged.nbytes
        else:                      # v1 format: padded (64, maxT, 4, 2048)
            H[:] = c['H'].astype(np.float32)
            sz = c['H'].nbytes
        print(f'  donor: resuming after L{L} (ckpt {sz/1e6:.0f}MB)', flush=True)
        start = last_ok + 1
        # one-time: drop any older-layer checkpoints (only latest matters)
        for old in range(last_ok):
            p = ck / f'H_{old}.npz'
            if p.exists():
                p.unlink()
    else:
        start = 0
    for L in range(start, 40):
        t0 = time.time()
        if L == 1:
            H = dm._apply_ple(H, seqs, rmap)
        is_lin = dm._is_linear(L)
        att = DR.LinearAttn(s, L) if is_lin else DR.FullAttn(s, L)
        moe = DR.MoE(s, L, full_fetch=True)   # selection-first parallel fetch
        att_hc = DR.GatedResidual(s, L, 'attn')
        moe_hc = DR.GatedResidual(s, L, 'mlp')
        # per-seq attention/hyper-connections (state-dependent), then ONE
        # batched MoE call for the whole layer (one expert fetch per layer,
        # not per sequence — per-seq MoE calls re-fetched ~5GB/layer)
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
        cap = {}
        X = np.concatenate([st[0] for st in states])       # (N,2048) MoE input
        m = moe(X, capture=cap)                            # one batched call
        # discovery stats: weighted per-expert output contribution, split by
        # calibration domain (donor side only; target capture passes None)
        en = cap['expert_norms']                           # (N,8) weighted ||y_e||
        dom_contrib = np.zeros((len(dom_names), 256), np.float64)
        for d in range(len(dom_names)):
            msk = dom_of_token == d
            if msk.any():
                np.add.at(dom_contrib[d], cap['topk_idx'][msk].reshape(-1),
                          en[msk].reshape(-1))
        # split outputs back per sequence and write the residual update
        off = 0
        for i in range(len(seqs)):
            T = h_list[i].shape[0]
            mixed2, hyper_in2, inj2 = states[i]
            mi = m[off:off + T]
            x = hyper_in2 + (inj2[:, :, None] * mi[:, None, :]).reshape(T, 8192)
            H[i, :T] = x.reshape(T, 4, 2048)
            per_layer_X[L].append(mixed2)
            per_layer_h[L].append(hyper_in2)
            off += T
        per_layer_logits[L].append(cap['router_logits'])
        X = np.concatenate(per_layer_X[L])
        h_ = np.concatenate(per_layer_h[L])
        lg = np.concatenate(per_layer_logits[L])
        existing = out / f'L{L}.npz'
        expected_indices = np.random.RandomState(SAMPLE_INDEX_SEED).choice(
            X.shape[0], min(SAMPLE_TOKENS, X.shape[0]), replace=False
        )
        capture_is_current = False
        if existing.exists():
            with np.load(existing, allow_pickle=False) as previous:
                capture_is_current = (
                    "sample_indices" in previous.files
                    and np.array_equal(previous["sample_indices"], expected_indices)
                )
                if capture_is_current:
                    info = dict(N=int(previous["N"]),
                                mean_ent=float(previous["entropy"].mean()))
        if not capture_is_current:
            info = _dump_layer(existing, X, h_, lg, dom_of_token, 8,
                               contrib=cap['contribution_l2_sum'],
                               dom_contrib=dom_contrib)
        per_layer_X[L] = None
        per_layer_h[L] = None
        per_layer_logits[L] = None
        del att, moe, att_hc, moe_hc, states
        import gc; gc.collect()   # layer weights freed; return pages before next layer
        # post-layer ragged checkpoint: concatenated real tokens only
        # (163MB fp16 vs 409MB padded) — rebuild needs lens to re-scatter.
        # NOTE: np.savez appends '.npz' unless the name already ends with it,
        # so the temp name must end in .npz for replace() to find it.
        ragged = np.concatenate([H[i, :h_list[i].shape[0]] for i in range(len(seqs))])
        lens = np.array([h_list[i].shape[0] for i in range(len(seqs))], np.int32)
        tmp = ck / f'H_{L}.npz.new.npz'
        np.savez(tmp, ragged=ragged.astype(np.float16), lens=lens)
        tmp.replace(ck / f'H_{L}.npz')
        # only the latest checkpoint is ever needed for resume
        for old in range(L):
            p = ck / f'H_{old}.npz'
            if p.exists():
                p.unlink()
        print(f'  donor L{L}: N={info["N"]} ent={info["mean_ent"]:.3f} '
              f'({time.time()-t0:.1f}s, {s.bytes_read/1e9:.2f} GB)', flush=True)


def main():
    seqs, doms = load_capture_seqs()
    print(f'capture set: {len(seqs)} seqs / {sum(len(s) for s in seqs)} tokens')
    print('domains:', {d: doms.count(d) for d in sorted(set(doms))}, flush=True)
    CAP.mkdir(parents=True, exist_ok=True)
    np.save(CAP / 'seqs.npy', np.array(seqs, dtype=object), allow_pickle=True)
    json.dump({'doms': doms}, open(CAP / 'doms.json', 'w'))

    which = sys.argv[1] if len(sys.argv) > 1 else 'both'
    if which in ('target', 'both'):
        capture_target(seqs, doms)
    if which in ('donor', 'both'):
        capture_donor(seqs, doms)


if __name__ == '__main__':
    main()
