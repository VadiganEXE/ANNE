"""Compare MY router freq per layer vs the ORIGINAL stage-A profile (fingerprint).

Original profile: mixed[:120] (shuffle 1337), top-12 router counts per layer.
If my forward is correct, freq must match closely per layer; divergence
localizes the first broken subsystem.
"""
import gc
import json
import random
import sys

import numpy as np

sys.path.insert(0, '.')
from anne_np.runner import Runner, rmsnorm, P

tp = json.load(open('./cache/20261210-043038-68ca/target_profile.json'))
r = Runner('./basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated')

# rebuild mixed exactly as build_datasets did
from tokenizers import Tokenizer
tok = Tokenizer.from_file('./basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated/tokenizer.json')
seqs = []
for name in ['gsm8k', 'humaneval', 'arc']:
    for line in open(f'./datasets/{name}.jsonl'):
        t = json.loads(line)['text']
        a = np.array(tok.encode(t, add_special_tokens=False).ids, np.int64)[:512]
        if len(a) >= 8:
            seqs.append(a)
random.Random(1337).shuffle(seqs)
prof = seqs[:120]
print(f'profile seqs: {len(prof)}, tokens: {sum(len(s) for s in prof)} (orig: 19688)')

freq = {L: np.zeros(32, np.int64) for L in range(24)}
for s in prof:
    h = r.embed_rows(s)
    for L in range(24):
        cos, sin = r.rope_tables(len(s))
        hn = rmsnorm(h, r.w(P + f'layers.{L}.input_layernorm.weight'))
        if L in r.linear_layers:
            a = r.linear_attn(hn, L)
        else:
            a = r.full_attn(hn, L, cos, sin)
        h = h + a
        hn2 = rmsnorm(h, r.w(P + f'layers.{L}.post_attention_layernorm.weight'))
        # router on hn2 (mlp input)
        logits = hn2 @ r.w(P + f'layers.{L}.mlp.gate.weight').T
        probs = np.exp(logits - logits.max(-1, keepdims=True))
        probs = probs / probs.sum(-1, keepdims=True)
        idx = np.argsort(-probs, 1, kind='stable')[:, :12]
        for e in idx.ravel():
            freq[L][e] += 1
        m = r.moe(hn2, L)
        h = h + m
    # sequence done — keep peak RSS low on the 3.9 GB box
    del h, hn, hn2, a, m, logits, probs, idx
    gc.collect()

print('\nlayer | orig_tokens(mine vs theirs) | freq L1-err | max rel err | corr')
bad = []
for L in range(24):
    of = np.array(tp['layers'][str(L)]['freq'], np.float64)
    mf = freq[L].astype(np.float64)
    l1 = np.abs(of - mf).sum() / of.sum()
    corr = float(np.corrcoef(of, mf)[0, 1])
    relmax = float(np.abs(of - mf).max() / of.max())
    flag = ' <-- DIVERGED' if l1 > 0.05 else ''
    print(f'{L:5d} | {mf.sum():6.0f} vs {of.sum():6.0f} | {l1:.4f} | {relmax:.3f} | {corr:.4f}{flag}')
    if l1 > 0.05:
        bad.append(L)
    if bad and L == bad[0]:
        break
print('\nfirst diverged layer:', bad[0] if bad else 'none — all layers match')
