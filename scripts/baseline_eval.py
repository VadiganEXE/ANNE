#!/usr/bin/env python3
"""Phase B: baseline NLL — resumable per sequence.

Set A (gate metric): the standing 48-sequence eval set (datasets/eval_seqs.npy).
Set B (per-domain): 8 held-out sequences per calibration domain, excluding the
capture-selected rows (capture's RandomState(7) picks replicated exactly), for
per-domain base-vs-candidate comparison later.

Computation is identical to anne_np.runner.Runner.nll (forward + logZ per
sequence, mean over sequences); results append to state/run5/nll_progress.jsonl
so interrupted runs resume with no recomputation.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path('/home/z/my-project/ANNE')
sys.path.insert(0, str(ROOT))
from anne_np.runner import Runner  # noqa: E402

BASE = ROOT / 'basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated'
STATE = ROOT / 'state/run5'
PROG = STATE / 'nll_progress.jsonl'
DOM = STATE / 'domain_eval.json'
DOMAINS = ('gsm8k', 'humaneval', 'arc', 'wikitext')


def build_domain_set():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(BASE / 'tokenizer.json'))
    r = np.random.RandomState(7)   # replicate c1_capture.load_capture_seqs picks
    picks = {}
    for name in DOMAINS:
        rows = [json.loads(l)['text'] for l in open(ROOT / f'datasets/{name}.jsonl')]
        picks[name] = set(r.choice(len(rows), 16, replace=False).tolist())
    eval_lists = [np.asarray(a).tolist() for a in
                  np.load(ROOT / 'datasets/eval_seqs.npy', allow_pickle=True)]
    out = {}
    rng = np.random.RandomState(2026)
    for name in DOMAINS:
        rows = [json.loads(l)['text'] for l in open(ROOT / f'datasets/{name}.jsonl')]
        cand = [i for i in range(len(rows)) if i not in picks[name]]
        rng.shuffle(cand)
        chosen = []
        for i in cand:
            ids = tok.encode(rows[i], add_special_tokens=False).ids[:512]
            if len(ids) < 16 or ids in eval_lists:
                continue
            chosen.append({'row': int(i), 'ids': ids})
            if len(chosen) == 8:
                break
        out[name] = chosen
    DOM.write_text(json.dumps(
        {'seed': 2026, 'excluded_capture_seed': 7, 'domains': out}, indent=1))
    return out


def main():
    STATE.mkdir(parents=True, exist_ok=True)
    if not DOM.exists():
        build_domain_set()
        print('domain eval set built')
    dom = json.loads(DOM.read_text())['domains']

    runner = Runner(str(BASE))
    jobs = []
    eval48 = [np.asarray(a) for a in
              np.load(ROOT / 'datasets/eval_seqs.npy', allow_pickle=True)][:48]
    for i, ids in enumerate(eval48):
        jobs.append(('eval48', i, np.asarray(ids, np.int64)))
    for name in DOMAINS:
        for j, rec in enumerate(dom[name]):
            jobs.append((f'dom:{name}', j, np.asarray(rec['ids'], np.int64)))

    done = set()
    if PROG.exists():
        for line in PROG.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r['set'], r['index']))
    remaining = [(s, i, a) for (s, i, a) in jobs if (s, i) not in done]
    print(f'{len(jobs)} total jobs, {len(done)} done, {len(remaining)} remaining', flush=True)

    with open(PROG, 'a') as f:
        for k, (s, i, ids) in enumerate(remaining, 1):
            t0 = time.time()
            h = runner.forward(ids)
            v = float(runner.logZ_targets(h[:-1], ids[1:]).mean())
            rec = {'set': s, 'index': i, 'nll': v, 'tokens': int(len(ids)),
                   'seconds': round(time.time() - t0, 1)}
            f.write(json.dumps(rec) + '\n')
            f.flush()
            print(f"[{k}/{len(remaining)}] {s}[{i}] nll={v:.4f} "
                  f"({rec['seconds']}s, {len(ids)} toks)", flush=True)

    results = {}
    for line in PROG.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            results.setdefault(r['set'], []).append((r['index'], r['nll']))
    summary = {}
    for s, vals in sorted(results.items()):
        vals.sort()
        summary[s] = {'n': len(vals), 'mean_nll': round(float(np.mean([v for _, v in vals])), 6)}
    if summary.get('eval48', {}).get('n') == 48:
        digest = hashlib.sha256()
        for ids in eval48:
            digest.update(np.asarray(ids, np.int64).tobytes())
        summary['eval48']['set_sha256'] = digest.hexdigest()
        summary['model_sha256'] = ('bb167bbb2ff4e180c64448f2b71d44fc4f0f8916'
                                   'de745d5e6f9cb01c931d3fa6')
        summary['runner'] = ('anne_np.runner numpy fp32; BF16 weights widened then '
                             'F16-rounded at read (identical for base and candidate)')
        summary['gate'] = ('candidate mean NLL <= base + 0.01 on eval48 '
                           '(scripts/c1_verify_checkpoint.py)')
        (STATE / 'baseline_nll.json').write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
        print('BASELINE NLL COMPLETE')


if __name__ == '__main__':
    main()
