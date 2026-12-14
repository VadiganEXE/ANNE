#!/usr/bin/env python3
"""Phase B: ARC multiple-choice benchmark — resumable.

Deterministic 100-question subset of datasets/arc.jsonl. Each question is
formatted as 'question + options + Answer:' and the four option letters are
scored at the final position with a single forward pass (letter cloze
scoring). Prediction = argmax logP(letter). Resumable per question.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path('/home/z/my-project/ANNE')
sys.path.insert(0, str(ROOT))
from anne_np.runner import Runner  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

BASE = ROOT / 'basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated'
STATE = ROOT / 'state/run5'
PROG = STATE / 'arc2_progress.jsonl'
NQ = 60
FEWSHOT_N = 2


def parse_rows():
    rows = [json.loads(l)['text'] for l in open(ROOT / 'datasets/arc.jsonl')]
    keep = []
    for text in rows:
        idx = text.rfind('Answer:')
        if idx < 0:
            continue
        # keep the 'Answer:' marker; the letter follows it as ' A'/' B'/... in
        # the source text ('Answer: B' tokenizes as [.., 'Answer', ':', ' B'])
        prompt = text[:idx].rstrip() + '\nAnswer:'
        ans = text[idx + len('Answer:'):].strip()
        if ans in ('A', 'B', 'C', 'D'):
            keep.append((prompt, ans))
    return keep


def main():
    STATE.mkdir(parents=True, exist_ok=True)
    rows = parse_rows()
    sel = np.random.RandomState(20261214).choice(len(rows), 100, replace=False)
    subset = set(int(x) for x in sel[:NQ])
    # 2-shot prefix: original rows (already in exact '...Answer: X' format),
    # taken deterministically from OUTSIDE the evaluated subset
    fewshot = []
    for i in range(len(rows) - 1, -1, -1):
        if i not in subset and len(fewshot) < FEWSHOT_N:
            fewshot.append(rows[i][0] + ' ' + rows[i][1])
    prefix = ('\n\n'.join(fewshot) + '\n\n') if fewshot else ''
    tok = Tokenizer.from_file(str(BASE / 'tokenizer.json'))
    letters = {}
    for L in 'ABCD':
        ids = tok.encode(f' {L}', add_special_tokens=False).ids
        assert len(ids) == 1, f'letter {L} is not single token: {ids}'
        letters[L] = ids[0]

    done = {}
    if PROG.exists():
        for line in PROG.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r['q']] = r

    runner = Runner(str(BASE))
    todo = [q for q in range(NQ) if q not in done]
    print(f'{NQ} questions, {len(done)} done, {len(todo)} remaining', flush=True)
    letter_ids = np.asarray([letters[L] for L in 'ABCD'], np.int64)
    with open(PROG, 'a') as f:
        for k, q in enumerate(todo, 1):
            t0 = time.time()
            prompt, ans = rows[sel[q]]
            full = prefix + prompt
            ids = np.asarray(tok.encode(full, add_special_tokens=False).ids, np.int64)
            h = runner.forward(ids)
            last = np.repeat(h[-1:], 4, axis=0)   # one pass scores all 4 letters
            lp = runner.logZ_targets(last, letter_ids)
            lps = {L: float(lp[j]) for j, L in enumerate('ABCD')}
            pred = max(lps, key=lps.get)
            rec = {'q': q, 'row': int(sel[q]), 'answer': ans, 'pred': pred,
                   'correct': pred == ans, 'logprobs': {L: round(v, 4) for L, v in lps.items()},
                   'tokens': int(len(ids)), 'seconds': round(time.time() - t0, 1)}
            f.write(json.dumps(rec) + '\n')
            f.flush()
            print(f"[{k}/{len(todo)}] q{q} ans={ans} pred={pred} "
                  f"{'OK' if rec['correct'] else 'MISS'} ({rec['seconds']}s)", flush=True)

    recs = [json.loads(l) for l in PROG.read_text().splitlines() if l.strip()]
    if len(recs) >= NQ:
        acc = sum(r['correct'] for r in recs) / len(recs)
        by = {}
        for r in recs:
            by.setdefault(r['answer'], [0, 0])
            by[r['answer']][0] += int(r['correct'])
            by[r['answer']][1] += 1
        out = {
            'benchmark': 'ARC letter-cloze MC, 2-shot (datasets/arc.jsonl)',
            'n': len(recs), 'accuracy': round(acc, 4),
            'by_answer': {k: f'{a}/{b}' for k, (a, b) in sorted(by.items())},
            'subset_seed': 20261214, 'fewshot_examples': FEWSHOT_N,
            'zeroshot_note': 'zero-shot measured at 0.115 (n=26) in '
                             'state/run5/arc_zeroshot_progress.jsonl - near chance; '
                             '2-shot used as the regression-sensitive benchmark',
            'model_sha256': 'bb167bbb2ff4e180c64448f2b71d44fc4f0f8916de745d5e6f9cb01c931d3fa6',
            'note': 'letter cloze scoring; chance = 0.25',
        }
        (STATE / 'arc_2shot_baseline.json').write_text(json.dumps(out, indent=2))
        print(json.dumps(out, indent=2))
        print('ARC BASELINE COMPLETE')


if __name__ == '__main__':
    main()
