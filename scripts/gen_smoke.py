#!/usr/bin/env python3
"""Phase B: generation smoke test (greedy, 3 prompts x 10 tokens).

Qualitative 'the model can talk' check plus determinism (two passes on
prompt 1 must decode identically).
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

PROMPTS = [
    "The capital of France is",
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot",
    "Write one sentence about the ocean.",
]


def main():
    tok = Tokenizer.from_file(str(BASE / 'tokenizer.json'))
    r = Runner(str(BASE))
    out_path = STATE / 'gen_baseline.json'
    out = {'model': 'base', 'prompts': []}
    if out_path.exists():
        try:
            out = json.loads(out_path.read_text())
        except json.JSONDecodeError:
            out = {'model': 'base', 'prompts': []}
    done_prompts = {p['prompt'] for p in out['prompts']}
    for p in PROMPTS:
        if p in done_prompts:
            print(f'cached: {p!r}', flush=True)
            continue
        ids = np.asarray(tok.encode(p, add_special_tokens=False).ids, np.int64)
        t0 = time.time()
        gen = r.greedy(ids, max_new=10)
        dt = time.time() - t0
        text = tok.decode(gen)
        out['prompts'].append({'prompt': p, 'completion': text, 'seconds': round(dt, 1)})
        out_path.write_text(json.dumps(out, indent=2))
        print(f"PROMPT {p!r}\n  -> {text!r}  ({dt:.0f}s)", flush=True)
    # determinism: repeat prompt 0 (4 new tokens, two passes)
    ids = np.asarray(tok.encode(PROMPTS[0], add_special_tokens=False).ids, np.int64)
    g1 = r.greedy(ids, max_new=4)
    g2 = r.greedy(ids, max_new=4)
    out['deterministic'] = bool(np.array_equal(np.asarray(g1), np.asarray(g2)))
    print('deterministic:', out['deterministic'])
    out_path.write_text(json.dumps(out, indent=2))
    print('GEN SMOKE COMPLETE')


if __name__ == '__main__':
    main()
