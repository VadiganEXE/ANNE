"""Generation smoke test: talk to the model (greedy decoding, no KV cache).

Usage: python3 scripts/c2_gen_evidence.py MODEL_DIR [N_TOKENS]
Runs 4 short prompts through greedy decoding, prints prompt+continuation,
saves JSON evidence to state/v04_gen_<dirname>.json and appends to the log.
Run on base AND on the blended output for a side-by-side sanity comparison.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, '.')
from anne_np.runner import Runner

PROMPTS = [
    "The capital of France is",
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot",
    "Write one sentence about the ocean.",
    "The three primary colors are",
]


def main():
    mdir = sys.argv[1]
    ntok = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file('basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated/tokenizer.json')
    r = Runner(mdir)
    results = []
    for p in PROMPTS:
        ids = np.array(tok.encode(p, add_special_tokens=False).ids, np.int64)
        t0 = time.time()
        gen = r.greedy(ids, max_new=ntok)
        text = tok.decode(gen)
        dt = time.time() - t0
        results.append(dict(prompt=p, continuation=text, t=round(dt, 1)))
        print(f"PROMPT {p!r}\n  -> {text!r}  ({dt:.0f}s)", flush=True)
    name = mdir.rstrip('/').split('/')[-1]
    Path(f'state/v04_gen_{name}.json').write_text(json.dumps(dict(
        model=mdir, n_tokens=ntok, samples=results), indent=1))
    print(f'saved state/v04_gen_{name}.json', flush=True)


if __name__ == '__main__':
    main()
