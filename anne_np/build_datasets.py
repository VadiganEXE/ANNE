"""Rebuild the three eval datasets from public HF sources + eval protocol.

Original run (evidence logs): 8756 seqs = gsm8k train 7473 + HumanEval 164
+ ARC-Challenge train 1119. Eval set: shuffle(all, Random(1337)) [120:168],
max_seq_len 512, tokenizer = base tokenizer.json, add_special_tokens=False.

Text formats (stated in report; internally consistent for base-vs-output):
  gsm8k: question + '\n' + answer
  humaneval: prompt + canonical_solution
  arc: question + options + 'Answer: ' + answerKey
"""
import json
import random
import sys
import urllib.request
from pathlib import Path

import numpy as np

DS = Path('./datasets')
DS.mkdir(exist_ok=True)
TOK = './basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated/tokenizer.json'
HF = 'https://huggingface.co/datasets'


def fetch(url, dest):
    if Path(dest).exists() and Path(dest).stat().st_size > 1000:
        return dest
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, 'wb') as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
    return dest


def texts():
    import pyarrow.parquet as pq
    out = []
    # gsm8k train (7473)
    f = fetch(f'{HF}/openai/gsm8k/resolve/main/main/train-00000-of-00001.parquet', DS / 'gsm8k.parquet')
    t = pq.read_table(f).to_pylist()
    assert len(t) == 7473, len(t)
    out += ['gsm8k', [r['question'] + '\n' + r['answer'] for r in t]]
    # humaneval (164)
    f = fetch(f'{HF}/openai/openai_humaneval/resolve/main/openai_humaneval/test-00000-of-00001.parquet', DS / 'humaneval.parquet')
    t = pq.read_table(f).to_pylist()
    assert len(t) == 164, len(t)
    out += ['humaneval', [r['prompt'] + r['canonical_solution'] for r in t]]
    # arc challenge train (1119)
    f = fetch(f'{HF}/allenai/ai2_arc/resolve/main/ARC-Challenge/train-00000-of-00001.parquet', DS / 'arc.parquet')
    t = pq.read_table(f).to_pylist()
    assert len(t) == 1119, len(t)
    def arc_text(r):
        labels = r['choices']['label']
        texts_ = r['choices']['text']
        opts = '\n'.join(f'{l}. {x}' for l, x in zip(labels, texts_))
        i = labels.index(r['answerKey'])
        return r['question'] + '\n' + opts + '\nAnswer: ' + labels[i]
    out += ['arc', [arc_text(r) for r in t]]
    return out


def main():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOK)
    groups = texts()
    it = iter(groups)
    pairs = list(zip(it, it))  # [name, list, name, list] -> pairs
    all_seqs = []
    for name, lst in pairs:
        # save jsonl
        with open(DS / f'{name}.jsonl', 'w') as f:
            for x in lst:
                f.write(json.dumps({'text': x}) + '\n')
        ids = [np.array(tok.encode(x, add_special_tokens=False).ids, np.int64)[:512] for x in lst]
        ids = [a for a in ids if len(a) >= 8]
        ntok = sum(len(a) for a in ids)
        print(f'{name}: {len(ids)} seqs / {ntok} tokens (kept >=8)')
        all_seqs += ids
    print(f'total: {len(all_seqs)} seqs')
    mixed = list(all_seqs)
    random.Random(1337).shuffle(mixed)
    eval_seqs = mixed[120:120 + 48]
    np.save(DS / 'eval_seqs.npy', np.array([a for a in eval_seqs], dtype=object), allow_pickle=True)
    lens = [len(a) for a in eval_seqs]
    print(f'eval set: 48 seqs, len min/mean/max = {min(lens)}/{sum(lens)/48:.0f}/{max(lens)}')


if __name__ == '__main__':
    main()
