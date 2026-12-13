#!/bin/bash
# Full v0.4 rebuild chain: base download -> capture caches -> regen -> blend -> gate -> upload
# Every step idempotent and logged. Run from anne_github/.
set -u
cd /home/z/my-project/anne_github
PY=/home/z/.venv/bin/python
SYS=python3

echo "[1/6] base download"
cp /home/z/my-project/anne_repo/Hf.txt ./Hf.txt
bash scripts/dl_base.sh >> logs/dl_base5.log 2>&1
sz=$(stat -c %s basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated/model.safetensors)
[ "$sz" = "3776699672" ] && echo "BASE OK ($sz)" || { echo "BASE FAIL ($sz)"; exit 1; }

echo "[2/6] capture seqs"
if [ ! -s state/capture/seqs.npy ]; then
  $PY - <<'PYEOF'
import json
import numpy as np
from pathlib import Path
ROOT = Path('/home/z/my-project/anne_github')
BASE = ROOT / 'basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated'
from tokenizers import Tokenizer
tk = Tokenizer.from_file(str(BASE / 'tokenizer.json'))
ds = {
    'gsm8k': [json.loads(l)['text'] for l in open(ROOT / 'datasets/gsm8k.jsonl')],
    'humaneval': [json.loads(l)['text'] for l in open(ROOT / 'datasets/humaneval.jsonl')],
    'arc': [json.loads(l)['text'] for l in open(ROOT / 'datasets/arc.jsonl')],
    'wikitext': [json.loads(l)['text'] for l in open(ROOT / 'datasets/wikitext.jsonl')],
}
r = np.random.RandomState(7)
seqs, doms = [], []
for name, texts in ds.items():
    pick = r.choice(len(texts), 16, replace=False)
    for i in pick:
        ids = tk.encode(texts[int(i)], add_special_tokens=False).ids
        if len(ids) >= 16:
            seqs.append(np.array(ids[:512], np.int64))
            doms.append(name)
np.save(ROOT / 'state/capture/seqs.npy', np.array(seqs, dtype=object), allow_pickle=True)
json.dump({'doms': doms}, open(ROOT / 'state/capture/doms.json', 'w'))
print('seqs saved:', len(seqs))
PYEOF
else echo "seqs cached"; fi

echo "[3/6] ple rows"
[ -s state/capture/ple_rows.npz ] || $PY -u scripts/c2_ple_cache.py >> logs/c2_ple_cache2.log 2>&1

echo "[4/6] regen 192/192"
cp basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated/model.safetensors output/Qwen3.5-2B-MoE-A1.3B-abliterated-ANNE/model.safetensors
$SYS -u -W ignore scripts/c2_regen_v031.py > logs/c2_regen3.log 2>&1
grep -q "192/192" logs/c2_regen3.log && echo "REGEN OK" || { echo "REGEN FAIL"; tail -3 logs/c2_regen3.log; exit 1; }

echo "[5/6] blend kappa=0.025 + guard + gate"
$SYS -W ignore scripts/c2_blend.py --kappa 0.025 2>&1 | tail -2
$SYS -u -W ignore scripts/c2_final_eval.py > logs/c2_final_eval7.log 2>&1
grep -E "OUTPUT NLL" logs/c2_final_eval7.log

echo "[6/6] upload"
$PY -u scripts/c2_upload_hub.py > logs/c2_upload2.log 2>&1
grep -E "uploaded|VERIFIED|SHA MISMATCH" logs/c2_upload2.log
echo "CHAIN DONE"
