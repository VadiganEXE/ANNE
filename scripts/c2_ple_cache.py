"""Rebuild state/capture/ple_rows.npz only (the 107k ngram rows cache).

Same fetch path as c1_capture.capture_donor, no donor layer pass.
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from anne.donor import DonorStreamer
from anne_np import donor_runner as DR

REPO = 'orcarouter/Qwen4-35B-A3B-abliterated'
TOKF = open('/home/z/my-project/anne_repo/Hf.txt').read().strip()
CAP = ROOT / 'state/capture'

seqs = list(np.load(CAP / 'seqs.npy', allow_pickle=True))
s = DonorStreamer(REPO, ROOT / 'donor_index.json', token=TOKF,
                  cache_dir=ROOT / 'state/donor_hdrs')
dm = DR.DonorModel(s)
fetcher = DR.PleRowFetcher(s, dm.ple_mult, dm.ple_hs, dm.ple_ho)
rows = fetcher.needed_rows(seqs)
need = set(int(x) for x in rows)
print(f'needed rows: {len(need)}', flush=True)
got = fetcher.fetch(np.array(sorted(need), np.int64))
ids = np.array(sorted(need), np.int64)
np.savez(CAP / 'ple_rows.npz', row_ids=ids,
         rows=np.stack([got[int(r)] for r in ids]))
print(f'ple_rows.npz rebuilt: {len(ids)} rows', flush=True)
