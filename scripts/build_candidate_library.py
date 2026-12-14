#!/usr/bin/env python3
"""Phase C: build the retained candidate expert library from capture stats.

Ranks all 256 experts x 40 donor layers by the measured discovery statistics
(routing frequency, routing weight, weighted output contribution, per-domain
coverage), retains the top `keep_per_layer` experts' exact source-dtype bytes
(disk-capped on this container), and records FULL statistics for every expert
so the selection is inspectable without the tensors.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/z/my-project/ANNE')
from anne.config import cfg  # noqa: E402
cfg.load_token()
from anne.donor import DonorStreamer  # noqa: E402
from anne_np.stream_discovery import select_candidates, save_candidate  # noqa: E402

ROOT = Path('/home/z/my-project/ANNE')
OUT = ROOT / 'experts/streamed_candidates'
CAPD = ROOT / 'state/capture/donor'
DOMS = ['arc', 'gsm8k', 'humaneval', 'wikitext']
KEEP = 2          # 2*40*6.3MB ~ 0.5 GB (container has 1.6 GB free)
MANIFEST = OUT / 'candidate_library.json'

s = DonorStreamer('nokeepai/Qwen4-35B-A3B-Unbound', ROOT / 'donor_index.json',
                  token=cfg.hf_token, cache_dir=ROOT / 'state/donor_hdrs')

manifest = {
    'format': 'anne-candidate-library-v1',
    'source_repo': 'nokeepai/Qwen4-35B-A3B-Unbound',
    'selection_basis': 'weighted output contribution + routing weight + '
                       'activation frequency + per-domain coverage '
                       '(anne_np.stream_discovery.select_candidates)',
    'keep_per_layer': KEEP,
    'disk_budget_note': 'full per-expert statistics retained for all 256x40 '
                        'experts; tensors retained only for the top '
                        f'{KEEP}/layer on this disk-constrained container',
    'calibration': json.loads((ROOT / 'state/capture/donor/capture_manifest.json').read_text()),
    'layers': {},
    'candidates': [],
    'started': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
}

t0 = time.time()
for L in range(40):
    z = np.load(CAPD / f'L{L}.npz')
    counts = z['sel_counts'].sum(0).astype(np.int64)
    probs = z['router_probs'].astype(np.float32)
    topk = z['topk'].astype(np.int64)
    n_tok = topk.shape[0]
    wsum = np.zeros(256, np.float64)
    for j in range(topk.shape[1]):
        ecol = topk[:, j]
        wsum[ecol] += probs[np.arange(n_tok), ecol]
    contribution = z['contribution_l2_sum']
    by_dataset = {}
    for di, name in enumerate(DOMS):
        by_dataset[name] = {
            'contribution_l2_sum': z['dom_contribution_l2_sum'][di],
            'selection_count': z['sel_counts'][di].astype(np.float64),
        }
    selected = select_candidates(counts, wsum, contribution, by_dataset, KEEP)
    stats = {'selection_count': counts,
             'routing_weight_sum': wsum,
             'contribution_l2_sum': contribution}
    hits = sorted(name for name in DOMS
                  if by_dataset[name]['selection_count'][selected].sum() > 0) \
        if selected else []
    for e in selected:
        rec = save_candidate(s, L, int(e), OUT, stats,
                             sorted(name for name in DOMS
                                    if by_dataset[name]['selection_count'][int(e)] > 0))
        manifest['candidates'].append(rec)
    manifest['layers'][str(L)] = {
        'active_experts': int(np.count_nonzero(counts)),
        'selected': selected,
        'selection_count': counts.tolist(),
        'routing_weight_sum': [round(float(x), 4) for x in wsum],
        'contribution_l2_sum': [round(float(x), 4) for x in contribution],
        'domain_contribution': {name: [round(float(x), 4) for x in
                                       by_dataset[name]['contribution_l2_sum']]
                                for name in DOMS},
    }
    print(f'L{L:02d}: active={int(np.count_nonzero(counts))} '
          f'selected={selected} ({time.time()-t0:.0f}s, '
          f'{s.bytes_read/1e6:.0f}MB)', flush=True)

manifest['elapsed_seconds'] = round(time.time() - t0, 1)
manifest['streamed_bytes_for_retention'] = s.bytes_read
manifest['candidate_count'] = len(manifest['candidates'])
tmp = MANIFEST.with_suffix('.tmp')
tmp.write_text(json.dumps(manifest, indent=1))
tmp.replace(MANIFEST)
print(f'\n{len(manifest["candidates"])} candidates retained -> {MANIFEST}')
