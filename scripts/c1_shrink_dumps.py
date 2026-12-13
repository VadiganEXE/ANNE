"""Retro-shrink existing donor layer dumps: cap hs rows at 2048.

hs was stored at 4096 rows (67MB/layer fp16 8192-wide). 2048 rows (33.6MB)
is the regression sample budget; Xs untouched (4096). Rewrites in place
(temp file + atomic replace) so a crash never leaves a torn npz."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, '.')
CAP = Path('state/capture')
HS_CAP = 2048

for side in ('donor',):
    out = CAP / side
    for p in sorted(out.glob('L*.npz')):
        d = np.load(p)
        hs = d['hs']
        if hs.shape[0] <= HS_CAP:
            print(f'{p.name}: hs {hs.shape[0]} rows already <= {HS_CAP}, skip')
            continue
        tmp = p.with_suffix('.tmp.npz')
        np.savez_compressed(
            tmp,
            mu_x=d['mu_x'], mu_h=d['mu_h'], N=d['N'],
            Xs=d['Xs'], hs=hs[:HS_CAP],
            router_probs=d['router_probs'], entropy=d['entropy'],
            sel_counts=d['sel_counts'], topk=d['topk'],
            dom_of_token=d['dom_of_token'])
        tmp.replace(p)
        print(f'{side}/{p.name}: hs {hs.shape[0]} -> {HS_CAP} rows, '
              f'{p.stat().st_size/1e6:.1f}MB', flush=True)
print('done')
