"""Layer-pair selection for v0.3 transplantation (AUDIT §3, §19 order).

Input:  state/layer_compat.json (matrix v3, 960 pairs, measured).
Output: state/transplant_pairs.json + console ranking.

Method — the matrix says e_in>1 for ALL 960 pairs (linear input-space
bridging impossible), but e_out has real structure: donor output space
aligns into target residual geometry in depth bands:
    d0   -> t0..t9   (e_out 0.93-2.03, best pair (t0,d0) 0.93)
    d14  -> t10..t16
    d38/39 -> t17..t23
Selection criterion: e_out ranking (output alignment quality decides
transplant usefulness — the donor expert, once transplanted, produces
output in the donor's expert space; A_out-style maps were measured from
exactly that space into the target residual stream). e_in is reported
but does not gate selection: the transplant carries a learned channel
map built per-pair at compression time (compress.py), not a layer-level
linear input map the matrix proved impossible.

Rule: per target layer, choose argmin e_out; no donor reuse; ties broken
by e_in. This is the measured replacement for v0.2's index arithmetic
(i*24/40) — AUDIT defect 4.
"""
import json
from pathlib import Path
import numpy as np

DUMP = Path('state/layer_compat.json')
OUT = Path('state/transplant_pairs.json')


def select_pairs(results):
    """Per target layer: independent argmin e_out (tie-break e_in).

    Donor reuse across target layers is allowed — different target layers
    genuinely need the same donor depth band (d0 serves t0..t9), and the
    no-reuse variant demonstrably degrades the assignment (t0 fell to
    d35/e_out 2.63 while its true best is d0/0.93). The band structure
    IS the measurement; forcing 24 distinct donors would distort it.
    """
    pairs = {}
    for t in range(24):
        row = sorted((results[f'{t},{d}']['e_out'], results[f'{t},{d}']['e_in'], d)
                     for d in range(40))
        best = min(row, key=lambda x: (x[0], x[1]))
        e_out, e_in, d = best
        pairs[t] = d
    return pairs


def main():
    results = json.loads(DUMP.read_text())
    assert len(results) == 960, f'need full matrix, have {len(results)}'
    pairs = select_pairs(results)
    out = {}
    print('selected transplant pairs (target layer <- donor layer):')
    for t in range(24):
        d = pairs[t]
        r = results[f'{t},{d}']
        out[str(t)] = dict(donor=d, e_in=r['e_in'], e_out=r['e_out'],
                           verdict=r['verdict'])
        print(f'  t{t:2d} <- d{d:2d}   e_out={r["e_out"]:.4f}  '
              f'e_in={r["e_in"]:.4f}  [{r["verdict"]}]')
    OUT.write_text(json.dumps(out, indent=1))
    e_outs = [out[str(t)]['e_out'] for t in range(24)]
    print(f'\nmedian e_out={np.median(e_outs):.4f}  '
          f'max={max(e_outs):.4f}  at t{int(np.argmax(e_outs))}')
    print(f'wrote {OUT} ({len(out)} pairs)')


if __name__ == '__main__':
    main()
