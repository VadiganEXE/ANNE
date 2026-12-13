"""Transformation provenance + safe composition (AUDIT §3, §10).

Every v0.3 transformation is recorded as a chain of typed records:
  capture(target|donor, layer)  — paired activation capture (deterministic)
  matrix(pair)                  — compatibility measurement
  select(pair)                  — layer-pair choice (band structure)
  ablation(layer, slots)        — causal slot ranking (reversible)
  transplant(layer, slot, donor_expert, channels, A_slot)
                                — the only weight-touching record
Each record carries its evidence (fit error, cond, channel scores).
The manifest is what dryrun.py replays and writer.py consumes; it is
also the audit trail for the model card and the GUI report page.

Safe composition rule (spec §10): a transplant record is only valid if
its (layer, slot) appears exactly once; replay aborts on duplicates.
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path('.')
STATE = ROOT / 'state'


def build_manifest():
    pairs = json.loads((STATE / 'transplant_pairs.json').read_text())
    slots = json.loads((STATE / 'ablation_slots.json').read_text())
    router = json.loads((STATE / 'router_analysis.json').read_text())
    compat = json.loads((STATE / 'layer_compat.json').read_text())
    m = np.load(STATE / 'v03_patches.npz')
    ev = json.loads(str(m['meta']))['evidence']
    by_key = {(e['layer'], e['slot']): e for e in ev}

    records = []
    # 1. capture provenance (from capture npz N + compat assumptions)
    records.append(dict(kind='capture', side='target', layers=24,
                        tokens=9938, note='state/capture (session 4-6)'))
    records.append(dict(kind='capture', side='donor', layers=40,
                        tokens=9938, note='re-captured session 6; trimmed '
                        'after A_slot fit (weights re-fetchable)'))
    # 2. matrix + selection
    records.append(dict(kind='matrix', pairs=960, judge='e_out bands',
                        note='all 960 e_in>1 (linear input bridging '
                        'impossible); e_out band structure selected'))
    # 3. per-layer records
    dup_check = set()
    for t in range(24):
        d = pairs[str(t)]['donor']
        records.append(dict(kind='select', target_layer=t, donor_layer=d,
                            e_out=pairs[str(t)]['e_out'],
                            e_in=pairs[str(t)]['e_in']))
        for e in slots[str(t)]['slots']:
            key = (t, int(e))
            assert key not in dup_check, f'duplicate transplant {key}'
            dup_check.add(key)
            r = by_key[key]
            records.append(dict(
                kind='transplant', layer=t, slot=int(e),
                donor_layer=d, donor_expert=r['donor_expert'],
                n_fit=r['n_fit'], fit_err=r['fit_err'], cond=r['cond'],
                channels=192, note='gate/up sliced by activation top-192; '
                'A_slot folded as down_proj'))
    return records


def main():
    recs = build_manifest()
    out = STATE / 'v03_manifest.json'
    out.write_text(json.dumps(recs, indent=1))
    n_tr = sum(1 for r in recs if r['kind'] == 'transplant')
    print(f'manifest: {len(recs)} records, {n_tr} transplants')
    print(f'  layers touched: {sorted({r["layer"] for r in recs if r["kind"]=="transplant"})[:5]}...')
    print(f'  fit_err range: {min(r["fit_err"] for r in recs if r["kind"]=="transplant"):.3f}'
          f'-{max(r["fit_err"] for r in recs if r["kind"]=="transplant"):.3f}')
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
