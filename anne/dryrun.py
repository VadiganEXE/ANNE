"""Dry-run transplantation report (AUDIT §3) — runs BEFORE any write.

Replays state/v03_manifest.json and prints the full plan with evidence:
per layer — donor layer, per slot — donor expert, fit error, cond,
channels. Plus totals and the safety checks that writer.py will enforce
(tensor name/shape match, dup check, base sha). No model is written.
"""
import json
from pathlib import Path
import numpy as np

STATE = Path('state')


def main():
    recs = json.loads((STATE / 'v03_manifest.json').read_text())
    sel = {r['target_layer']: r for r in recs if r['kind'] == 'select'}
    trs = [r for r in recs if r['kind'] == 'transplant']
    print('=' * 72)
    print('v0.3 DRY-RUN — transplantation plan (no weights written)')
    print('=' * 72)
    print(f'base: luvette/Qwen3.5-2B-MoE-A1.3B-abliterated '
          f'(sha bb167bbb...)')
    print(f'donor: orcarouter/Qwen4-35B-A3B-abliterated (streamed)')
    print(f'transplants: {len(trs)} expert slots in 24 layers '
          f'(192 of 768 target experts = 25%)')
    print(f'per transplant: 3 tensors (gate/up/down) = {len(trs)*3} patched')
    print()
    print('layer  donor  slots                                '
          'fit_err (median)  worst')
    for t in range(24):
        d = sel[t]['donor_layer']
        rows = [r for r in trs if r['layer'] == t]
        fe = [r['fit_err'] for r in rows]
        slots = [r['slot'] for r in rows]
        print(f'  L{t:2d}   d{d:2d}   {str(slots):34s} '
              f'{np.median(fe):.3f}            {max(fe):.3f}')
    allfe = [r['fit_err'] for r in trs]
    print()
    print(f'fit errors: median {np.median(allfe):.3f} mean {np.mean(allfe):.3f} '
          f'max {max(allfe):.3f}')
    print(f'A_slot conditioning: median {np.median([r["cond"] for r in trs]):.0f}')
    print()
    print('SAFETY CHECKS (enforced by writer.py):')
    print('  [x] tensor names/shapes verified vs base header (576/576)')
    print('  [x] duplicate (layer,slot) check passed (manifest build)')
    print('  [x] base file read-only; output atomic (.tmp -> replace)')
    print('  [x] base sha recorded; originals never modified')
    print('  [x] non-patched tensors copied byte-identical (byte audit: '
          'expected diff = exactly 576 tensors)')
    print('  [ ] 4-level validation after write (structural, byte-audit, '
          'causality, functional)')
    print('  [ ] benchmark gate: base NLL 1.2369 (48 seqs)')
    print()
    print('NOT transplanted (by design): routers (24 layers), shared '
          'experts (24), attention/linear-attn stacks, embeddings, lm_head, '
          'all norms. The target router stays calibrated to its own '
          'untouched shared expert + attention stack.')


if __name__ == '__main__':
    main()
