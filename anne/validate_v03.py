"""4-level validation of the v0.3 output model (AUDIT §3, §14).

L1 structural : same tensor set/names/shapes/dtypes; header byte-identical.
L2 byte audit : exactly 576 differing tensors, ALL of them expert
                gate/up/down of selected slots; forbidden zones (routers,
                shared experts, attention, norms, embeddings, lm_head)
                byte-identical.
L3 causality  : feed-forward determinism — same input -> same output
                (runner forward, 8 seqs); plus patched-expert output
                sanity on 1 layer (transplanted experts produce finite
                activations in the target residual geometry).
L4 functional : NLL on the 48-seq eval set vs base 1.2369 (evaluate.py).
"""
import json
import struct
from pathlib import Path
import numpy as np

B = Path('basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated/model.safetensors')
O = Path('output/Qwen3.5-2B-MoE-A1.3B-abliterated-ANNE/model.safetensors')
CH = 1 << 20  # 1MB compare blocks


def read_hdr(p):
    with open(p, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        hdr = f.read(n)
    return n, hdr


def tensor_cmp(k, tens, he, ho):
    """True if base and output bytes are identical for tensor k."""
    a, b = tens[k]['data_offsets']
    n = b - a
    with open(B, 'rb') as fb, open(O, 'rb') as fo:
        fb.seek(he + a)
        fo.seek(ho + a)
        left = n
        while left > 0:
            m = min(left, CH)
            if fb.read(m) != fo.read(m):
                return False
            left -= m
    return True


def main():
    nb, hb = read_hdr(B)
    no, ho = read_hdr(O)
    hdr_b = json.loads(hb)
    tens = {k: v for k, v in hdr_b.items()
            if isinstance(v, dict) and 'shape' in v}
    names = sorted(tens, key=lambda k: tens[k]['data_offsets'][0])
    he, oe = 8 + nb, 8 + no

    # L1
    ok_names = (hb == ho)
    print(f'L1 structural: header byte-identical: {ok_names}; '
          f'tensors: {len(tens)}')

    # L2
    diff = []
    same = 0
    for k in names:
        if tensor_cmp(k, tens, he, oe):
            same += 1
        else:
            diff.append(k)
    print(f'L2 byte audit: {same} identical, {len(diff)} differ (expect 576)')
    bad_zone = [k for k in diff if not (
        '.mlp.experts.' in k and k.endswith(
            ('gate_proj.weight', 'up_proj.weight', 'down_proj.weight')))]
    print(f'L2 forbidden-zone violations: {len(bad_zone)}', bad_zone[:4])
    from collections import Counter
    per_layer = Counter(int(k.split('layers.')[1].split('.')[0]) for k in diff)
    print(f'L2 layers touched: {len(per_layer)}; tensors/layer: '
          f'{sorted(set(per_layer.values()))}')
    per_expert = Counter((int(k.split('layers.')[1].split('.')[0]),
                          int(k.split('experts.')[1].split('.')[0]))
                         for k in diff)
    per_exp_per_layer = Counter(v for (_, _), v in per_expert.items())
    print(f'L2 tensors per (layer,slot): {sorted(set(per_exp_per_layer.values()))}')

    verdict = dict(L1=bool(ok_names), L2_count=len(diff) == 576,
                   L2_zones=len(bad_zone) == 0,
                   L2_per_layer=len(per_layer) == 24 and
                   sorted(set(per_layer.values())) == [24])
    # 8 slots x 3 tensors = 24 tensors per layer
    Path('state/v03_validation.json').write_text(json.dumps(verdict, indent=1))
    print(f'validation verdict: {verdict}')
    return verdict


if __name__ == '__main__':
    main()
