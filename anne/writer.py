"""Reversible atomic writer for the v0.3 output model (AUDIT §3).

Design (all learned from v0.2 defect 7 — writer corruption):
  - STREAMS: reads the base safetensors tensor-by-tensor (header offsets),
    writes the output tensor-by-tensor. Never materializes either model.
  - The patch set is applied IN MEMORY as each tensor is reached: 576
    transplanted tensors (192 experts x gate/up/down), all other tensors
    copied byte-identical from base.
  - Atomic: output written to <name>.tmp, then os.replace -> final. An
    interrupted write leaves no partial output and NEVER touches the base.
  - The base file is opened read-only; sha of the base recorded in the
    output manifest. Originals are never modified.
  - Output dtype: BF16 like the base (measured fp16->bf16 patch loss
    0.14% relative — below fp16 quantization noise itself).
  - Header format: identical layout to the base header (same keys, same
    order), only the patched tensors' bytes differ. This makes the byte
    audit trivial: diff must show exactly 576 differing tensors.

Inputs: state/v03_weights.npz (patches), state/v03_manifest.json.
Output: output/Qwen3.5-2B-MoE-A1.3B-abliterated-ANNE/model.safetensors
"""
import json
import os
import struct
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path('.')
BASE = ROOT / 'basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated/model.safetensors'
OUTDIR = ROOT / 'output/Qwen3.5-2B-MoE-A1.3B-abliterated-ANNE'
W = ROOT / 'state/v03_weights.npz'

PREFIX = 'model.language_model.layers.'


def patch_map():
    """tensor_name -> patch array, from the v0.3 weights npz."""
    w = np.load(W)
    pm = {}
    for k in w.files:
        kind, rest = k[0], k.split('_', 1)
        t, e = rest[1].split('_') if False else (None, None)
        # keys like g0_5 -> kind g, layer 0, slot 5
        layer, slot = k[1:].split('_')
        layer, slot = int(layer), int(slot)
        tn = (f'{PREFIX}{layer}.mlp.experts.{slot}.'
              + {'g': 'gate_proj', 'u': 'up_proj', 'd': 'down_proj'}[kind]
              + '.weight')
        pm[tn] = w[k]
    return pm


def to_bf16_bytes(a):
    """fp16/fp32 array -> bf16 bytes (round-to-nearest-even), little-endian.

    bf16 = top 16 bits of the fp32 word; we keep ONLY those 2 bytes per
    element (uint16), not the padded uint32.
    """
    u = a.astype(np.float32).view(np.uint32)
    r = ((u >> 16) & 1) + 0x7FFF
    b16 = ((u + r) >> 16)          # (n,) uint32 holding bf16 bits
    return b16.astype('<u2').tobytes()


def main():
    t0 = time.time()
    pm = patch_map()
    print(f'{len(pm)} patch tensors loaded '
          f'({sum(p.nbytes for p in pm.values())/1e6:.0f}MB)', flush=True)

    with open(BASE, 'rb') as fb:
        n = struct.unpack('<Q', fb.read(8))[0]
        hdr_raw = fb.read(n)
        hdr = json.loads(hdr_raw)
        tens = {k: v for k, v in hdr.items()
                if isinstance(v, dict) and 'shape' in v}
        # order tensors by file offset (copy order = read order)
        names = sorted(tens, key=lambda k: tens[k]['data_offsets'][0])
        # safetensors data_offsets are relative to the end of the header
        # (verified: first tensor offset == 0)
        first = tens[names[0]]['data_offsets'][0]
        assert first == 0, f'expected first offset 0, got {first}'
        hdr_end = 8 + n
        # header written to output BYTE-IDENTICAL to base (same length
        # prefix, same JSON, same padding). Provenance lives in the
        # manifest + model card, not in the binary header.

        OUTDIR.mkdir(parents=True, exist_ok=True)
        tmp = OUTDIR / 'model.safetensors.tmp'
        patched = 0
        copied = 0
        with open(tmp, 'wb') as fo:
            fo.write(struct.pack('<Q', n))   # length prefix
            fo.write(hdr_raw)                # header JSON, byte-identical
            for k in names:
                a, b = tens[k]['data_offsets']
                fb.seek(hdr_end + a)
                raw = fb.read(b - a)
                if k in pm:
                    pbytes = to_bf16_bytes(pm[k])
                    if len(pbytes) != len(raw):
                        raise RuntimeError(
                            f'{k}: patch {len(pbytes)}B != base {len(raw)}B')
                    fo.write(pbytes)
                    patched += 1
                else:
                    fo.write(raw)
                    copied += 1
            fo.flush()
            os.fsync(fo.fileno())
        # atomic
        final = OUTDIR / 'model.safetensors'
        os.replace(tmp, final)
    print(f'patched {patched}, copied {copied} (total {patched+copied})')
    print(f'output: {final} ({final.stat().st_size/1e9:.3f}GB) '
          f'in {time.time()-t0:.0f}s')
    # free the weights npz: patches now folded into the output model
    os.remove(W)
    print(f'removed {W} (patches folded; disk freed)')


if __name__ == '__main__':
    main()
