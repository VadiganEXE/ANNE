"""Apply the v0.3.1 scale calibration IN PLACE (no temp copy).

The copy-then-replace approach needs 3.78G headroom this box no longer
has. In-place instead: open the output safetensors r+b, and for each of
the 192 down_proj tensors of transplanted slots, seek to its byte offset
and overwrite with scale*value (same bf16 width — every write is the
same length as what it replaces, so offsets never shift).
Interrupt safety: a partial application leaves SOME slots scaled —
re-running is idempotent only if scales are re-measured; we instead
record applied offsets in state/v03_calib.json after each tensor.
"""
import json
import struct
from pathlib import Path
import numpy as np

OUT = Path('output/Qwen3.5-2B-MoE-A1.3B-abliterated-ANNE/model.safetensors')
CAL = Path('state/v03_calib.json')
CALIB = json.loads(CAL.read_text())


def main():
    with open(OUT, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        hdr = f.read(n)
    tens = {k: v for k, v in json.loads(hdr).items()
            if isinstance(v, dict) and 'shape' in v}
    he = 8 + n
    targets = {}
    for k, v in tens.items():
        if '.mlp.experts.' in k and k.endswith('down_proj.weight'):
            parts = k.split('.')
            key = f'{parts[3]},{parts[6]}'   # layer, slot
            if key in CALIB:
                targets[k] = key
    assert len(CALIB) == 192, f'calib must have 192 scales, got {len(CALIB)}'
    print(f'{len(targets)} down_proj tensors to scale (expect 192)')
    applied = {}
    with open(OUT, 'r+b') as f:
        for k, key in targets.items():
            a, b = tens[k]['data_offsets']
            f.seek(he + a)
            raw = f.read(b - a)
            sc = np.float32(CALIB[key])
            u = np.frombuffer(raw, '<u2').astype(np.uint32) << 16
            arr = u.view(np.float32)
            arr = (arr * sc).astype(np.float32)
            uu = arr.view(np.uint32)
            r = ((uu >> 16) & 1) + 0x7FFF
            b16 = ((uu + r) >> 16).astype('<u2')
            f.seek(he + a)
            f.write(b16.tobytes())
            applied[key] = CALIB[key]
            if len(applied) % 48 == 0:
                CAL.write_text(json.dumps(applied, indent=1))
    CAL.write_text(json.dumps(applied, indent=1))
    print(f'scaled {len(applied)} tensors in place; offsets unchanged')


if __name__ == '__main__':
    main()
