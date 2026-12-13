"""Minimal safetensors reader: header parse + np.memmap + dtype conversion.

BF16 tensors are read as two-byte words and widened ((u16<<16).view(f32))
then rounded to F16 — this mirrors what the ANNE writer does to the base.
"""
import json
import struct

import numpy as np


class STFile:
    def __init__(self, path):
        self.path = str(path)
        with open(self.path, 'rb') as f:
            n = struct.unpack('<Q', f.read(8))[0]
            self.header = json.loads(f.read(n))
        self.header.pop('__metadata__', None)
        self.data_start = 8 + n
        self.mm = np.memmap(self.path, dtype=np.uint8, mode='r')

    def keys(self):
        return set(self.header.keys())

    def meta(self, k):
        return self.header[k]

    def raw(self, k):
        m = self.header[k]
        a, b = m['data_offsets']
        # offsets are relative to the data section, i.e. past the 8+n header
        return self.mm[self.data_start + a: self.data_start + b]

    def f32(self, k):
        """Tensor as float32 ndarray; BF16 widened, both rounded to F16."""
        m = self.header[k]
        w = np.frombuffer(self.raw(k), dtype=np.uint16)
        if m['dtype'] == 'BF16':
            x = (w.astype(np.uint32) << 16).view(np.float32)
        elif m['dtype'] == 'F16':
            x = w.view(np.float16).astype(np.float32)
        else:
            raise ValueError(f"unhandled dtype {m['dtype']} for {k}")
        # writer rounds base (BF16) into F16; do the same for comparison parity
        return x.astype(np.float16).astype(np.float32).reshape(m['shape'])
