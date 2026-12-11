"""Donor model streaming over HTTP ranges — zero donor disk usage.

Reads shard headers on demand (cached to state/), then fetches only the
byte ranges of the tensors requested. BF16/F16 -> float32 conversion.
Works for single-file and multi-shard HF repositories.
"""
from __future__ import annotations

import json
import struct
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import requests


class DonorStreamer:
    def __init__(self, repo_id: str, index_path: str, token: Optional[str] = None,
                 cache_dir: Optional[Path] = None):
        self.repo_id = repo_id
        self.token = token
        j = json.loads(Path(index_path).read_text())
        self.weight_map: Dict[str, str] = j["weight_map"]
        self.total_bytes = int(j.get("metadata", {}).get("total_size", 0))
        self.shards = sorted(set(self.weight_map.values()))
        self.headers: Dict[str, dict] = {}
        self._hdr_len: Dict[str, int] = {}
        self.bytes_read = 0
        self.requests_made = 0
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ---- low level -------------------------------------------------------
    def _auth(self):
        return {"Authorization": f"Bearer {self.token}"} if self.token else {}

    def _url(self, shard: str) -> str:
        return f"https://huggingface.co/{self.repo_id}/resolve/main/{shard}"

    def _read_exact(self, f, n: int):
        buf = b""
        while len(buf) < n:
            chunk = f.read(n - len(buf))
            if not chunk:
                raise IOError(f"short read: got {len(buf)}/{n} bytes")
            buf += chunk
        return buf

    # ---- headers ---------------------------------------------------------
    def shard_header(self, shard: str) -> dict:
        """Fetch (and cache) the safetensors header of one shard."""
        if shard in self.headers:
            return self.headers[shard]
        cache_file = self.cache_dir / f"hdr_{shard}.json" if self.cache_dir else None
        if cache_file and cache_file.exists():
            raw = json.loads(cache_file.read_text())
            if "header" in raw:            # new format: {"n":..., "header": ...}
                hdr = raw["header"]
                self._hdr_len[shard] = raw["n"]
            else:                          # legacy format: plain header dict
                hdr = raw                   # header length unknown; fetched on first use
            hdr.pop("__metadata__", None)
            self.headers[shard] = hdr
            return hdr
        self.requests_made += 1
        last_err = None
        for attempt in range(3):
            try:
                with requests.get(self._url(shard), headers=self._auth(), stream=True,
                                  timeout=60) as r:
                    r.raise_for_status()
                    n = struct.unpack("<Q", self._read_exact(r.raw, 8))[0]
                    hdr = json.loads(self._read_exact(r.raw, n))
                break
            except Exception as e:
                last_err = e
                time.sleep(1.0 + attempt)
        else:
            raise IOError(f"shard header fetch failed for {shard}: {last_err}")
        hdr.pop("__metadata__", None)
        self.headers[shard] = hdr
        self._hdr_len[shard] = n
        self.bytes_read += 8 + n
        if cache_file:
            cache_file.write_text(json.dumps({"n": n, "header": hdr}))
        return hdr

    def header_for_tensor(self, tensor_name: str) -> dict:
        return self.shard_header(self.weight_map[tensor_name])

    def tensor_meta(self, tensor_name: str) -> dict:
        return self.shard_header(self.weight_map[tensor_name])[tensor_name]

    # ---- tensor reads ----------------------------------------------------
    def _range_read(self, shard: str, byte_a: int, byte_b: int, what: str) -> bytes:
        """Read bytes [a, b) of a shard's data section, with retries."""
        shard_data_start = 8 + self._header_len(shard)
        self.requests_made += 1
        last_err = None
        data = None
        for attempt in range(3):
            try:
                with requests.get(self._url(shard), headers={
                        **self._auth(),
                        "Range": f"bytes={shard_data_start + byte_a}-{shard_data_start + byte_b - 1}"},
                        stream=True, timeout=300) as r:
                    r.raise_for_status()
                    data = r.content
                break
            except Exception as e:
                last_err = e
                time.sleep(1.0 + attempt)
        if data is None:
            raise IOError(f"range read failed for {what}: {last_err}")
        if len(data) != byte_b - byte_a:
            raise IOError(f"range read mismatch for {what}: {len(data)} != {byte_b - byte_a}")
        self.bytes_read += len(data)
        return data

    def tensor_bytes(self, tensor_name: str) -> bytes:
        """Fetch exactly the byte range of one tensor."""
        shard = self.weight_map[tensor_name]
        hdr = self.shard_header(shard)
        m = hdr[tensor_name]
        a, b = m["data_offsets"]
        return self._range_read(shard, a, b, tensor_name)

    def tensor_slice_f32(self, tensor_name: str, idx: int) -> np.ndarray:
        """One expert's slice of a fused [E, a, b] tensor — reads only that
        expert's byte range (chunked access, never the full 1 GB tensor)."""
        m = self.tensor_meta(tensor_name)
        E, a, b = m["shape"]
        if len(m["shape"]) != 3:
            raise ValueError(f"tensor_slice_f32 needs a fused 3-D tensor, got {m['shape']}")
        if not (0 <= idx < E):
            raise IndexError(f"expert index {idx} out of range 0..{E-1}")
        elem = 2 if m["dtype"] in ("BF16", "F16") else 4
        row_bytes = a * b * elem
        off0 = m["data_offsets"][0]
        data = self._range_read(self.weight_map[tensor_name],
                                off0 + idx * row_bytes,
                                off0 + (idx + 1) * row_bytes,
                                f"{tensor_name}[{idx}]")
        w = np.frombuffer(data, dtype=np.uint16) if elem == 2 else np.frombuffer(data, dtype=np.float32)
        if m["dtype"] == "BF16":
            x = (w.astype(np.uint32) << 16).view(np.float32)
        elif m["dtype"] == "F16":
            x = w.view(np.float16).astype(np.float32)
        else:
            x = w.astype(np.float32)
        return x.reshape(a, b)

    def _header_len(self, shard: str) -> int:
        if shard in self._hdr_len:
            return self._hdr_len[shard]
        self.requests_made += 1
        with requests.get(self._url(shard), headers={
                **self._auth(), "Range": "bytes=0-7"}, stream=True, timeout=60) as r:
            r.raise_for_status()
            self._hdr_len[shard] = struct.unpack("<Q", r.raw.read(8))[0]
        return self._hdr_len[shard]

    def tensor_f32(self, tensor_name: str) -> np.ndarray:
        """One tensor as float32 ndarray (BF16 widened, F16 converted)."""
        m = self.tensor_meta(tensor_name)
        data = self.tensor_bytes(tensor_name)
        w = np.frombuffer(data, dtype=np.uint16)
        if m["dtype"] == "BF16":
            x = (w.astype(np.uint32) << 16).view(np.float32)
        elif m["dtype"] == "F16":
            x = w.view(np.float16).astype(np.float32)
        else:
            raise ValueError(f"unhandled dtype {m['dtype']} for {tensor_name}")
        return x.reshape(m["shape"])

    # ---- streaming stats -------------------------------------------------
    def describe(self) -> str:
        gb = self.bytes_read / 1e9
        return (f"{len(self.shards)} shards, {self.total_bytes/1e9:.2f} GB total, "
                f"headers cached: {len(self.headers)}/{len(self.shards)}, "
                f"streamed so far: {gb:.3f} GB in {self.requests_made} requests")


class StreamStats:
    """Live counters for the UI."""
    def __init__(self):
        self.t0 = time.time()
        self.bytes = 0
        self.tensors = 0
        self.layers_done = 0

    def add(self, nbytes: int):
        self.bytes += nbytes
        self.tensors += 1

    def mbps(self) -> float:
        dt = time.time() - self.t0
        return (self.bytes / 1e6) / max(dt, 1e-6)
