"""Donor model streaming over HTTP ranges — zero donor disk usage.

Reads shard headers on demand (cached to state/), then fetches only the
byte ranges of the tensors requested. BF16/F16 -> float32 conversion.
Works for single-file and multi-shard HF repositories.
"""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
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
        self._cdn: Dict[str, str] = {}
        self._cdn_lock = threading.Lock()
        self._sess: Dict[int, requests.Session] = {}
        self._sess_lock = threading.Lock()

    # ---- low level -------------------------------------------------------
    def _auth(self):
        return {"Authorization": f"Bearer {self.token}"} if self.token else {}

    def _url(self, shard: str) -> str:
        return f"https://huggingface.co/{self.repo_id}/resolve/main/{shard}"

    def cdn_url(self, shard: str) -> str:
        """Resolve a shard to its final CDN URL (cached, one resolver hit).

        HF rate-limits the /resolve endpoint (5000/5min observed). Range
        requests against the resolved CDN URL (with its signed params) do
        not touch the resolver, so all subsequent reads are un-counted.
        """
        with self._cdn_lock:
            if shard in self._cdn:
                return self._cdn[shard]
            for attempt in range(6):
                try:
                    with requests.get(self._url(shard), headers=self._auth(),
                                      allow_redirects=False, timeout=30) as r:
                        loc = r.headers.get('Location', '')
                        if r.status_code in (301, 302, 303, 307, 308) and loc:
                            self._cdn[shard] = loc
                            return loc
                        if r.status_code == 200:
                            # small file: no redirect; use the resolve URL
                            self._cdn[shard] = self._url(shard)
                            return self._cdn[shard]
                        if r.status_code == 429:
                            time.sleep(20 + 10 * attempt)
                            continue
                        raise IOError(f'cdn resolve {shard}: HTTP {r.status_code}')
                except requests.RequestException as e:
                    time.sleep(5 + 5 * attempt)
            raise IOError(f'cdn resolve failed for {shard}')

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
    def _session(self) -> requests.Session:
        """Per-thread keep-alive session (TLS handshake reuse).

        requests.get() opens a fresh TLS connection per call (~1s); with
        ~5K small embed-row requests that alone is hours. Sessions are
        keyed by thread id so parallel workers never share a socket.
        """
        tid = threading.get_ident()
        with self._sess_lock:
            if tid not in self._sess:
                sess = requests.Session()
                if self.token:
                    sess.headers.update({'Authorization': f'Bearer {self.token}'})
                self._sess[tid] = sess
            return self._sess[tid]

    def _get(self, url, headers, timeout=300):
        """GET with retry/backoff; 429 waits, else re-raises."""
        for attempt in range(5):
            try:
                with self._session().get(url, headers=headers,
                                         stream=True, timeout=timeout) as r:
                    if r.status_code == 429:
                        time.sleep(15 + 10 * attempt)
                        continue
                    r.raise_for_status()
                    return r.content
            except requests.RequestException:
                time.sleep(1.0 + attempt)
        raise IOError(f'GET failed after 5 attempts: {url}')

    def _range_read(self, shard: str, byte_a: int, byte_b: int, what: str) -> bytes:
        """Read bytes [a, b) of a shard's data section, with retries."""
        shard_data_start = 8 + self._header_len(shard)
        self.requests_made += 1
        data = self._get(self.cdn_url(shard),
                         {"Range": f"bytes={shard_data_start + byte_a}-{shard_data_start + byte_b - 1}"})
        self.bytes_read += len(data)
        if len(data) != byte_b - byte_a:
            raise IOError(f"range read mismatch for {what}: {len(data)} != {byte_b - byte_a}")
        return data

    def tensor_bytes(self, tensor_name: str, chunk_mb=32, workers=6):
        """Fetch exactly the byte range of one tensor.

        Large ranges are split into parallel chunk requests (32MB each,
        6 workers): single 1GB requests stall against the CDN (observed),
        while 32MB ranges stream fine (10MB/s+ per request).
        """
        shard = self.weight_map[tensor_name]
        hdr = self.shard_header(shard)
        m = hdr[tensor_name]
        a, b = m["data_offsets"]
        n = b - a
        if n <= chunk_mb * 1024 * 1024:
            return self._range_read(shard, a, b, tensor_name)
        csz = chunk_mb * 1024 * 1024
        nchunks = (n + csz - 1) // csz
        out = [None] * nchunks
        done = [0]
        lock = threading.Lock()

        def work(i):
            ca = i * csz
            cb = min((i + 1) * csz, n)
            out[i] = self._range_read(shard, a + ca, a + cb,
                                      f'{tensor_name}[{i}/{nchunks}]')
            with lock:
                done[0] += 1

        with ThreadPoolExecutor(workers) as tp:
            list(tp.map(work, range(nchunks)))
        data = b''.join(out)
        if len(data) != n:
            raise IOError(f'{tensor_name}: chunked fetch got {len(data)} != {n}')
        return data


    def tensor_slice_bytes(self, tensor_name: str, idx: int) -> bytes:
        """Fetch one fused expert slice in its exact source dtype."""
        m = self.tensor_meta(tensor_name)
        shape = m["shape"]
        if len(shape) != 3:
            raise ValueError(f"expected fused [experts, rows, cols], got {shape}")
        experts, rows, cols = shape
        if not 0 <= idx < experts:
            raise IndexError(f"expert {idx} outside [0, {experts})")
        itemsize = {"BF16": 2, "F16": 2, "F32": 4, "I8": 1, "U8": 1}.get(m["dtype"])
        if itemsize is None:
            raise ValueError(f"unsupported expert dtype {m['dtype']}")
        n = rows * cols * itemsize
        start = m["data_offsets"][0] + idx * n
        return self._range_read(self.weight_map[tensor_name], start, start + n,
                                f"{tensor_name}[{idx}]")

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

    def tensor_i64(self, tensor_name: str) -> np.ndarray:
        """One I64 tensor as int64 ndarray (PLE hash constants)."""
        m = self.tensor_meta(tensor_name)
        if m["dtype"] != "I64":
            raise ValueError(f"{tensor_name}: expected I64, got {m['dtype']}")
        data = self.tensor_bytes(tensor_name)
        return np.frombuffer(data, dtype=np.int64).reshape(m["shape"])

    def embed_rows(self, ids: np.ndarray) -> np.ndarray:
        """Row-gather of embed_tokens (T, 2048) fp32 — never materializes
        the 2 GB embedding; one range request per contiguous id run."""
        name = f"{PREF}embed_tokens.weight" if False else "model.language_model.embed_tokens.weight"
        m = self.tensor_meta(name)
        T_dim, W = m["shape"]
        ids = np.asarray(ids, np.int64)
        off0 = m["data_offsets"][0]
        elem = 2 if m["dtype"] in ("BF16", "F16") else 4
        out = np.empty((len(ids), W), np.float32)
        # group consecutive ids into runs -> one request per run
        i = 0
        n = len(ids)
        while i < n:
            j = i
            while j + 1 < n and ids[j + 1] == ids[j] + 1:
                j += 1
            a = off0 + int(ids[i]) * W * elem
            b = off0 + (int(ids[j]) + 1) * W * elem
            data = self._range_read(self.weight_map[name], a, b, "embed_rows")
            w = np.frombuffer(data, dtype=np.uint16)
            x = (w.astype(np.uint32) << 16).view(np.float32)
            out[i:j + 1] = x.reshape(j - i + 1, W)
            i = j + 1
        return out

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
