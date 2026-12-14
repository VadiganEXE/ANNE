#!/usr/bin/env python3
"""Phase B: download the pristine target checkpoint.

Parallel byte-range download of model.safetensors (resumable per chunk),
small files via direct GET, size + sha256 verification against the HF LFS
metadata, and a machine-readable report.
"""
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

REPO = "luvette/Qwen3.5-2B-MoE-A1.3B-abliterated"
BASE = "https://huggingface.co"
DEST = Path("/home/z/my-project/ANNE/basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated")
CHUNK = 48 * 1024 * 1024
WORKERS = 10
REPORT = Path("/home/z/my-project/ANNE/state/run5/target_download_report.json")


def get(url, **kw):
    last = None
    for att in range(6):
        try:
            r = requests.get(url, timeout=90, **kw)
            if r.status_code == 429:
                time.sleep(20 + 10 * att)
                continue
            r.raise_for_status()
            return r
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 + 2 * att)
    raise RuntimeError(f"GET failed: {url}: {last}")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    tree = get(f"{BASE}/api/models/{REPO}/tree/main?recursive=true").json()
    files = {}
    for e in tree:
        if e.get("type") == "file":
            files[e["path"]] = {
                "size": e.get("size"),
                "lfs_sha256": (e.get("lfs") or {}).get("sha256"),
            }
    print("repo files:", json.dumps(files, indent=1))
    report = {"repo": REPO, "files": {}, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}

    # small files
    for name, meta in sorted(files.items()):
        if name == "model.safetensors" or meta["size"] and meta["size"] > 50 * 1024 * 1024 and not name.endswith((".json", ".jinja", ".txt")):
            continue
        dest = DEST / name
        if dest.exists() and dest.stat().st_size == meta["size"]:
            report["files"][name] = {**meta, "status": "cached"}
            continue
        r = get(f"{BASE}/{REPO}/resolve/main/{name}")
        dest.write_bytes(r.content)
        ok = dest.stat().st_size == meta["size"]
        report["files"][name] = {**meta, "status": "downloaded" if ok else "SIZE-MISMATCH"}
        if not ok:
            raise SystemExit(f"size mismatch for {name}")

    # model.safetensors — parallel ranged, resumable chunks
    name = "model.safetensors"
    meta = files[name]
    total = meta["size"]
    dest = DEST / name
    if dest.exists() and dest.stat().st_size == total:
        report["files"][name] = {**meta, "status": "cached"}
    else:
        t0 = time.time()
        head = get(f"{BASE}/{REPO}/resolve/main/{name}", allow_redirects=False, stream=False)
        url = head.headers.get("Location") or head.url
        tmpdir = DEST / ".chunks"
        tmpdir.mkdir(exist_ok=True)
        nchunks = (total + CHUNK - 1) // CHUNK

        def work(i):
            a = i * CHUNK
            b = min((i + 1) * CHUNK, total)
            want = b - a
            cf = tmpdir / f"chunk_{i:04d}"
            if cf.exists() and cf.stat().st_size == want:
                return i
            for att in range(8):
                try:
                    with requests.get(url, headers={"Range": f"bytes={a}-{b-1}"},
                                      stream=True, timeout=180) as r:
                        if r.status_code == 429:
                            time.sleep(20 + 10 * att)
                            continue
                        r.raise_for_status()
                        tmp = cf.with_suffix(".part")
                        with open(tmp, "wb") as f:
                            for piece in r.iter_content(1024 * 1024):
                                f.write(piece)
                        if tmp.stat().st_size != want:
                            raise IOError(f"chunk {i}: {tmp.stat().st_size} != {want}")
                        os.replace(tmp, cf)
                        return i
                except Exception:
                    if att == 7:
                        raise
                    time.sleep(2 + 2 * att)

        with ThreadPoolExecutor(WORKERS) as tp:
            done = list(tp.map(work, range(nchunks)))
        # concatenate
        with open(dest, "wb") as out:
            for i in range(nchunks):
                with open(tmpdir / f"chunk_{i:04d}", "rb") as f:
                    for piece in iter(lambda: f.read(8 * 1024 * 1024), b""):
                        out.write(piece)
        dt = time.time() - t0
        got = dest.stat().st_size
        print(f"downloaded {got/1e9:.2f} GB in {dt:.0f}s = {got/1e6/dt:.1f} MB/s")
        report["files"][name] = {
            **meta, "status": "downloaded",
            "seconds": round(dt, 1), "parallel_mb_s": round(got / 1e6 / dt, 1),
        }

    # verification: size + sha256 for every file with known metadata
    for name, meta in report["files"].items():
        p = DEST / name
        if not p.is_file():
            raise SystemExit(f"missing {name}")
        size_ok = p.stat().st_size == meta["size"]
        entry = report["files"][name]
        entry["size_ok"] = bool(size_ok)
        if meta["lfs_sha256"]:
            t0 = time.time()
            entry["sha256"] = sha256_file(p)
            entry["sha256_ok"] = entry["sha256"] == meta["lfs_sha256"]
            entry["sha_seconds"] = round(time.time() - t0, 1)
        if not size_ok or not entry.get("sha256_ok", True):
            raise SystemExit(f"VERIFICATION FAILED for {name}: {entry}")

    # clean chunk dir
    for cf in (DEST / ".chunks").glob("chunk_*"):
        cf.unlink()

    report["verified"] = True
    report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"\nALL VERIFIED. report: {REPORT}")


if __name__ == "__main__":
    main()
