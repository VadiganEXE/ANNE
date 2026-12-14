"""Transactional safetensors writer. The source checkpoint is never modified."""
from __future__ import annotations
import hashlib, json, os, struct, tempfile
from pathlib import Path
from typing import Mapping
import numpy as np
_DTYPE_BYTES = {\n    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1,\n    "U16": 2, "I16": 2, "BF16": 2, "F16": 2,\n    "U32": 4, "I32": 4, "F32": 4,\n    "U64": 8, "I64": 8, "F64": 8,\n}

def _header(path):
    with Path(path).open("rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8: raise ValueError("truncated safetensors length prefix")
        size = struct.unpack("<Q", prefix)[0]
        if not 0 < size <= 256 * 1024 * 1024: raise ValueError(f"invalid header size {size}")
        raw = f.read(size)
        if len(raw) != size: raise ValueError("truncated safetensors header")
    obj = json.loads(raw)
    tensors = {k:v for k,v in obj.items() if isinstance(v,dict) and "shape" in v and "data_offsets" in v}
    if not tensors: raise ValueError("no tensors in safetensors header")
    return prefix, raw, tensors

def _encode(value, dtype):
    x = np.asarray(value, dtype=np.float32)
    if not np.isfinite(x).all(): raise ValueError("patch contains NaN or infinity")
    if dtype == "F32": return np.ascontiguousarray(x,dtype="<f4").tobytes()
    if dtype == "F16": return np.ascontiguousarray(x,dtype="<f2").tobytes()
    if dtype == "BF16":
        bits=np.ascontiguousarray(x).view(np.uint32)
        rnd=((bits >> 16) & 1) + 0x7fff
        return ((bits+rnd) >> 16).astype("<u2").tobytes()
    raise ValueError(f"unsupported patch dtype: {dtype}")

def write_safetensors_atomic(base_path, output_path, patches: Mapping[str,np.ndarray], *, overwrite=False):
    base, output = Path(base_path).resolve(), Path(output_path).resolve()
    if base == output: raise ValueError("output must differ from base")
    if not base.is_file(): raise FileNotFoundError(base)
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists() and not overwrite: raise FileExistsError(output)
    prefix, raw_header, tensors = _header(base)
    data_start=8+len(raw_header); data_size=base.stat().st_size-data_start
    ordered=sorted(tensors.items(),key=lambda kv:kv[1]["data_offsets"][0]); cursor=0
    for name,meta in ordered:
        a,b=map(int,meta["data_offsets"]); dtype=meta["dtype"]
        count=int(np.prod(meta["shape"],dtype=np.int64))
        if a!=cursor or b<a or b>data_size: raise ValueError(f"invalid offsets: {name}")
        if dtype not in _DTYPE_BYTES or b-a!=count*_DTYPE_BYTES[dtype]:
            raise ValueError(f"unsupported/inconsistent tensor layout: {name} {dtype}")
        cursor=b
    if cursor!=data_size: raise ValueError("unaccounted bytes in safetensors data section")
    unknown=sorted(set(patches)-set(tensors))
    if unknown: raise KeyError(f"unknown patch tensors: {unknown[:5]}")
    encoded={}
    for name,value in patches.items():
        meta=tensors[name]; arr=np.asarray(value)
        if list(arr.shape)!=list(meta["shape"]): raise ValueError(f"{name}: shape mismatch")
        data=_encode(arr,meta["dtype"]); a,b=map(int,meta["data_offsets"])
        if len(data)!=b-a: raise ValueError(f"{name}: encoded byte length mismatch")
        encoded[name]=data
    fd,tmp_name=tempfile.mkstemp(prefix=output.name+".",suffix=".tmp",dir=str(output.parent))
    tmp=Path(tmp_name); hb=hashlib.sha256(); ho=hashlib.sha256(); copied=0; patch_bytes=0
    try:
        with os.fdopen(fd,"wb") as dst, base.open("rb") as src:
            for data in (prefix,raw_header):
                dst.write(data); hb.update(data); ho.update(data)
            for name,meta in ordered:
                a,b=map(int,meta["data_offsets"]); src.seek(data_start+a)
                original=src.read(b-a)
                if len(original)!=b-a: raise IOError(f"short read: {name}")
                hb.update(original); data=encoded.get(name,original)
                dst.write(data); ho.update(data)
                if name in encoded: patch_bytes+=len(data)
                else: copied+=1
            dst.flush(); os.fsync(dst.fileno())
        if tmp.stat().st_size!=base.stat().st_size: raise IOError("candidate size differs from base")
        if overwrite: os.replace(tmp,output)
        else: os.link(tmp,output); tmp.unlink()
        try:
            dfd=os.open(output.parent,os.O_RDONLY)
            try: os.fsync(dfd)
            finally: os.close(dfd)
        except OSError: pass
    except Exception:
        tmp.unlink(missing_ok=True); raise
    return {"base_path":str(base),"output_path":str(output),"base_sha256":hb.hexdigest(),
            "output_sha256":ho.hexdigest(),"file_bytes":output.stat().st_size,
            "patched_tensor_count":len(encoded),"copied_tensor_count":copied,
            "patched_bytes":patch_bytes,"atomic_publish":True,"base_modified":False}
