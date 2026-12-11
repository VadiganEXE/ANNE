"""Validation: real structural and remote checks. No invented results.

- remote_sha_check: verifies the uploaded model's LFS sha256 against the
  recorded pre-upload hash via the Hugging Face API (server-side truth).
- local_header_audit: parses a local safetensors header and checks expert
  inventory consistency with config.json.
- causality_probe: real prefix-causality forward check on a local model.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import requests

from anne.config import ROOT


def remote_sha_check(repo_id: str, expected_sha256: str, token: Optional[str] = None) -> Dict[str, object]:
    """Ask the HF API for the file's server-side LFS sha256 and compare."""
    url = f"https://huggingface.co/api/models/{repo_id}/tree/main?recursive=false"
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    r = requests.get(url, headers=headers, timeout=30)
    r.raise_for_status()
    hit = None
    for f in r.json():
        if f.get("path") == "model.safetensors" and f.get("lfs"):
            hit = f["lfs"]
            size = f.get("size")
    if hit is None:
        return {"ok": False, "reason": "model.safetensors (LFS) not found in repo tree"}
    match = hit.get("oid", "").lower() == expected_sha256.lower()
    return {"ok": match,
            "server_sha256": hit.get("oid"),
            "server_size": size,
            "expected_sha256": expected_sha256,
            "reason": "sha256 match" if match else "sha256 MISMATCH"}


def local_header_audit(model_dir: str) -> Dict[str, object]:
    """Real expert-inventory check of a local model directory."""
    d = Path(model_dir)
    cfg = json.loads((d / "config.json").read_text())
    st = d / "model.safetensors"
    if not st.exists():
        return {"ok": False, "reason": "model.safetensors not present locally"}
    from anne.audit import parse_safetensors_header
    hdr = parse_safetensors_header(st)
    n_layers = cfg["num_hidden_layers"]
    n_experts = cfg["num_experts"]
    # find the tensor prefix the checkpoint actually uses
    pre = None
    for cand in ("model.language_model.layers.", "model.layers."):
        if f"{cand}0.mlp.experts.0.gate_proj.weight" in hdr or \
           f"{cand}0.mlp.experts.gate_up_proj" in hdr:
            pre = cand
            break
    missing = []
    if pre is None:
        missing.append("no expert tensors found under any known prefix")
    else:
        for L in range(n_layers):
            if not (f"{pre}{L}.mlp.experts.0.gate_proj.weight" in hdr or
                    f"{pre}{L}.mlp.experts.gate_up_proj" in hdr):
                missing.append(L)
    routers = sum(1 for k in hdr if k.endswith(".mlp.gate.weight"))
    dtypes = sorted({v["dtype"] for v in hdr.values()})
    return {"ok": not missing,
            "tensors": len(hdr),
            "routers_found": routers,
            "expert_layers_missing": missing[:5],
            "dtypes": dtypes,
            "bytes": st.stat().st_size,
            "config": {"layers": n_layers, "experts": n_experts,
                       "moe_intermediate": cfg.get("moe_intermediate_size")}}


def causality_probe(model_dir: str, on_progress=None) -> Dict[str, object]:
    """Real causality check: perturbing a FUTURE token must not change
    past logits (prefix forward, compare position t-1)."""
    from anne_np.runner import Runner

    r = Runner(model_dir)
    eval_path = ROOT / "datasets/eval_seqs.npy"
    if eval_path.exists():
        seqs = list(np.load(eval_path, allow_pickle=True))
        seq = seqs[0][:220]
    else:                                  # regenerate from calibration data
        from anne.profiler import load_calibration_seqs
        seq = load_calibration_seqs(1)[0][:220]
    n = len(seq)
    if on_progress:
        on_progress("forward 1/2")
    h_full = r.forward(seq)
    if on_progress:
        on_progress("forward 2/2")
    h_short = r.forward(seq[: n - 1])
    # logit vector at the same position via dot with a fixed probe direction
    probe = np.ones(2048, np.float32)
    a = float((h_short[-1] * probe).sum())
    b = float((h_full[n - 2] * probe).sum())
    rel = abs(b - a) / (abs(a) + 1e-9)
    return {"ok": rel < 1e-3, "rel_diff": rel, "probe_len": n,
            "when": time.strftime("%Y-%m-%d %H:%M:%S")}
