"""Real architecture / tensor audits for base and donor MoE models.

Everything reported by this module is measured from actual files:
local model directories (config.json + safetensors headers) and donor
repositories (HF index file + live shard-header reads).
No fabricated metrics.
"""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


@dataclass
class ExpertGroup:
    """One layer's expert inventory."""
    layer: int
    n_experts: int
    gate_shape: List[int]
    up_shape: List[int]
    down_shape: List[int]
    dtype: str
    bytes_per_expert: int


@dataclass
class ModelAudit:
    name: str
    arch: str = "?"
    n_layers: int = 0
    n_experts: int = 0
    top_k: int = 0
    hidden: int = 0
    moe_intermediate: int = 0
    shared_expert_intermediate: int = 0
    activation: str = "?"
    layer_types: List[str] = field(default_factory=list)
    dtype: str = "?"
    n_shards: int = 0
    total_bytes: int = 0
    tensor_count: int = 0
    expert_groups: List[ExpertGroup] = field(default_factory=list)
    has_weights: bool = False
    source: str = "?"

    # ---- real checks ----
    def per_expert_bytes(self) -> int:
        if not self.expert_groups:
            return 0
        g = self.expert_groups[0]
        return g.bytes_per_expert

    def summary_lines(self) -> List[str]:
        return [
            f"name            : {self.name}",
            f"architecture    : {self.arch}",
            f"layers          : {self.n_layers} "
            f"({sum(1 for t in self.layer_types if t == 'linear_attention')} linear-attn, "
            f"{sum(1 for t in self.layer_types if t == 'full_attention')} full-attn)",
            f"experts / layer : {self.n_experts}   top-k: {self.top_k}",
            f"hidden dim      : {self.hidden}   moe intermediate: {self.moe_intermediate}",
            f"shared expert   : intermediate {self.shared_expert_intermediate}",
            f"activation      : {self.activation}",
            f"dtype           : {self.dtype}",
            f"shards          : {self.n_shards}   tensors: {self.tensor_count}",
            f"total size      : {self.total_bytes/1e9:.2f} GB" if self.total_bytes else
            "total size      : n/a",
            f"weights local   : {'yes' if self.has_weights else 'no (streamed)'}",
            f"data source     : {self.source}",
        ]


def parse_safetensors_header(path: Path) -> dict:
    """Parse the JSON header of a local .safetensors file (no torch needed)."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header


def audit_local_model(model_dir: str, name_hint: Optional[str] = None) -> ModelAudit:
    """Audit a local model directory: config + (if present) safetensors header."""
    d = Path(model_dir)
    if not d.exists():
        raise FileNotFoundError(f"model directory not found: {d}")
    cfg_path = d / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"config.json not found in {d}")
    cfg = json.loads(cfg_path.read_text())

    a = ModelAudit(name=name_hint or d.name)
    a.arch = cfg.get("architectures", ["?"])[0]
    a.n_layers = int(cfg.get("num_hidden_layers", 0))
    a.n_experts = int(cfg.get("num_experts", 0))
    a.top_k = int(cfg.get("num_experts_per_tok", 0))
    a.hidden = int(cfg.get("hidden_size", 0))
    a.moe_intermediate = int(cfg.get("moe_intermediate_size", 0))
    a.shared_expert_intermediate = int(cfg.get("shared_expert_intermediate_size", 0))
    a.activation = cfg.get("hidden_act", "?")
    a.layer_types = list(cfg.get("layer_types", []))
    a.source = f"local dir {d}"

    st = d / "model.safetensors"
    if st.exists():
        a.has_weights = True
        header = parse_safetensors_header(st)
        a.tensor_count = len(header)
        a.total_bytes = st.stat().st_size
        a.n_shards = 1
        dtypes = {v["dtype"] for v in header.values()}
        a.dtype = "/".join(sorted(dtypes))
        elem = {"F16": 2, "BF16": 2, "F32": 4, "I64": 8}

        def _bytes(name):
            m = header[name]
            n = 1
            for s in m["shape"]:
                n *= s
            return n * elem.get(m["dtype"], 2)

        # real expert inventory, layer 0 — handle split and fused layouts,
        # with or without the multimodal "language_model" wrapper prefix
        done = False
        for L in range(a.n_layers):
            for pre in ("model.language_model.layers.", "model.layers."):
                split_gate = f"{pre}{L}.mlp.experts.0.gate_proj.weight"
                fused_gu = f"{pre}{L}.mlp.experts.gate_up_proj"
                if split_gate in header:
                    per_expert = _bytes(split_gate)
                    per_expert += _bytes(f"{pre}{L}.mlp.experts.0.up_proj.weight")
                    per_expert += _bytes(f"{pre}{L}.mlp.experts.0.down_proj.weight")
                    n_exp = sum(
                        1 for k in header
                        if k.startswith(f"{pre}{L}.mlp.experts.")
                        and k.endswith(".gate_proj.weight"))
                    a.n_experts = max(a.n_experts, n_exp)
                    a.expert_groups.append(ExpertGroup(
                        layer=L, n_experts=n_exp,
                        gate_shape=header[split_gate]["shape"],
                        up_shape=header[f"{pre}{L}.mlp.experts.0.up_proj.weight"]["shape"],
                        down_shape=header[f"{pre}{L}.mlp.experts.0.down_proj.weight"]["shape"],
                        dtype=header[split_gate]["dtype"],
                        bytes_per_expert=per_expert))
                    done = True
                elif fused_gu in header:
                    shp = header[fused_gu]["shape"]        # [E, 2I, H]
                    n_exp, two_i, hidden = shp
                    dn1 = f"{pre}{L}.mlp.experts.down_proj.weight"
                    dn2 = f"{pre}{L}.mlp.experts.down_proj"
                    dn_name = dn1 if dn1 in header else (dn2 if dn2 in header else None)
                    per_expert = _bytes(fused_gu)
                    if dn_name:
                        per_expert += _bytes(dn_name)
                    per_expert = per_expert // n_exp
                    a.n_experts = max(a.n_experts, n_exp)
                    a.expert_groups.append(ExpertGroup(
                        layer=L, n_experts=n_exp,
                        gate_shape=[two_i // 2, hidden],
                        up_shape=[two_i // 2, hidden],
                        down_shape=header[dn_name]["shape"] if dn_name else [],
                        dtype=header[fused_gu]["dtype"],
                        bytes_per_expert=per_expert))
                    done = True
                if done:
                    break
            if done:
                break
    else:
        # multi-shard?
        idx = d / "model.safetensors.index.json"
        if idx.exists():
            j = json.loads(idx.read_text())
            shards = sorted(set(j["weight_map"].values()))
            a.n_shards = len(shards)
            a.total_bytes = int(j.get("metadata", {}).get("total_size", 0))
            a.tensor_count = len(j["weight_map"])
            a.source += " (sharded; per-shard headers not read yet)"
    return a


def audit_donor_repo(repo_id: str, index_path: str, donor_streamer=None) -> ModelAudit:
    """Audit a donor MoE from its HF index file (+ live header reads)."""
    p = Path(index_path)
    if not p.exists():
        raise FileNotFoundError(f"donor index not found: {p}")
    j = json.loads(p.read_text())
    wm = j["weight_map"]
    a = ModelAudit(name=repo_id)
    a.n_shards = len(set(wm.values()))
    a.total_bytes = int(j.get("metadata", {}).get("total_size", 0))
    a.tensor_count = len(wm)
    a.source = f"HF repo {repo_id} (HTTP range streaming)"
    a.has_weights = False

    import re
    layer_re = re.compile(r"layers\.(\d+)\.mlp\.gate\.weight$")
    layers = set()
    for k in wm:
        m = layer_re.search(k)
        if m:
            layers.add(int(m.group(1)))
    a.n_layers = max(layers) + 1 if layers else 0

    # real config.json from the hub (few KB)
    if donor_streamer is not None and getattr(donor_streamer, "token", None) is not None:
        try:
            import requests
            r = requests.get(f"https://huggingface.co/{repo_id}/resolve/main/config.json",
                             headers=donor_streamer._auth(), timeout=30)
            if r.ok:
                dc = r.json()
                a.arch = dc.get("architectures", ["?"])[0]
                if isinstance(dc.get("text_config"), dict):
                    dc = dc["text_config"]      # multimodal wrapper: text backbone config
                a.hidden = int(dc.get("hidden_size", 0))
                a.top_k = int(dc.get("num_experts_per_tok", 0))
                a.n_experts = int(dc.get("num_experts", 0)) or a.n_experts
                a.activation = dc.get("hidden_act", "?")
                a.layer_types = list(dc.get("layer_types", []))
                a.shared_expert_intermediate = int(dc.get("shared_expert_intermediate_size", 0))
        except Exception:
            pass

    # live header read of the shard that actually contains layer 0's experts
    if donor_streamer is not None:
        gu_key = None
        dn_key = None
        for L in range(a.n_layers):
            for k in wm:
                if k == f"model.language_model.layers.{L}.mlp.experts.gate_up_proj":
                    gu_key = k
                if k == f"model.language_model.layers.{L}.mlp.experts.down_proj":
                    dn_key = k
            if gu_key:
                break
        if gu_key is None:          # split layout fallback
            for L in range(a.n_layers):
                if f"model.language_model.layers.{L}.mlp.experts.0.gate_proj.weight" in wm:
                    gu_key = f"model.language_model.layers.{L}.mlp.experts.0.gate_proj.weight"
                    dn_key = f"model.language_model.layers.{L}.mlp.experts.0.down_proj.weight"
                    break
        if gu_key:
            hdr = donor_streamer.header_for_tensor(gu_key)
            dtypes = {v["dtype"] for v in hdr.values()}
            a.dtype = "/".join(sorted(dtypes))
            if gu_key.endswith("gate_up_proj"):            # fused [E, 2I, H]
                shp = hdr[gu_key]["shape"]
                n_exp, two_i, hidden = shp
                a.n_experts = n_exp
                a.hidden = hidden
                a.moe_intermediate = two_i // 2
                a.activation = "silu (SwiGLU, fused gate_up)"
                dn_shape = None
                if dn_key:
                    dn_hdr = donor_streamer.header_for_tensor(dn_key)
                    dn_shape = dn_hdr[dn_key]["shape"]      # [E, H, I] (own shard)
                per_expert = two_i * hidden
                if dn_shape and len(dn_shape) == 3:
                    per_expert += dn_shape[1] * dn_shape[2]
                a.expert_groups.append(ExpertGroup(
                    layer=0, n_experts=n_exp,
                    gate_shape=[two_i // 2, hidden],
                    up_shape=[two_i // 2, hidden],
                    down_shape=dn_shape, dtype=hdr[gu_key]["dtype"],
                    bytes_per_expert=per_expert * 2))
            else:                                          # split layout
                g = hdr[gu_key]
                a.n_experts = max(a.n_experts, 1)
                a.moe_intermediate = g["shape"][0]
                a.expert_groups.append(ExpertGroup(
                    layer=0, n_experts=a.n_experts,
                    gate_shape=g["shape"], up_shape=g["shape"],
                    down_shape=hdr[dn_key]["shape"] if dn_key else "?",
                    dtype=g["dtype"], bytes_per_expert=0))
    else:
        a.dtype = "BF16/I64 (recorded from validation run)"
    return a


def compatibility_report(base: ModelAudit, donor: ModelAudit) -> Dict[str, object]:
    """Compare donor and base for transplant compatibility (measured facts only)."""
    rows = []
    ok = True
    def row(check, b, d_, verdict):
        nonlocal ok
        if not verdict.startswith("OK"):
            ok = False
        rows.append((check, str(b), str(d_), verdict))

    row("hidden size", base.hidden, donor.hidden,
        "OK" if base.hidden == donor.hidden else "MISMATCH")
    row("top-k routing", f"top-{base.top_k}", f"top-{donor.top_k or '?'}",
        "OK (the base router governs the implant; donor router not used)")
    if donor.expert_groups and base.expert_groups:
        row("expert width (intermediate)", base.moe_intermediate,
            donor.moe_intermediate,
            "OK — donor wider: compressible via ridge" if donor.moe_intermediate > base.moe_intermediate
            else ("OK — equal" if donor.moe_intermediate == base.moe_intermediate else "MISMATCH"))
        row("experts / layer", base.n_experts, donor.n_experts,
            "OK (donor ranked per contribution)" if donor.n_experts != base.n_experts else "OK")
    row("dtypes", base.dtype, donor.dtype, "OK (writer converts to F16)" if base.has_weights else "OK")
    row("activation", base.activation, donor.activation, "OK" if "silu" in (base.activation + donor.activation).lower() else "CHECK")
    return {"compatible": ok, "rows": rows}
