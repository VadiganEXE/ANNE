"""Live base-model analysis: real router profiling on calibration data.

Runs a genuine forward pass (anne_np numpy runner — no torch required),
records which experts the router actually selects per layer, and ranks
replacement candidates. The ranking explains itself: it orders by lowest
measured activation in THIS pass and always shows the caveat that rarely
activated experts are not automatically weak.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np

from anne.config import STATE_DIR, ROOT

PROFILE_PATH = STATE_DIR / "quick_profile.json"


def load_calibration_seqs(n_seqs: int) -> List[np.ndarray]:
    """Rebuild the calibration set exactly as build_datasets.py did
    (gsm8k + humaneval + arc, shuffled with seed 1337)."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(
        str(ROOT / "basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated/tokenizer.json"))
    seqs = []
    for name in ("gsm8k", "humaneval", "arc"):
        p = ROOT / "datasets" / f"{name}.jsonl"
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            t = json.loads(line)["text"]
            a = np.array(tok.encode(t, add_special_tokens=False).ids, np.int64)[:512]
            if len(a) >= 8:
                seqs.append(a)
    random.Random(1337).shuffle(seqs)
    return seqs[:n_seqs]


def quick_profile(model_dir: str, n_seqs: int, on_progress: Callable,
                  is_cancelled: Callable[[], bool]) -> Optional[dict]:
    """Real profiling pass. Returns a dict of measured facts, or None if cancelled."""
    import gc
    from anne_np.runner import Runner, rmsnorm, P

    r = Runner(model_dir)
    seqs = load_calibration_seqs(n_seqs)
    n_tokens = int(sum(len(s) for s in seqs))
    on_progress("start", {"seqs": len(seqs), "tokens": n_tokens,
                           "layers": r.L, "experts": r.E, "top_k": r.topk})

    freq = {L: np.zeros(r.E, np.int64) for L in range(r.L)}
    weight_sum = {L: np.zeros(r.E, np.float64) for L in range(r.L)}
    t0 = time.time()
    done_tokens = 0
    for si, s in enumerate(seqs):
        if is_cancelled():
            return None
        h = r.embed_rows(s)
        for L in range(r.L):
            cos, sin = r.rope_tables(len(s))
            hn = rmsnorm(h, r.w(P + f"layers.{L}.input_layernorm.weight"))
            if L in r.linear_layers:
                a = r.linear_attn(hn, L)
            else:
                a = r.full_attn(hn, L, cos, sin)
            h = h + a
            hn2 = rmsnorm(h, r.w(P + f"layers.{L}.post_attention_layernorm.weight"))
            logits = hn2 @ r.w(P + f"layers.{L}.mlp.gate.weight").T
            probs = np.exp(logits - logits.max(-1, keepdims=True))
            probs = probs / probs.sum(-1, keepdims=True)
            idx = np.argsort(-probs, 1, kind="stable")[:, :r.topk]
            sel = np.take_along_axis(probs, idx, 1)
            for e in idx.ravel():
                freq[L][e] += 1
            np.add.at(weight_sum[L], idx.ravel(), sel.ravel())
            m = r.moe(hn2, L)
            h = h + m
            del hn, hn2, a, m, logits, probs, idx, sel
        done_tokens += len(s)
        gc.collect()
        on_progress("seq", {"i": si + 1, "n": len(seqs),
                            "tokens": done_tokens,
                            "sec": round(time.time() - t0, 1)})

    # measured aggregates
    layers = {}
    all_counts = []
    for L in range(r.L):
        tot = int(freq[L].sum())
        per = freq[L] / max(tot, 1)
        layers[str(L)] = {
            "selections": freq[L].tolist(),
            "never_selected": int((freq[L] == 0).sum()),
            "freq": per.tolist(),
            "mean_weight": (weight_sum[L] / np.maximum(freq[L], 1)).tolist(),
        }
        all_counts.extend(freq[L].tolist())

    counts = np.array(all_counts)
    # replacement candidates: lowest measured activation first (quick pass),
    # with the standing caveat displayed in the UI
    cands = []
    for L in range(r.L):
        for e in range(r.E):
            cands.append((int(freq[L][e]), L, e))
    cands.sort(key=lambda t: (t[0], t[1], t[2]))

    result = {
        "model_dir": model_dir,
        "seqs": len(seqs),
        "tokens": n_tokens,
        "seconds": round(time.time() - t0, 1),
        "when": time.strftime("%Y-%m-%d %H:%M:%S"),
        "layers": layers,
        "expert_totals": {"mean": float(counts.mean()), "min": int(counts.min()),
                          "max": int(counts.max()), "zero": int((counts == 0).sum())},
        "candidates_low_first": cands[:40],
    }
    PROFILE_PATH.write_text(json.dumps(result))
    return result


def load_saved_profile() -> Optional[dict]:
    if PROFILE_PATH.exists():
        try:
            return json.loads(PROFILE_PATH.read_text())
        except json.JSONDecodeError:
            return None
    return None
