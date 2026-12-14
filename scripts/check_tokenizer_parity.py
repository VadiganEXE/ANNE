#!/usr/bin/env python3
"""Phase B: tokenizer parity check between target and donor tokenizers.

Encodes representative text from every calibration domain plus edge cases
with BOTH tokenizers and compares token IDs. Equal vocabulary sizes do not
prove parity; this measures it directly.
"""
import json
from pathlib import Path

import requests
from tokenizers import Tokenizer

ROOT = Path("/home/z/my-project/ANNE")
DEST = ROOT / "basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated"
DONOR_TOK_DIR = ROOT / "basemodels/Qwen4-35B-A3B-Unbound-tokenizer"
DONOR_REPO = "nokeepai/Qwen4-35B-A3B-Unbound"

# 1. fetch donor tokenizer files (small)
DONOR_TOK_DIR.mkdir(parents=True, exist_ok=True)
for fname, sub in (("tokenizer.json", "tokenizer-compat"), ("tokenizer_config.json", "")):
    p = DONOR_TOK_DIR / fname
    if p.exists():
        continue
    path = f"{sub}/{fname}" if sub else fname
    r = requests.get(f"https://huggingface.co/{DONOR_REPO}/resolve/main/{path}", timeout=120)
    r.raise_for_status()
    p.write_bytes(r.content)
    print(f"fetched donor {path}: {len(r.content)} bytes")

tgt = Tokenizer.from_file(str(DEST / "tokenizer.json"))
don = Tokenizer.from_file(str(DONOR_TOK_DIR / "tokenizer.json"))
print(f"target vocab: {tgt.get_vocab_size()}")
print(f"donor vocab:  {don.get_vocab_size()}")

samples = []
for name in ("gsm8k", "humaneval", "arc", "wikitext"):
    rows = [json.loads(l)["text"] for l in open(ROOT / f"datasets/{name}.jsonl")]
    samples.append((f"{name}[0]", rows[0]))
    samples.append((f"{name}[7]", rows[7]))
samples += [
    ("prompt-fr", "The capital of France is"),
    ("prompt-code", "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot"),
    ("unicode", "量子计算与人工智能的融合 — émulsion — 日本語のテキスト — 3.14159 × 10²³"),
    ("emoji-edge", "mixed 🙂 emoji and <think> tags and special <|im_end|> tokens"),
    ("numbers", "1,234,567.890 -42 0x1F 3e-9 1_000_000"),
]

report = {"target_vocab": tgt.get_vocab_size(), "donor_vocab": don.get_vocab_size(),
          "cases": [], "identical_count": 0}
for label, text in samples:
    a = tgt.encode(text, add_special_tokens=False).ids
    b = don.encode(text, add_special_tokens=False).ids
    same = a == b
    report["identical_count"] += int(same)
    report["cases"].append({
        "case": label, "identical": same,
        "target_ids_len": len(a), "donor_ids_len": len(b),
        "target_first10": a[:10], "donor_first10": b[:10],
        "text_chars": len(text),
    })
    status = "IDENTICAL" if same else "DIFFERENT"
    print(f"{label:16s} {status:9s} tgt={len(a):4d} ids  don={len(b):4d} ids  "
          f"first10 match={a[:10]==b[:10]}")

report["all_identical"] = report["identical_count"] == len(samples)
print(f"\n{report['identical_count']}/{len(samples)} cases identical -> "
      f"{'FULL PARITY' if report['all_identical'] else 'TOKENIZERS DIFFER'}")
out = ROOT / "state/run5/tokenizer_parity.json"
out.write_text(json.dumps(report, indent=2))
print(f"written: {out}")
