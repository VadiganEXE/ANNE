"""Lean stage-D verification: one model per process, never decoding full
tensors. Compares base vs output at the u16 byte level in bands.

Usage: verify_lean.py audit | nll MODEL_DIR | gen MODEL_DIR
"""
import sys, json, struct
sys.path.insert(0, '/home/z/my-project/anne_github')
from pathlib import Path
import numpy as np

MODE, ARG = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else '')
BASE = Path('/home/z/my-project/anne_github/basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated')
OUT = Path('/home/z/my-project/anne_github/output/Qwen3.5-2B-MoE-A1.3B-abliterated-ANNE')
from anne.model_forward import LocalSTFile


def u16_bands(f: 'LocalSTFile', k: str):
    """Yield (rows_slice, u16 ndarray) bands of a tensor, never full-size."""
    m = f.meta(k)
    s = f.data_start + m["data_offsets"][0]
    rows = m["shape"][0]
    row_n = int(np.prod(m["shape"][1:])) if len(m["shape"]) > 1 else 1
    per_row = row_n * 2  # bytes
    step = max(1, min(rows, 16 * 1024 * 1024 // max(per_row, 1)))  # ≤16 MB per band
    mm = f.mm
    for r0 in range(0, rows, step):
        r1 = min(r0 + step, rows)
        b0 = s + r0 * per_row
        b1 = s + r1 * per_row
        yield slice(r0, r1), np.frombuffer(mm[b0:b1], dtype=np.uint16, count=(r1-r0)*row_n).reshape(r1-r0, row_n)


def f32(x: np.ndarray, is_f16: bool) -> np.ndarray:
    if is_f16:
        return x.view(np.float16).astype(np.float32)
    return (x.astype(np.uint32) << 16).view(np.float32)


if MODE == 'audit':
    bf, of = LocalSTFile(BASE / 'model.safetensors'), LocalSTFile(OUT / 'model.safetensors')
    assert set(bf.keys()) == set(of.keys()), "name sets differ"
    b_is_f16 = bf.meta(next(iter(bf.keys())))['dtype'] == 'F16' if False else bf.meta('model.language_model.layers.0.mlp.gate.weight')['dtype'] == 'F16'
    n_same = n_diff = 0
    diff_names = []
    for k in sorted(bf.keys()):
        bm, om = bf.meta(k), of.meta(k)
        assert om['shape'] == bm['shape'], f"{k} shape differs"
        assert om['dtype'] == 'F16', f"{k} output not FP16: {om['dtype']}"
        # byte-identical? rounding-only? really changed?
        status = 'same'
        for (band, bu), (_, ou) in zip(u16_bands(bf, k), u16_bands(of, k)):
            bu8, ou8 = bu.tobytes(), ou.tobytes()
            if bu8 == ou8:
                continue  # identical band
            a, b = f32(bu, b_is_f16), f32(ou, True)
            rel = float(np.abs(a - b).max() / (np.abs(a).max() + 1e-9))
            if rel > 0.01:
                status = 'diff'
                break
            status = 'round'  # within BF16->FP16 rounding so far
        if status == 'diff':
            n_diff += 1; diff_names.append(k)
        else:
            n_same += 1
    print(f"tensors {len(bf.keys())}: unchanged/rounding {n_same}, really-changed {n_diff}")
    print("changed sample:", diff_names[:6], f"total {len(diff_names)}")
    # router rows layer 0
    rname = 'model.language_model.layers.0.mlp.gate.weight'
    br = np.concatenate([b for _, b in u16_bands(bf, rname)], 0)
    orr = np.concatenate([b for _, b in u16_bands(of, rname)], 0)
    brf, orf = f32(br, b_is_f16), f32(orr, True)
    changed = [e for e in range(32) if not np.allclose(brf[e], orf[e], atol=1e-3)]
    print(f"layer0 router rows changed: {len(changed)}/32")
    n_params = sum(int(np.prod(of.meta(k)['shape'])) for k in of.keys())
    print(f"params: {n_params:,}")
    print("AUDIT DONE")

elif MODE == 'nll':
    from anne.dataset_loader import DatasetLoader
    from anne.model_forward import Qwen35MoeRunner
    model = Path(ARG)
    loader = DatasetLoader(BASE, max_seq_len=512)
    loader.load_files(['/home/z/my-project/anne_github/datasets/gsm8k_train.jsonl',
                       '/home/z/my-project/anne_github/datasets/humaneval.jsonl',
                       '/home/z/my-project/anne_github/datasets/arc_challenge.jsonl'])
    import random
    rng = random.Random(1337)
    mixed = list(loader.seqs); rng.shuffle(mixed)
    eval_seqs = mixed[120:120+48]
    runner = Qwen35MoeRunner(model, 3 * 1024**3)
    nll = runner.nll(eval_seqs)
    print(f"NLL[{model.name}] = {nll:.4f}")
    runner.drop_heavy_cache()

elif MODE == 'gen':
    from anne.model_forward import Qwen35MoeRunner
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(BASE / 'tokenizer.json'))
    model = Path(ARG)
    runner = Qwen35MoeRunner(model, 3 * 1024**3)
    prompts = ["The capital of France is",
               "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot",
               "Write one sentence about the ocean."]
    for p in prompts:
        ids = np.array(tok.encode(p, add_special_tokens=False).ids, np.int64)
        t0 = __import__('time').time()
        gen = runner.greedy_generate(ids, max_new=12)
        print(f"PROMPT {p!r}\n  -> {tok.decode(gen)!r}  ({__import__('time').time()-t0:.0f}s)")
    runner.drop_heavy_cache()
print("DONE", MODE)
