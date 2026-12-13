"""A1 ground-truth parity: torch/transformers vs anne_np on the base model.

Runs identical sequences through both, compares per-position NLL, and
evaluates the F16-rounding convention in anne_np/stfile.py:
  variant 'f16' : stfile.f32  — BF16 widened, then rounded to F16 (current)
  variant 'bf16': exact BF16 widened, no F16 rounding
This decides the evaluator convention for the whole overhaul: the output
checkpoint is written in FP16, so parity must be established per convention.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from anne_np.stfile import STFile  # noqa: E402
from anne_np import runner as R  # noqa: E402

MODEL = ROOT / 'basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated'
SEQS = list(np.load(ROOT / 'datasets/eval_seqs.npy', allow_pickle=True))[:6]


class F32Exact:
    """BF16 widened to fp32, kept as-is (no F16 rounding)."""

    def __init__(self, path):
        self.t = STFile(path)

    def f32(self, k):
        m = self.t.meta(k)
        w = np.frombuffer(self.t.raw(k), dtype=np.uint16)
        x = (w.astype(np.uint32) << 16).view(np.float32)
        return x.reshape(m['shape'])


def np_nll_variant(mdir, variant):
    """NLL of the first N eval seqs with a chosen weight-conversion convention."""
    orig_f32 = R.Runner.w
    if variant == 'bf16':
        f = F32Exact(str(mdir) + '/model.safetensors')

        def w2(self, k):
            try:
                return f.f32(k)
            except ValueError:
                return orig_f32(self, k)
        R.Runner.w = w2
        try:
            r = R.Runner(str(mdir))
            return r.nll(SEQS, prog=99)
        finally:
            R.Runner.w = orig_f32
    r = R.Runner(str(mdir))
    return r.nll(SEQS, prog=99)


def torch_nll(mdir, dtype):
    """NLL via transformers with the model loaded in a given dtype."""
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(mdir, dtype=dtype)
    m.eval()
    outs = []
    with torch.no_grad():
        for ids in SEQS:
            hf = m(input_ids=torch.tensor([ids]), use_cache=False).logits[0, :-1].float()
            lp = torch.log_softmax(hf, -1)[np.arange(len(ids) - 1), np.asarray(ids[1:])]
            outs.append(-lp.mean().item())
    del m
    return float(np.mean(outs))


if __name__ == '__main__':
    print(f'{len(SEQS)} seqs, lens: {[len(s) for s in SEQS]}')
    t_bf16 = torch_nll(MODEL, torch.bfloat16)
    t_f32 = torch_nll(MODEL, torch.float32)
    n_f16 = np_nll_variant(MODEL, 'f16')
    n_bf16 = np_nll_variant(MODEL, 'bf16')
    print(f'torch bf16 : {t_bf16:.4f}')
    print(f'torch fp32 : {t_f32:.4f}')
    print(f'anne_np f16-rounded (current): {n_f16:.4f}')
    print(f'anne_np bf16-exact          : {n_bf16:.4f}')
    print('VERDICT:', 'AGREE' if abs(n_bf16 - t_f32) < 0.15 else 'DISAGREE — evaluator needs fixing')
