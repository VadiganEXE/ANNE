"""Smoke test: real base model forward + NLL + greedy generation."""
import sys, json
sys.path.insert(0, '/home/z/my-project/anne_github')
from pathlib import Path
import numpy as np

from anne.model_forward import Qwen35MoeRunner
from anne.dataset_loader import DatasetLoader

base = Path('/home/z/my-project/anne_github/basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated')
runner = Qwen35MoeRunner(base, 24 * 1024**3)
print("prefix:", runner.prefix, "| layers:", runner.L, "| experts:", runner.num_experts,
      "| top_k:", runner.top_k, "| vocab:", runner.vocab, "| hidden:", runner.H)

loader = DatasetLoader(base, max_seq_len=256)
loader.load_files([Path('/home/z/my-project/anne_github/datasets/gsm8k_train.jsonl'),
                   Path('/home/z/my-project/anne_github/datasets/humaneval.jsonl'),
                   Path('/home/z/my-project/anne_github/datasets/arc_challenge.jsonl')])
print("sequences loaded:", len(loader.seqs))

# forward
seqs = loader.seqs[:3]
h = runner.forward(seqs[0][0])
assert (h == h).all(), "NaN in hidden states"
print("forward OK | hidden:", h.shape, "| mean|h|:", float(np.abs(h).mean()))

# NLL on 4 sequences
nll = runner.nll(seqs + loader.seqs[3:5])
print(f"NLL(5 seqs) = {nll:.4f}")
assert np.isfinite(nll) and 0 < nll < 12, "implausible NLL"

# greedy generation
from tokenizers import Tokenizer
tok = Tokenizer.from_file(str(base / "tokenizer.json"))
ids = np.array(tok.encode("The capital of France is", add_special_tokens=False).ids, np.int64)
out = runner.greedy_generate(ids, max_new=12)
print("greedy:", repr(tok.decode(out)))

runner.drop_heavy_cache()
print("SMOKE OK")
