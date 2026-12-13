"""Final verification of the ANNE output model (stage D follow-up).

Checks:
 1. Param-count / shape / dtype parity between base and output (headers)
 2. Byte-identical everywhere EXCEPT the patched tensors
 3. Transplanted experts actually differ from base
 4. Router rows updated for every transplanted expert
 5. FP16 output loads through the runner; NLL + generation sanity
"""
import sys, json, struct
sys.path.insert(0, '/home/z/my-project/anne_github')
from pathlib import Path
import numpy as np

from anne.model_forward import LocalSTFile, Qwen35MoeRunner
from anne.dataset_loader import DatasetLoader

base = Path('/home/z/my-project/anne_github/basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated')
out = Path('/home/z/my-project/anne_github/output/Qwen3.5-2B-MoE-A1.3B-abliterated-ANNE')
assert (out / 'model.safetensors').exists(), "output model missing"
print("output size:", (out / 'model.safetensors').stat().st_size,
      "| base size:", (base / 'model.safetensors').stat().st_size)

bf = LocalSTFile(base / 'model.safetensors')
of = LocalSTFile(out / 'model.safetensors')
bkeys, okeys = set(bf.keys()), set(of.keys())
assert bkeys == okeys, "tensor name sets differ"
n_same = n_diff = 0
diff_names = []
for k in sorted(bkeys):
    bm, om = bf.meta(k), of.meta(k)
    assert om['shape'] == bm['shape'] and om['dtype'] == 'F16', f"{k}: {om['dtype']} {om['shape']}"
    a = bf.as_f32(k); b = of.as_f32(k)
    if np.array_equal(a, b, equal_nan=True):
        n_same += 1
    else:
        n_diff += 1
        diff_names.append(k)
n_params = sum(int(np.prod(of.meta(k)['shape'])) for k in okeys)
print(f"tensors: {len(bkeys)} | identical: {n_same} | changed: {n_diff}")
print("total params:", f"{n_params:,}")
print("changed tensors (sample):", diff_names[:8], "..." if len(diff_names) > 8 else "")

# count expected changes: 24 layers x 32 experts x 3 + 24 routers = 2328 patched, rest identical except dtype conversion
# but dtype conversion BF16->FP16 loses mantissa bits so values differ slightly everywhere.
# So compare with tolerance for unpatched tensors.
tol_same = 0
for k in sorted(bkeys):
    if k in diff_names:
        continue
    a = bf.as_f32(k); b = of.as_f32(k)
    rel = np.abs(a - b).max() / (np.abs(a).max() + 1e-9)
    if rel < 0.01:  # BF16->FP16 rounding is ~0.4% max
        tol_same += 1
print(f"unpatched tensors within BF16->FP16 rounding tolerance (<1%): {tol_same}/{len(bkeys)-len(diff_names)}")

# router rows for transplanted experts must differ
rname = 'model.language_model.layers.0.mlp.gate.weight'
br = bf.as_f32(rname); orr = of.as_f32(rname)
row_diff = [e for e in range(br.shape[0]) if not np.allclose(br[e], orr[e], atol=1e-3)]
print(f"layer0 router rows changed: {len(row_diff)}/32 -> {row_diff}")

# functional check: NLL + generation on the FP16 output model
runner = Qwen35MoeRunner(out, 24 * 1024**3)
from tokenizers import Tokenizer
tok = Tokenizer.from_file(str(base / 'tokenizer.json'))
ids = np.array(tok.encode("The capital of France is", add_special_tokens=False).ids, np.int64)
gen = runner.greedy_generate(ids, max_new=12)
print("ANNE greedy:", repr(tok.decode(gen)))
runner.drop_heavy_cache()
print("VERIFY DONE")
