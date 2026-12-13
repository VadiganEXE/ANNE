"""A1 divergence localizer: torch-ref vs anne_np, layer by layer, block by block.

Feeds the SAME initial hidden state (embedding rows) through:
  (A) real HF modules  (B) anne_np runner math
layer by layer; after each layer compares residual streams. If layer 0 already
diverges, drills into the sub-blocks (input_layernorm, linear attention or
full attention, post norm, shared expert, router, experts) to find the exact
broken operation. No guessing: measures, prints, and stops at first mismatch.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from transformers import AutoConfig  # noqa: E402
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as M  # noqa: E402

from anne_np.stfile import STFile  # noqa: E402
from anne_np import runner as R  # noqa: E402

sys.path.insert(0, str(ROOT / 'scripts'))
from a1_parity_stream import f32, rows, set_param, P  # noqa: E402

MODEL = ROOT / 'basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated'
SEQ = list(np.load(ROOT / 'datasets/eval_seqs.npy', allow_pickle=True))[0]


def diff(a, b, name, rtol=1e-4):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    if a.shape != b.shape:
        print(f'  {name}: SHAPE MISMATCH {a.shape} vs {b.shape}')
        return False
    d = np.abs(a - b)
    scale = max(np.abs(b).max(), np.abs(a).max(), 1e-9)
    rel = d.max() / scale
    ok = rel < rtol
    print(f'  {name}: max|Δ|={d.max():.5f} rel={rel:.6f} {"OK" if ok else "DIVERGED"}')
    return ok


def main():
    cfg = AutoConfig.from_pretrained(MODEL)
    st = STFile(str(MODEL / 'model.safetensors'))
    T = len(SEQ)
    print(f'seq len {T}')

    h_np = R.Runner(str(MODEL))
    # ---- embedding: SAME input for both paths (numpy F16 convention)
    e_n = h_np.embed_rows(np.asarray(SEQ))
    e_t = e_n.copy()
    if not diff(e_t, e_n, "embed", 1e-9): return

    cos, sin = R.Runner.rope_tables(T)
    pe = (torch.from_numpy(np.concatenate([cos,cos],1))[None], torch.from_numpy(np.concatenate([sin,sin],1))[None])

    h_t = torch.from_numpy(e_t.copy())
    h_n = e_n.copy()
    for L in (0, 1, 3, 10, 23):
        print(f'layer {L} ({cfg.layer_types[L]}):')
        pre = P + f'layers.{L}.'
        lin = cfg.layer_types[L] == 'linear_attention'
        # ---- input norm
        n_in_t = M.Qwen3_5MoeRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        set_param(n_in_t, 'weight', f32(st, pre + 'input_layernorm.weight'))
        with torch.no_grad():
            hn_t = n_in_t(h_t.unsqueeze(0)).squeeze(0).numpy()
        hn_n = R.rmsnorm(h_n, h_np.w(pre + 'input_layernorm.weight'))
        if not diff(hn_t, hn_n, ' input_layernorm', 1e-5):
            return
        # ---- attention
        if lin:
            A = M.Qwen3_5MoeGatedDeltaNet(cfg, L)
            q = pre + 'linear_attn.'
            set_param(A, 'in_proj_qkv.weight', f32(st, q + 'in_proj_qkv.weight'))
            set_param(A, 'in_proj_z.weight', f32(st, q + 'in_proj_z.weight'))
            set_param(A, 'in_proj_b.weight', f32(st, q + 'in_proj_b.weight'))
            set_param(A, 'in_proj_a.weight', f32(st, q + 'in_proj_a.weight'))
            set_param(A, 'conv1d.weight', f32(st, q + 'conv1d.weight'))
            set_param(A, 'A_log', f32(st, q + 'A_log'))
            set_param(A, 'dt_bias', f32(st, q + 'dt_bias'))
            set_param(A.norm, 'weight', f32(st, q + 'norm.weight'))
            set_param(A, 'out_proj.weight', f32(st, q + 'out_proj.weight'))
            with torch.no_grad():
                out = A(torch.from_numpy(hn_t).unsqueeze(0), cache=None, attention_mask=None)
            a_t = (out[0] if isinstance(out, tuple) else out).squeeze(0).numpy()
            a_n = h_np.linear_attn(hn_n, L)
        else:
            A = M.Qwen3_5MoeAttention(cfg, L)
            a = pre + 'self_attn.'
            set_param(A, 'q_proj.weight', f32(st, a + 'q_proj.weight'))
            set_param(A, 'k_proj.weight', f32(st, a + 'k_proj.weight'))
            set_param(A, 'v_proj.weight', f32(st, a + 'v_proj.weight'))
            set_param(A, 'o_proj.weight', f32(st, a + 'o_proj.weight'))
            set_param(A, 'q_norm.weight', f32(st, a + 'q_norm.weight'))
            set_param(A, 'k_norm.weight', f32(st, a + 'k_norm.weight'))
            with torch.no_grad():
                Tn = hn_t.shape[0]
                cmask = torch.where(
                    torch.triu(torch.ones(Tn, Tn, dtype=torch.bool), 1),
                    torch.tensor(float('-inf')), torch.zeros(Tn, Tn))
                out = A(torch.from_numpy(hn_t).unsqueeze(0), position_embeddings=pe, attention_mask=cmask[None, None], cache=None)
            a_t = (out[0] if isinstance(out, tuple) else out).squeeze(0).numpy()
            a_n = h_np.full_attn(hn_n, L, cos, sin)
        if not diff(a_t, a_n, ' attention_out', 2e-3):
            return
        h_t = h_t.numpy() if isinstance(h_t, torch.Tensor) else h_t
        h_n = h_n + a_n
        h_t = torch.from_numpy(h_t + a_t)
        # ---- post norm + moe
        n_post_t = M.Qwen3_5MoeRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        set_param(n_post_t, 'weight', f32(st, pre + 'post_attention_layernorm.weight'))
        with torch.no_grad():
            hn2_t = n_post_t(h_t.unsqueeze(0)).squeeze(0).numpy()
        hn2_n = R.rmsnorm(h_n, h_np.w(pre + 'post_attention_layernorm.weight'))
        if not diff(hn2_t, hn2_n, ' post_layernorm', 1e-5):
            return
        # moe: torch real
        moe = M.Qwen3_5MoeSparseMoeBlock(cfg)
        m = pre + 'mlp.'
        E = cfg.num_experts
        gu = np.concatenate([
            np.stack([f32(st, f'{m}experts.{e}.gate_proj.weight') for e in range(E)]),
            np.stack([f32(st, f'{m}experts.{e}.up_proj.weight') for e in range(E)]),
        ], axis=1)
        dn = np.stack([f32(st, f'{m}experts.{e}.down_proj.weight') for e in range(E)])
        set_param(moe.experts, 'gate_up_proj', gu)
        set_param(moe.experts, 'down_proj', dn)
        set_param(moe.gate, 'weight', f32(st, m + 'gate.weight'))
        set_param(moe.shared_expert, 'gate_proj.weight', f32(st, m + 'shared_expert.gate_proj.weight'))
        set_param(moe.shared_expert, 'up_proj.weight', f32(st, m + 'shared_expert.up_proj.weight'))
        set_param(moe.shared_expert, 'down_proj.weight', f32(st, m + 'shared_expert.down_proj.weight'))
        set_param(moe, 'shared_expert_gate.weight', f32(st, m + 'shared_expert_gate.weight'))
        with torch.no_grad():
            y_t = moe(torch.from_numpy(hn2_t).unsqueeze(0)).squeeze(0).numpy()
        y_n = h_np.moe(hn2_n, L)
        if not diff(y_t, y_n, ' moe_out', 2e-3):
            # drill in: router and experts separately
            print('  -- drilling into moe --')
            logits_t = (torch.from_numpy(hn2_t) @ f32(st, m + 'gate.weight').T).numpy()
            logits_n = hn2_n @ h_np.w(m + 'gate.weight').T
            if not diff(logits_t, logits_n, ' router_logits', 1e-5):
                return
            # per-expert compare for the experts the np picks
            idx_t = np.argsort(-logits_t, 1, kind='stable')[:, :h_np.topk]
            print(f'   torch topk@12 = {idx_t[0][:6].tolist()}')
            print(f'   numpy  topk@12 = {np.argsort(-logits_n,1,kind="stable")[0][:6].tolist()}')
            return
        h_n = h_n + y_n
        h_t = torch.from_numpy(h_t.numpy() + y_t)
        diff(h_t.numpy(), h_n, ' residual_after_layer', 2e-3)
    print('localized check done')


if __name__ == '__main__':
    main()
