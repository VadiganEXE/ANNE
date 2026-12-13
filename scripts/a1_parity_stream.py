"""A1 ground truth via LAYER-STREAMED torch reference (no full model load).

Real HF modules (Qwen3_5Moe*), constructed via their __init__ (cheap), then
parameter-overwritten from the safetensors file via np.memmap. The residual
stream runs sequence-by-sequence; each layer's modules are discarded after
use, so peak RAM stays ~300 MB.

Layout note: the luvette base checkpoint stores SPLIT per-expert tensors
(experts.{e}.gate_proj / up_proj / down_proj), while HF's module expects the
STACKED fused layout (experts.gate_up_proj [E,2I,H], chunk(2) -> gate|up).
This mirrors what transformers' loader does at load time.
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

MODEL = ROOT / 'basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated'
SEQS = list(np.load(ROOT / 'datasets/eval_seqs.npy', allow_pickle=True))[:6]
P = 'model.language_model.'


def f32(st, name):
    """Tensor as fp32 numpy, BF16 widened; F16 kept as-is."""
    m = st.meta(name)
    w = np.frombuffer(st.raw(name), dtype=np.uint16)
    if m['dtype'] == 'BF16':
        x = (w.astype(np.uint32) << 16).view(np.float32)
    elif m['dtype'] == 'F16':
        x = w.view(np.float16).astype(np.float32)
    else:
        raise ValueError(m['dtype'])
    return x.reshape(m['shape'])


def rows(st, name, ids):
    """Row-gather of a 2-D BF16 tensor without materializing it."""
    m = st.meta(name)
    off = m['data_offsets'][0] + st.data_start
    r, w = m['shape']
    ids = np.asarray(ids, np.int64)
    buf = np.empty((len(ids), w), np.uint16)
    for i, t in enumerate(ids):
        buf[i] = st.mm[off + t * 2 * w: off + (t + 1) * 2 * w].view(np.uint16)
    x = (buf.astype(np.uint32) << 16).view(np.float32)
    return torch.from_numpy(x)


def set_param(module, attr, arr):
    """Overwrite a possibly-dotted param path (module.in_proj_qkv.weight)."""
    parts = attr.split('.')
    obj = module
    for p in parts[:-1]:
        obj = getattr(obj, p)
    p = getattr(obj, parts[-1])
    with torch.no_grad():
        p.copy_(torch.from_numpy(np.ascontiguousarray(arr)))


def build_layer(st, L, cfg):
    """Real decoder-layer modules for layer L, params overwritten from file."""
    pre = P + f'layers.{L}.'
    lin = cfg.layer_types[L] == 'linear_attention'

    if lin:
        attn = M.Qwen3_5MoeGatedDeltaNet(cfg, L)
        q = pre + 'linear_attn.'
        set_param(attn, 'in_proj_qkv.weight', f32(st, q + 'in_proj_qkv.weight'))
        set_param(attn, 'in_proj_z.weight', f32(st, q + 'in_proj_z.weight'))
        set_param(attn, 'in_proj_b.weight', f32(st, q + 'in_proj_b.weight'))
        set_param(attn, 'in_proj_a.weight', f32(st, q + 'in_proj_a.weight'))
        set_param(attn, 'conv1d.weight', f32(st, q + 'conv1d.weight'))
        set_param(attn, 'A_log', f32(st, q + 'A_log'))
        set_param(attn, 'dt_bias', f32(st, q + 'dt_bias'))
        set_param(attn.norm, 'weight', f32(st, q + 'norm.weight'))
        set_param(attn, 'out_proj.weight', f32(st, q + 'out_proj.weight'))
    else:
        attn = M.Qwen3_5MoeAttention(cfg, L)
        a = pre + 'self_attn.'
        set_param(attn, 'q_proj.weight', f32(st, a + 'q_proj.weight'))
        set_param(attn, 'k_proj.weight', f32(st, a + 'k_proj.weight'))
        set_param(attn, 'v_proj.weight', f32(st, a + 'v_proj.weight'))
        set_param(attn, 'o_proj.weight', f32(st, a + 'o_proj.weight'))
        set_param(attn, 'q_norm.weight', f32(st, a + 'q_norm.weight'))
        set_param(attn, 'k_norm.weight', f32(st, a + 'k_norm.weight'))

    moe = M.Qwen3_5MoeSparseMoeBlock(cfg)
    m = pre + 'mlp.'
    E, I, H = cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size
    gu = np.concatenate([
        np.stack([f32(st, f'{m}experts.{e}.gate_proj.weight') for e in range(E)]),   # [E,I,H]
        np.stack([f32(st, f'{m}experts.{e}.up_proj.weight') for e in range(E)]),      # [E,I,H]
    ], axis=1)                                                                        # [E,2I,H]
    dn = np.stack([f32(st, f'{m}experts.{e}.down_proj.weight') for e in range(E)])     # [E,H,I]
    set_param(moe.experts, 'gate_up_proj', gu)
    set_param(moe.experts, 'down_proj', dn)
    set_param(moe.gate, 'weight', f32(st, m + 'gate.weight'))
    set_param(moe.shared_expert, 'gate_proj.weight', f32(st, m + 'shared_expert.gate_proj.weight'))
    set_param(moe.shared_expert, 'up_proj.weight', f32(st, m + 'shared_expert.up_proj.weight'))
    set_param(moe.shared_expert, 'down_proj.weight', f32(st, m + 'shared_expert.down_proj.weight'))
    set_param(moe, 'shared_expert_gate.weight', f32(st, m + 'shared_expert_gate.weight'))

    n_in = M.Qwen3_5MoeRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    set_param(n_in, 'weight', f32(st, pre + 'input_layernorm.weight'))
    n_post = M.Qwen3_5MoeRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    set_param(n_post, 'weight', f32(st, pre + 'post_attention_layernorm.weight'))
    return attn, moe, n_in, n_post, lin


def main():
    cfg = AutoConfig.from_pretrained(MODEL)
    st = STFile(str(MODEL / 'model.safetensors'))
    print('config ok:', cfg.model_type, cfg.num_hidden_layers, 'layers', flush=True)

    per_seq = []
    for ids in SEQS:
        T = len(ids)
        h = rows(st, P + 'embed_tokens.weight', ids)  # (T,2048) fp32
        cos, sin = R.Runner.rope_tables(T)
        pe = (torch.from_numpy(np.concatenate([cos,cos],1))[None], torch.from_numpy(np.concatenate([sin,sin],1))[None])  # (1,seq,64) tiled like recomposition_frequencies
        for L in range(cfg.num_hidden_layers):
            attn, moe, n_in, n_post, lin = build_layer(st, L, cfg)
            with torch.no_grad():
                hn = n_in(h.unsqueeze(0))
                if lin:
                    out = attn(hn, cache=None, attention_mask=None)
                    a = out[0] if isinstance(out, tuple) else out
                else:
                    Tn = hn.shape[1]
                    cmask = torch.where(
                        torch.triu(torch.ones(Tn, Tn, dtype=torch.bool), 1),
                        torch.tensor(float('-inf')), torch.zeros(Tn, Tn))
                    out = attn(hn, position_embeddings=pe, attention_mask=cmask[None, None], cache=None)
                    a = out[0] if isinstance(out, tuple) else out
                h = h + a.squeeze(0)
                y = moe(n_post(h.unsqueeze(0))).squeeze(0)
                h = h + y
            del attn, moe, n_in, n_post
        fn = M.Qwen3_5MoeRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        set_param(fn, 'weight', f32(st, P + 'norm.weight'))
        with torch.no_grad():
            hf = fn(h)
        tgt = torch.tensor(np.asarray(ids[1:]))
        pos = torch.arange(len(ids) - 1)
        maxv = torch.full((len(pos),), -np.inf)
        sumexp = torch.zeros(len(pos))
        ztgt = torch.zeros(len(pos))
        got = torch.zeros(len(pos), dtype=torch.bool)
        W = st.meta(P + 'embed_tokens.weight')
        total = W['shape'][0]
        with torch.no_grad():
            for v0 in range(0, total, 32768):
                v1 = min(v0 + 32768, total)
                We = rows(st, P + 'embed_tokens.weight', np.arange(v0, v1))
                Z = hf[pos] @ We.T
                block_max = Z.max(1).values
                new_max = torch.maximum(maxv, block_max)
                sumexp = sumexp * torch.exp(maxv - new_max) + torch.exp(Z - new_max[:, None]).sum(1)
                maxv = new_max
                sel = ~got & (tgt >= v0) & (tgt < v1)
                if sel.any():
                    loc = (tgt[sel] - v0)
                    ztgt[sel] = Z[torch.nonzero(sel).squeeze(1), loc]
                    got |= sel
        nll = (maxv + torch.log(sumexp) - ztgt)
        per_seq.append(nll.mean().item())
        print(f'seq len {T}: torch-ref NLL {nll.mean().item():.4f}', flush=True)
    t_ref = float(np.mean(per_seq))
    print(f'TORCH-REF mean NLL: {t_ref:.4f}', flush=True)

    # numpy side, both conventions
    r16 = R.Runner(str(MODEL))
    v_f16 = r16.nll(SEQS, prog=99)

    orig_w = R.Runner.w

    def w_bf16(self, k):
        return f32(st, k)
    R.Runner.w = w_bf16
    try:
        r2 = R.Runner(str(MODEL))
        v_bf16 = r2.nll(SEQS, prog=99)
    finally:
        R.Runner.w = orig_w

    print(f'anne_np f16-rounded : {v_f16:.4f}')
    print(f'anne_np bf16-exact  : {v_bf16:.4f}')
    print(f'delta f16  vs torch-ref: {v_f16 - t_ref:+.4f}')
    print(f'delta bf16 vs torch-ref: {v_bf16 - t_ref:+.4f}')
    print('VERDICT:', 'numpy evaluator OK' if abs(v_bf16 - t_ref) < 0.10 else 'evaluator mismatch — investigate')


if __name__ == '__main__':
    main()
