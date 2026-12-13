"""Drill into full-attention divergence: compare q, k, v, scores, probs, out
between HF module and anne_np math, layer 3, same input.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from transformers import AutoConfig  # noqa: E402
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as M  # noqa: E402
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (  # noqa: E402
    apply_rotary_pos_emb, repeat_kv, eager_attention_forward,
)

from anne_np.stfile import STFile  # noqa: E402
from anne_np import runner as R  # noqa: E402
from a1_parity_stream import f32, set_param, P  # noqa: E402

MODEL = ROOT / 'basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated'
SEQ = list(np.load(ROOT / 'datasets/eval_seqs.npy', allow_pickle=True))[0]
L = 3


def side_by_side(name, t, n, rel_tol=2e-3):
    t = np.asarray(t, np.float64)
    n = np.asarray(n, np.float64)
    if t.shape != n.shape:
        print(f'{name}: shape {t.shape} vs {n.shape} MISMATCH')
        return False
    d = np.abs(t - n).max()
    scale = max(np.abs(t).max(), np.abs(n).max(), 1e-9)
    ok = d / scale < rel_tol
    print(f'{name}: max|Δ|={d:.6f} scale={scale:.4f} rel={d/scale:.5f} {"OK" if ok else "DIFF"}')
    return ok


def main():
    cfg = AutoConfig.from_pretrained(MODEL)
    st = STFile(str(MODEL / 'model.safetensors'))
    r = R.Runner(str(MODEL))
    h = r.embed_rows(np.asarray(SEQ))          # numpy F16 conv
    pre = P + f'layers.{L}.'
    hn = R.rmsnorm(h, r.w(pre + 'input_layernorm.weight'))
    seq = h.shape[0]

    # ---------- torch side, layer 3 full attention
    A = M.Qwen3_5MoeAttention(cfg, L)
    a = pre + 'self_attn.'
    for attr, name in [('q_proj', 'q_proj'), ('k_proj', 'k_proj'), ('v_proj', 'v_proj'), ('o_proj', 'o_proj')]:
        set_param(A, attr + '.weight', f32(st, a + attr + '.weight'))
    set_param(A, 'q_norm.weight', f32(st, a + 'q_norm.weight'))
    set_param(A, 'k_norm.weight', f32(st, a + 'k_norm.weight'))

    cos, sin = R.Runner.rope_tables(seq)
    pe = (torch.from_numpy(np.concatenate([cos,cos],1))[None], torch.from_numpy(np.concatenate([sin,sin],1))[None])

    ht = torch.from_numpy(hn).unsqueeze(0)
    with torch.no_grad():
        qkv = A.q_proj(ht)                     # (1,seq,4096)
        q_full, gate = torch.chunk(qkv.view(1, seq, -1, 512), 2, dim=-1)
        gate = gate.reshape(1, seq, 2048)
        q2 = A.q_norm(q_full.view(1, seq, 8, 256)).transpose(1, 2)
        k2 = A.k_norm(A.k_proj(ht).view(1, seq, 2, 256)).transpose(1, 2)
        v2 = A.v_proj(ht).view(1, seq, 2, 256).transpose(1, 2)
        q3, k3 = apply_rotary_pos_emb(q2, k2, pe[0], pe[1])
        kh = repeat_kv(k3, 4)
        vh = repeat_kv(v2, 4)
        sc = (q3 @ kh.transpose(-1, -2)) * (256 ** -0.5)
        cmask = torch.where(torch.triu(torch.ones(seq, seq, dtype=torch.bool), 1),
                            torch.tensor(float('-inf')), torch.zeros(seq, seq))
        sc = sc + cmask[None, None]
        pr = torch.softmax(sc, dim=-1, dtype=torch.float32)
        ao = (pr @ vh).transpose(1, 2).reshape(1, seq, 2048)
        ao = ao * torch.sigmoid(gate)
        out_t = (ao @ A.o_proj.weight.T).squeeze(0).numpy()

    # ---------- numpy side (runner.full_attn)
    out_n = r.full_attn(hn, L, cos, sin)

    # intermediate comparisons
    qw_np = r.w(a + 'q_proj.weight')
    qkv_np = hn @ qw_np.T
    q_np = qkv_np.reshape(seq, 8, 512)
    side_by_side('q_proj(pre-norm, first half)', q_full.reshape(seq, 8, 256).numpy(), q_np[..., :256])
    side_by_side('gate(second half)', gate.reshape(seq, 2048).numpy(), q_np[..., 256:].reshape(seq, 2048))
    # q after norm+rope: numpy path
    qn_np = R.rmsnorm(q_np[..., :256], r.w(a + 'q_norm.weight'))  # (seq,8,256)
    side_by_side('q_norm', q2.squeeze(0).numpy(), qn_np.transpose(1, 0, 2)[..., :])
    # rope on numpy: pairs (j,j+32) on first 64 dims
    def rope_np(x):  # x (seq,heads,256)
        x1 = x[..., :64]
        c, s = cos[:, None], sin[:, None]
        o1, o2 = x1[..., :32], x1[..., 32:]
        rot = np.concatenate([o1 * c - o2 * s, o2 * c + o1 * s], -1)
        return np.concatenate([rot, x[..., 64:]], -1)
    q_rope_np = rope_np(qn_np)
    side_by_side('q rope', q3.squeeze(0).numpy(), q_rope_np.transpose(1,0,2))
    # k
    k_np = (hn @ r.w(a + 'k_proj.weight').T).reshape(seq, 2, 256)
    kn_np = R.rmsnorm(k_np, r.w(a + 'k_norm.weight'))
    k_rope_np = rope_np(kn_np)
    side_by_side('k rope', k3.squeeze(0).numpy(), k_rope_np.transpose(1,0,2))
    # scores
    qh_np = q_rope_np.transpose(1, 0, 2)  # (8,seq,256)
    kh_np = np.repeat(k_rope_np.transpose(1, 0, 2), 4, 0)
    sc_np = (qh_np @ kh_np.transpose(0, 2, 1)) * (256 ** -0.5)
    mask = np.triu(np.ones((seq, seq), bool), 1)
    sc_np2 = np.where(mask[None], -1e9, sc_np)
    side_by_side('scores', sc.numpy().squeeze(0), sc_np2, 1e-3)
    # probs
    pr_np = np.exp(sc_np2 - sc_np2.max(-1, keepdims=True))
    pr_np = pr_np / pr_np.sum(-1, keepdims=True)
    side_by_side('probs', pr.numpy().squeeze(0), pr_np, 1e-3)
    # attention output pre-gate
    vh_np = np.repeat((hn @ r.w(a + 'v_proj.weight').T).reshape(seq, 2, 256).transpose(1, 0, 2), 4, 0)
    ao_np = (pr_np @ vh_np).transpose(1, 0, 2).reshape(seq, 2048)
    g_np = q_np[..., 256:].reshape(seq, 2048)
    ao_np = ao_np * (1.0 / (1.0 + np.exp(-g_np)))
    out_np2 = ao_np @ r.w(a + 'o_proj.weight').T
    side_by_side('final', out_t, out_np2, 2e-3)
    side_by_side('final vs runner.full_attn', out_t, out_n, 2e-3)


if __name__ == '__main__':
    main()
