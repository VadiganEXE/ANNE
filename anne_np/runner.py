"""Numpy forward runner for Qwen3.5-2B-MoE (from HF reference modeling file).

All compute fp32. Layered streaming: for each layer, convert that layer's
weights once, run all sequences through it, discard. lm_head tied to embed,
evaluated vocab-blockwise.

Usage:
  runner.py selftest MODEL_DIR
  runner.py nll MODEL_DIR            # prints NLL over the 48-seq eval set
  runner.py gen  MODEL_DIR           # 3 prompts x 12 greedy tokens
"""
import sys
import time

import numpy as np

REPO_ROOT = __import__('pathlib').Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from anne_np.stfile import STFile

P = 'model.language_model.'
VOCAB_BLOCK = 32768


def silu(x):
    return x / (1.0 + np.exp(-x))


def rmsnorm(x, w, eps=1e-6, one_plus=True):
    v = x.astype(np.float32)
    n = v * (1.0 / np.sqrt(np.mean(v * v, -1, keepdims=True) + eps))
    return n * ((1.0 + w) if one_plus else w)


class Runner:
    def __init__(self, model_dir):
        self.f = STFile(model_dir + '/model.safetensors')
        self.hdr = self.f.header
        # layer split from config.json layer_types
        import json
        cfg = json.load(open(model_dir + '/config.json'))
        lt = cfg['layer_types']
        self.linear_layers = [i for i, t in enumerate(lt) if t == 'linear_attention']
        self.full_layers = [i for i, t in enumerate(lt) if t == 'full_attention']
        self.L = cfg['num_hidden_layers']
        self.topk = cfg['num_experts_per_tok']
        self.E = cfg['num_experts']
        assert self.f.meta(P + 'norm.weight'), 'final norm missing'

    def w(self, k):
        """Weight tensor -> fp32."""
        return self.f.f32(k)

    # ---------- embedding / final norm / head ----------
    def _embed_kind(self):
        return self.f.meta(P + 'embed_tokens.weight')['dtype']  # 'BF16' base | 'F16' output

    def _embed_rows_raw(self, r0, r1):
        """Rows [r0,r1) of embed as fp32, dtype-aware (BF16 widened then F16-rounded,
        matching the writer's conversion)."""
        m = self.f.meta(P + 'embed_tokens.weight')
        base = m['data_offsets'][0] + self.f.data_start
        buf = self.f.mm[base + r0 * 4096: base + r1 * 4096]
        w = np.frombuffer(buf, np.uint16).reshape(r1 - r0, 2048)
        if self._embed_kind() == 'BF16':
            f = (w.astype(np.uint32) << 16).view(np.float32).astype(np.float16).astype(np.float32)
        else:
            f = w.view(np.float16).astype(np.float32)
        return f

    def embed_rows(self, ids):
        r0 = int(min(ids))
        # gather per-id (ids not necessarily contiguous)
        m = self.f.meta(P + 'embed_tokens.weight')
        base = m['data_offsets'][0] + self.f.data_start
        W = self._embed_rows_raw(0, m['shape'][0]) if len(ids) > 2048 else None
        if W is not None:
            return W[np.asarray(ids, np.int64)]
        rows = np.empty((len(ids), 2048), np.float32)
        for i, t in enumerate(ids):
            off = base + int(t) * 4096
            rows[i] = self._embed_rows_raw(int(t), int(t) + 1)[0]
        return rows

    def final_norm(self, h):
        return rmsnorm(h, self.w(P + 'norm.weight'))

    def logZ_targets(self, h, targets):
        """h (n,2048) fp32, targets (n,) -> nll per row = logZ - z[target]."""
        n = h.shape[0]
        maxv = np.full(n, -np.inf, np.float32)
        sumexp = np.zeros(n, np.float32)
        ztgt = np.zeros(n, np.float32)
        m = self.f.meta(P + 'embed_tokens.weight')
        base = m['data_offsets'][0] + self.f.data_start
        total = m['shape'][0]
        got = np.zeros(n, bool)
        for v0 in range(0, total, VOCAB_BLOCK):
            v1 = min(v0 + VOCAB_BLOCK, total)
            W = self._embed_rows_raw(v0, v1)
            Z = h @ W.T  # (n, v1-v0)
            block_max = Z.max(1)
            new_max = np.maximum(maxv, block_max)
            sumexp = sumexp * np.exp(maxv - new_max) + np.exp(Z - new_max[:, None]).sum(1)
            maxv = new_max
            sel = ~got & (targets >= v0) & (targets < v1)
            if sel.any():
                loc = targets[sel] - v0
                ztgt[sel] = Z[np.nonzero(sel)[0], loc]
                got |= sel
            del Z, W
        return maxv + np.log(sumexp) - ztgt

    def argmax_vocab(self, h):
        """h (1,2048) -> argmax over vocab."""
        m = self.f.meta(P + 'embed_tokens.weight')
        base = m['data_offsets'][0] + self.f.data_start
        total = m['shape'][0]
        best = -np.inf
        best_i = -1
        for v0 in range(0, total, VOCAB_BLOCK):
            v1 = min(v0 + VOCAB_BLOCK, total)
            W = self._embed_rows_raw(v0, v1)
            Z = h @ W.T
            j = int(Z[0].argmax())
            if Z[0, j] > best:
                best = float(Z[0, j])
                best_i = v0 + j
        return best_i

    # ---------- linear attention (GatedDeltaNet) ----------
    def linear_attn(self, h, L):
        """h (seq, 2048) fp32 -> (seq, 2048)."""
        pre = P + f'layers.{L}.linear_attn.'
        seq = h.shape[0]
        conv_dim = 6144
        k_dim, v_dim, hd = 2048, 2048, 128
        # in_proj_qkv -> (seq, 6144): [q 2048 | k 2048 | v 2048]
        qkv = h @ self.w(pre + 'in_proj_qkv.weight').T
        a = h @ self.w(pre + 'in_proj_a.weight').T          # (seq,16)
        b = h @ self.w(pre + 'in_proj_b.weight').T
        z = h @ self.w(pre + 'in_proj_z.weight').T          # (seq,2048)
        A_log = self.w(pre + 'A_log')                        # (16,)
        dt_bias = self.w(pre + 'dt_bias')                    # (16,)
        beta = 1.0 / (1.0 + np.exp(-b))
        g = -np.exp(A_log) * np.logaddexp(0.0, a + dt_bias)  # (seq,16)
        # causal depthwise conv, kernel 4: out[t] = sum_j w[j] x[t+j-3]
        cw = self.w(pre + 'conv1d.weight').reshape(conv_dim, 4)  # (6144,4)
        xpad = np.zeros((seq + 3, conv_dim), np.float32)
        xpad[3:] = qkv
        conv = np.zeros((seq, conv_dim), np.float32)
        for j in range(4):
            conv += xpad[j:j + seq] * cw[:, j]  # out[t,c] = sum_j w[c,j] x[t+j-3]
        # reference applies SiLU to the conv output before the q/k/v split
        # (causal_conv1d_fn(..., activation=self.activation) in HF modeling)
        conv = conv / (1.0 + np.exp(-conv))
        # split q,k,v (each 2048) -> 16 heads x128
        q = conv[:, :k_dim].reshape(seq, 16, 128)
        k = conv[:, k_dim:2 * k_dim].reshape(seq, 16, 128)
        v = conv[:, 2 * k_dim:].reshape(seq, 16, 128)
        # (unused: split gives [k|k|v]? reference: split(mixed_qkv,[key,key,value]))
        # NOTE: in_proj layout: [key_dim | key_dim | value_dim] = [q|k|v] in FLA terms
        # so first block is QUERY in HF delta-net naming. Keep as is (reference-faithful).
        zh = z.reshape(seq, 16, 128)
        # chunked gated delta rule, chunk 64, l2norm on q/k, fp32
        from scipy.linalg import solve_triangular
        CH = 64
        pad = (CH - seq % CH) % CH
        seqp = seq + pad
        qp = np.zeros((16, seqp, 128), np.float32)
        kp = np.zeros_like(qp)
        vp = np.zeros_like(qp)
        betap = np.zeros((16, seqp), np.float32)
        gp = np.zeros((16, seqp), np.float32)
        for hh in range(16):
            qp[hh, :seq] = q[:, hh]
            kp[hh, :seq] = k[:, hh]
            vp[hh, :seq] = v[:, hh]
        betap[:, :seq] = beta.T
        gp[:, :seq] = g.T
        # l2norm + scale
        def l2n(x):
            return x / np.sqrt((x * x).sum(-1, keepdims=True) + 1e-6)
        qp = l2n(qp) * (128 ** -0.5)
        kp = l2n(kp)
        nC = seqp // CH
        q_c = qp.reshape(16, nC, CH, 128)
        k_c = kp.reshape(16, nC, CH, 128)
        v_c = vp.reshape(16, nC, CH, 128)
        b_c = betap.reshape(16, nC, CH)
        d_c = gp.reshape(16, nC, CH)
        kβ = k_c * b_c[..., None]
        vβ = v_c * b_c[..., None]
        cum = d_c.cumsum(2)  # (16,nC,CH)
        # pairwise decay in LOG space, masked BEFORE exp (avoids inf*0=nan)
        fut = np.triu(np.ones((CH, CH), bool), 1)  # [i,j] True for j>i (future)
        diff = cum[..., :, None] - cum[..., None, :]          # (16,nC,CH(i),CH(j))
        diff = np.where(fut, -np.inf, diff)
        pdec = np.exp(diff)
        ut = (kβ @ k_c.transpose(0, 1, 3, 2)) * pdec
        intra = (q_c @ k_c.transpose(0, 1, 3, 2)) * pdec
        dkb = kβ * np.exp(cum)[..., None]
        nv = np.zeros_like(vβ)
        kcd = np.zeros_like(dkb)
        for hh in range(16):
            for i in range(nC):
                nv[hh, i] = solve_triangular(ut[hh, i], vβ[hh, i], lower=True, unit_diagonal=True)
                kcd[hh, i] = solve_triangular(ut[hh, i], dkb[hh, i], lower=True, unit_diagonal=True)
        q_c2 = q_c * np.exp(cum)[..., None]
        k_c2 = k_c * np.exp(cum[..., -1:] - cum)[..., None]
        chdec = np.exp(cum[..., -1])  # (16,nC)
        out_c = np.zeros((16, nC, CH, 128), np.float32)
        S = np.zeros((16, 128, 128), np.float32)
        for i in range(nC):
            v_new = nv[:, i] - kcd[:, i] @ S
            inter = q_c2[:, i] @ S
            out_c[:, i] = inter + intra[:, i] @ v_new
            S = S * chdec[:, i][:, None, None] + k_c2[:, i].transpose(0, 2, 1) @ v_new
        out = out_c.reshape(16, seqp, 128)[:, :seq].transpose(1, 0, 2).reshape(seq, 2048)
        # gated rmsnorm: x_norm * w (no +1), then * silu(z)
        nw = self.w(pre + 'norm.weight')  # (128,)
        oc = out.reshape(seq * 16, 128)
        zc = zh.reshape(seq * 16, 128)
        var = oc * (1.0 / np.sqrt(np.mean(oc * oc, -1, keepdims=True) + 1e-6))
        core = ((var * nw) * silu(zc)).reshape(seq, 2048)
        return core @ self.w(pre + 'out_proj.weight').T

    # ---------- full attention ----------
    def full_attn(self, h, L, cos, sin):
        """h (seq,2048) -> (seq,2048). cos/sin: (seq,32) fp32."""
        pre = P + f'layers.{L}.self_attn.'
        seq = h.shape[0]
        qw = self.w(pre + 'q_proj.weight')  # (4096,2048)
        y = h @ qw.T  # (seq,4096)
        qg = y.reshape(seq, 8, 512)
        q = qg[..., :256]   # (seq,8,256)
        gate = qg[..., 256:].reshape(seq, 2048)
        k = (h @ self.w(pre + 'k_proj.weight').T).reshape(seq, 2, 256)
        v = (h @ self.w(pre + 'v_proj.weight').T).reshape(seq, 2, 256)
        q = rmsnorm(q, self.w(pre + 'q_norm.weight'))
        k = rmsnorm(k, self.w(pre + 'k_norm.weight'))
        # rope on first 64 dims, pairs (j, j+32)
        def rope(x):
            x1 = x[..., :64]
            c, s = cos[:, None], sin[:, None]  # (seq,1,32) broadcast over heads
            o1 = x1[..., :32]
            o2 = x1[..., 32:]
            rot = np.concatenate([o1 * c - o2 * s, o2 * c + o1 * s], -1)
            return np.concatenate([rot, x[..., 64:]], -1)
        q = rope(q)  # (seq,8,256)
        k = rope(k)  # (seq,2,256)
        # heads: (8,seq,256); kv repeat x4
        qh = q.transpose(1, 0, 2)
        kh = k.transpose(1, 0, 2)
        vh = v.transpose(1, 0, 2)
        kh = np.repeat(kh, 4, 0)
        vh = np.repeat(vh, 4, 0)
        sc = (qh @ kh.transpose(0, 2, 1)) * (256 ** -0.5)  # (8,seq,seq)
        mask = np.triu(np.ones((seq, seq), bool), 1)
        sc = np.where(mask[None], -1e9, sc)
        pr = np.exp(sc - sc.max(-1, keepdims=True))
        pr = pr / pr.sum(-1, keepdims=True)
        ao = pr @ vh  # (8,seq,256)
        ao = ao.transpose(1, 0, 2).reshape(seq, 2048)
        ao = ao * (1.0 / (1.0 + np.exp(-gate)))
        return ao @ self.w(pre + 'o_proj.weight').T

    # ---------- MoE ----------
    def expert_output(self, h, L, expert_id):
        """Unweighted output of one target SwiGLU expert for arbitrary inputs."""
        h = np.asarray(h, dtype=np.float32)
        if h.ndim != 2 or h.shape[1] != 2048:
            raise ValueError(f"expert input must have shape (N,2048), got {h.shape}")
        if not 0 <= int(expert_id) < self.E:
            raise IndexError(f"expert id {expert_id} outside 0..{self.E - 1}")
        pre = P + f'layers.{L}.mlp.experts.{int(expert_id)}.'
        gate = self.w(pre + 'gate_proj.weight')
        up = self.w(pre + 'up_proj.weight')
        down = self.w(pre + 'down_proj.weight')
        if gate.shape != up.shape or gate.shape[1] != h.shape[1]:
            raise ValueError(f"invalid expert gate/up shapes: {gate.shape}, {up.shape}")
        if down.shape != (h.shape[1], gate.shape[0]):
            raise ValueError(f"invalid expert down shape: {down.shape}")
        return (silu(h @ gate.T) * (h @ up.T)) @ down.T

    def moe(self, h, L):
        pre = P + f'layers.{L}.mlp.'
        seq = h.shape[0]
        gw = self.w(pre + 'shared_expert.gate_proj.weight').T
        up = self.w(pre + 'shared_expert.up_proj.weight').T
        dn = self.w(pre + 'shared_expert.down_proj.weight').T
        sh = (silu(h @ gw) * (h @ up)) @ dn
        sg = self.w(pre + 'shared_expert_gate.weight').T  # (2048,1)
        gate = 1.0 / (1.0 + np.exp(-(h @ sg)))  # (seq,1)
        out = sh * gate
        # router
        logits = h @ self.w(pre + 'gate.weight').T  # (seq,32)
        probs = np.exp(logits - logits.max(-1, keepdims=True))
        probs = probs / probs.sum(-1, keepdims=True)
        idx = np.argsort(-probs, 1, kind='stable')[:, :self.topk]  # (seq,12)
        val = np.take_along_axis(probs, idx, 1)
        val = val / val.sum(1, keepdims=True)
        # experts
        emask = idx[:, None, :] == np.arange(self.E)[None, :, None]  # (seq,E,12)
        hits = emask.any(-1)  # (seq,E)
        acc = np.zeros((seq, 2048), np.float32)
        for e in range(self.E):
            tok = hits[:, e]
            if not tok.any():
                continue
            xh = h[tok]  # (n,2048)
            gtw = self.w(pre + f'experts.{e}.gate_proj.weight')  # (192,2048)
            upw = self.w(pre + f'experts.{e}.up_proj.weight')    # (192,2048)
            dpp = self.w(pre + f'experts.{e}.down_proj.weight')  # (2048,192)
            y_e = (silu(xh @ gtw.T) * (xh @ upw.T)) @ dpp.T
            pos = np.nonzero(tok)[0]
            # weight for each hit token: val[t, j] where idx[t, j] == e
            jj = np.nonzero(idx[pos] == e)[1]
            wts = val[pos, jj][:, None]
            acc[pos] += y_e * wts
        return out + acc

    # ---------- rope tables ----------
    @staticmethod
    def rope_tables(seq, theta=1e7):
        j = np.arange(32, dtype=np.float64)
        inv = 1.0 / (theta ** (2 * j / 64))
        t = np.arange(seq)[:, None]
        fr = t * inv[None]
        return np.cos(fr).astype(np.float32), np.sin(fr).astype(np.float32)  # (seq,32)

    # ---------- one sequence through all layers ----------
    def forward(self, ids):
        h = self.embed_rows(ids)
        for L in range(self.L):
            cos, sin = self.rope_tables(len(ids))
            hn = rmsnorm(h, self.w(P + f'layers.{L}.input_layernorm.weight'))
            if L in self.linear_layers:
                a = self.linear_attn(hn, L)
            else:
                a = self.full_attn(hn, L, cos, sin)
            h = h + a
            hn2 = rmsnorm(h, self.w(P + f'layers.{L}.post_attention_layernorm.weight'))
            h = h + self.moe(hn2, L)
        return self.final_norm(h)

    def nll(self, seqs, prog=8):
        tot = []
        for i, ids in enumerate(seqs, 1):
            hf = self.forward(ids)
            h = hf[:-1]
            t = ids[1:]
            tot.append(self.logZ_targets(h, np.asarray(t, np.int64)).mean())
            if i % prog == 0 or i == len(seqs):
                print(f'[nll] {i}/{len(seqs)} sequences', flush=True)
        return float(np.mean(tot))

    def greedy(self, ids, max_new=12):
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(REPO_ROOT / 'basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated/tokenizer.json'))
        cur = list(ids)
        for _ in range(max_new):
            hf = self.forward(np.array(cur))
            nxt = self.argmax_vocab(hf[-1:])
            cur.append(int(nxt))
        return cur


def _load_eval():
    return list(np.load(REPO_ROOT / 'datasets/eval_seqs.npy', allow_pickle=True))


def _main():
    mode, mdir = sys.argv[1], sys.argv[2]
    r = Runner(mdir)
    if mode == 'selftest':
        seqs = _load_eval()[:2]
        for s in seqs:
            t0 = time.time()
            h = r.forward(s)
            hh = h @ np.ones(1, dtype=np.float32) if False else None
            print(f'seq len {len(s)}: forward {time.time()-t0:.1f}s | h finite={bool(np.isfinite(h).all())} | mean|h|={float(np.abs(h).mean()):.4f} | h[0,:6]={np.array2string(h[0,:6], precision=4)}', flush=True)
        ids = seqs[0]
        hf = r.forward(ids)
        lp = r.logZ_targets(hf[:-1], np.asarray(ids[1:], np.int64))
        print(f'seq0 nll={lp.mean():.4f} | per-pos min/max={lp.min():.3f}/{lp.max():.3f}')
        t0 = time.time()
        nx = r.argmax_vocab(hf[-1:])
        print(f'argmax next token: {nx} ({time.time()-t0:.1f}s)')
    elif mode == 'nll':
        seqs = _load_eval()
        print(f'NLL over {len(seqs)} seqs on {mdir}', flush=True)
        v = r.nll(seqs)
        print(f'NLL[{mdir.split("/")[-1]}] = {v:.4f}')
    elif mode == 'gen':
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(REPO_ROOT / 'basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated/tokenizer.json'))
        prompts = ["The capital of France is",
                   "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot",
                   "Write one sentence about the ocean."]
        for p in prompts:
            ids = np.array(tok.encode(p, add_special_tokens=False).ids, np.int64)
            t0 = time.time()
            gen = r.greedy(ids, max_new=12)
            print(f"PROMPT {p!r}\n  -> {tok.decode(gen)!r}  ({time.time()-t0:.0f}s)", flush=True)


if __name__ == '__main__':
    _main()
