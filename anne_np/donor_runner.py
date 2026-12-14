"""Streaming numpy forward for the Qwen4-35B-A3B donor (HTTP ranges, zero disk).

Reference: refs/modeling_qwen4_exp.py (transformers 5.27.1, Qwen4Exp*).
All compute fp32; weights fetched via anne.donor.DonorStreamer (BF16 widened,
cached shard headers). Layer-batched: one layer's weights in RAM at a time.

Verified against the HF reference implementation (scripts/b2_parity_donor.py)
block-by-block, the same way the base evaluator was verified in stage 1.

Layout facts (docs/CONTINUATION.md §1.4):
  P = 'model.language_model.'; 40 layers, hidden 2048; hc_count=4
  layer_types: linear_attention except every 4th (full_attention)
  PLE at layer 1; MoE 256 experts I=512 fused + top-8 norm softmax router +
  shared expert I=512 + sigmoid gate; untied lm_head.
"""
from __future__ import annotations

import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional

import numpy as np
import requests

from anne.donor import DonorStreamer

P = 'model.language_model.'
NGRAM_ROWS_PER_SHARD = 1250028
NGRAM_SHARD_TENSORS = 128      # split_ngram_parts
NGRAM_DIM = 128                # head_dim_per_ngram = 2048 // 16
EOS = 248044


def silu(x):
    return x / (1.0 + np.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def rmsnorm_1pw(x, w, eps=1e-6):
    """RMSNorm with (1+w): last-dim, used for q/k norms and final norm."""
    v = x.astype(np.float32)
    n = v * (1.0 / np.sqrt(np.mean(v * v, -1, keepdims=True) + eps))
    return n * (1.0 + w)


def rmsnorm_grouped(x, w, group=2048, eps=1e-6):
    """Grouped RMSNorm (1+w) — hc_norm and PLE norms.

    x (T, 4*group) -> rms per 2048-group -> *(1+w)."""
    v = x.astype(np.float32).reshape(x.shape[0], x.shape[1] // group, group)
    n = v * (1.0 / np.sqrt(np.mean(v * v, -1, keepdims=True) + eps))
    return n.reshape(x.shape) * (1.0 + w)


def rope_tables(T, base=10000000.0, rope_dim=64, pairs=32):
    """M-RoPE tables for text: (T, 128) [cos|cos] tile — recomposition layout."""
    inv = 1.0 / (base ** (np.arange(0, rope_dim, 2, dtype=np.float64) / rope_dim))
    ang = np.outer(np.arange(T, dtype=np.float64), inv).astype(np.float32)
    cos, sin = np.cos(ang), np.sin(ang)
    return np.concatenate([cos, cos], 1), np.concatenate([sin, sin], 1)


def apply_rope(x, cos, sin):
    """Partial rope on first 64 dims, pairs (j, j+32); x (T, heads, 256).

    cos/sin are (T, 64) tiled [c|c] — use the first 32 freqs for the pair math.
    """
    x1 = x[..., :64]
    o1, o2 = x1[..., :32], x1[..., 32:]
    c, s = cos[:, None, :32], sin[:, None, :32]  # (T,1,32) broadcast over heads
    rot = np.concatenate([o1 * c - o2 * s, o2 * c + o1 * s], -1)
    return np.concatenate([rot, x[..., 64:]], -1)


def _chunked_delta(q, k, v, beta, g, CH=64):
    """Chunked gated delta rule — exact equivalent of the per-token loop:

        S = S * exp(g[t]); kv_mem = S·k[t]
        delta = (v[t] - kv_mem) * beta[t];  S += k[t] ⊗ delta
        out[t] = S·q[t]            # read AFTER update

    q,k: (T, H, D) already l2-normed/scaled; v: (T, H, D); beta,g: (T, H).
    Same chunked algorithm as anne_np/runner.py (base model), where it was
    parity-verified against the torch reference. Padding rows (T % CH) get
    beta=0, g=0, k/q=0 -> zero contributions.
    """
    from scipy.linalg import solve_triangular
    T, H, D = q.shape
    pad = (CH - T % CH) % CH
    Tp = T + pad
    z = lambda a: np.zeros(a, np.float32)
    qp, kp, vp = z((Tp, H, D)), z((Tp, H, D)), z((Tp, H, D))
    qp[:T], kp[:T], vp[:T] = q, k, v
    bp = z((Tp, H)); gp = z((Tp, H))
    bp[:T], gp[:T] = beta, g
    if pad:
        qp[T:] = 0; kp[T:] = 0; vp[T:] = 0; bp[T:] = 0; gp[T:] = 0
    nC = Tp // CH
    # transpose to (H, nC, CH, ...) like the base runner
    qc = qp.reshape(Tp // CH, CH, H, D).transpose(2, 0, 1, 3)
    kc = kp.reshape(nC, CH, H, D).transpose(2, 0, 1, 3)
    vc = vp.reshape(nC, CH, H, D).transpose(2, 0, 1, 3)
    bc = bp.reshape(nC, CH, H).transpose(2, 0, 1)
    dc = gp.reshape(nC, CH, H).transpose(2, 0, 1)
    kb = kc * bc[..., None]
    vb = vc * bc[..., None]
    cum = dc.cumsum(2)                       # (H,nC,CH)
    fut = np.triu(np.ones((CH, CH), bool), 1)
    diff = cum[..., :, None] - cum[..., None, :]   # (H,nC,CH(i),CH(j))
    diff = np.where(fut, -np.inf, diff)
    pdec = np.exp(diff)
    ut = (kb @ kc.transpose(0, 1, 3, 2)) * pdec       # (H,nC,CH,CH) unit-diag lower
    intra = (qc @ kc.transpose(0, 1, 3, 2)) * pdec
    dkb = kb * np.exp(cum)[..., None]
    nv = np.zeros_like(vb)
    kcd = np.zeros_like(dkb)
    for hh in range(H):
        for i in range(nC):
            nv[hh, i] = solve_triangular(ut[hh, i], vb[hh, i], lower=True, unit_diagonal=True)
            kcd[hh, i] = solve_triangular(ut[hh, i], dkb[hh, i], lower=True, unit_diagonal=True)
    qc2 = qc * np.exp(cum)[..., None]
    kc2 = kc * np.exp(cum[..., -1:] - cum)[..., None]
    chdec = np.exp(cum[..., -1])                     # (H,nC)
    out_c = np.zeros((H, nC, CH, D), np.float32)
    S = np.zeros((H, D, D), np.float32)
    for i in range(nC):
        v_new = nv[:, i] - kcd[:, i] @ S
        inter = qc2[:, i] @ S
        out_c[:, i] = inter + intra[:, i] @ v_new
        S = S * chdec[:, i][:, None, None] + kc2[:, i].transpose(0, 2, 1) @ v_new
    out = out_c.reshape(H, Tp, D)[:, :T].transpose(1, 0, 2)
    return out


# ---------------------------------------------------------------------------
# PLE n-gram row fetch: deterministic hash -> scattered 256-byte range reads
# ---------------------------------------------------------------------------
class PleRowFetcher:
    """Fetches only the needed rows of the 41GB ngram table.

    Row(head h, hash) = head_offsets[h] + (hash mod head_vocab_sizes[h]).
    Table = concat(shard_0..127, dim0): global row r is in shard_k = r //
    1250028 at in-shard row r % 1250028; 8 keep-alive sessions.
    """

    def __init__(self, s: DonorStreamer, mult, head_sizes, head_offsets, n_threads=32):
        self.s = s
        self.mult = np.asarray(mult, np.int64)
        self.hs = np.asarray(head_sizes, np.int64)
        self.ho = np.asarray(head_offsets, np.int64)
        self.n_threads = n_threads
        self._sess = [requests.Session() for _ in range(n_threads)]
        if s.token:
            for sess in self._sess:
                sess.headers.update({'Authorization': f'Bearer {s.token}'})

    def needed_rows(self, seqs: List[np.ndarray]):
        """Global row ids (unique, sorted) for all tokens in all seqs.

        Bigram heads 0-7: m0*t[t] ^ m1*t[t-1]; trigram heads 8-15 add
        m2*t[t-2]. _shift_right_ignore_eos: position < segment start (after
        EOS) uses EOS itself (shift-0 keeps token, invalid positions -> EOS).
        """
        rows = set()
        m = self.mult
        for ids in seqs:
            t = np.asarray(ids, np.int64)
            T = len(t)
            prev1 = np.empty(T, np.int64); prev2 = np.empty(T, np.int64)
            last_eos = -1
            for i in range(T):
                if t[i] == EOS:
                    last_eos = i
                seg_start = last_eos + 1
                prev1[i] = t[i - 1] if i - 1 >= seg_start and i - 1 >= 0 else EOS
                prev2[i] = t[i - 2] if i - 2 >= seg_start and i - 2 >= 0 else EOS
            bi = (t * m[0]) ^ (prev1 * m[1])
            tri = bi ^ (prev2 * m[2])
            for h in range(8):
                r = self.ho[h] + (bi % self.hs[h])
                rows.update(r.tolist())
            for h in range(8, 16):
                r = self.ho[h] + (tri % self.hs[h])
                rows.update(r.tolist())
        return np.array(sorted(rows), np.int64)

    def fetch(self, rows, on_progress=None):
        """rows -> {row: np.float32[128]}; threaded, resumable, verified sizes."""
        out: Dict[int, np.ndarray] = {}
        done = [0]
        lock = threading.Lock()

        def work(chunk):
            for r in chunk:
                k = int(r) // NGRAM_ROWS_PER_SHARD
                inrow = int(r) % NGRAM_ROWS_PER_SHARD
                shard = f'model-{k % 33 + 1:05d}-of-00033.safetensors'
                # ngram shard_k lives in the file whose weight_map lists it
                name = (f'{P}layers.1.ple.ple_embedding.ngram_embedding.'
                        f'shard_{k}.weight')
                hdr = self.s.shard_header(self.s.weight_map[name])
                base = 8 + self.s._hdr_len.get(self.s.weight_map[name])
                a, b = hdr[name]['data_offsets']
                off = base + a + inrow * 256
                sess = self._sess[int(r) % self.n_threads]
                got = False
                for att in range(8):
                    try:
                        if att:
                            time.sleep(min(60, 2**att))
                        resp = sess.get(self.s.cdn_url(self.s.weight_map[name]),
                                        headers={'Range': f'bytes={off}-{off + 255}'},
                                        timeout=30)
                        if resp.status_code == 429:
                            time.sleep(30)
                            continue
                        if resp.status_code in (200, 206) and len(resp.content) == 256:
                            w = np.frombuffer(resp.content, np.uint16)
                            f = (w.astype(np.uint32) << 16).view(np.float32)
                            with lock:
                                out[int(r)] = f
                                done[0] += 1
                                if on_progress and done[0] % 5000 == 0:
                                    on_progress(done[0], len(rows))
                            got = True
                            break
                    except Exception:
                        continue
                if not got:
                    raise IOError(f'ngram row {r} fetch failed after 4 attempts')

        chunks = [rows[i::self.n_threads] for i in range(self.n_threads)]
        with ThreadPoolExecutor(self.n_threads) as tp:
            list(tp.map(work, chunks))
        return out


# ---------------------------------------------------------------------------
# Sub-blocks
# ---------------------------------------------------------------------------
class GatedResidual:
    """Qwen4ExpTextGatedResidual — verified against lines 1226-1243.

    normed = grouped_rms(x)                      (T, 8192)
    mix    = silu(normed @ W_down / 4)           (T, 256)   [down: 8192->256]
    mix    = sigmoid(mix @ W_up)                 (T, 8192)
    mixed  = mean_c( mix_c * normed_c )          (T, 2048)  <- sub-block input
    inj    = 2*sigmoid(normed @ biw / 4)         (T, 4)     per-stream
    Returns (mixed_input, hyper_input=x, inj).
    """

    def __init__(self, s: DonorStreamer, L: int, kind: str):
        pre = f'{P}layers.{L}.{kind}_hyper_connection.'
        self.w_norm = s.tensor_f32(pre + 'hc_norm.weight')                 # (8192,)
        self.w_down = s.tensor_f32(pre + 'input_mix_weight_down.weight')   # (256, 8192)
        self.w_up = s.tensor_f32(pre + 'input_mix_weight_up.weight')       # (8192, 256)
        self.biw = s.tensor_f32(pre + "block_inject_weight.weight")  # (4, 8192)

    def __call__(self, x):
        normed = rmsnorm_grouped(x.reshape(x.shape[0], -1), self.w_norm)   # (T,8192)
        mix = sigmoid((silu(normed @ self.w_down.T / 4.0)) @ self.w_up.T)  # (T,8192)
        mixed = (mix.reshape(x.shape[0], 4, 2048) * normed.reshape(x.shape[0], 4, 2048)).mean(1)
        inj = 2.0 * sigmoid(normed @ self.biw.T / 4.0)  # (T,4)  ref: /hc_count
        return mixed, x, inj


class LinearAttn:
    """Qwen4ExpTextGatedDeltaNet — numpy recurrent form (exact, no chunking).

    32 v-heads / 16 k-heads (k repeat_interleave 2); conv 8192 + SiLU;
    g = -exp(A_log)*softplus(a+dt_bias); beta = sigmoid(b);
    l2norm q,k; out = einsum(state, q); gated norm: w * x * silu(z) (no +1).
    """

    def __init__(self, s: DonorStreamer, L: int):
        pre = f'{P}layers.{L}.linear_attn.'
        self.wqkv = s.tensor_f32(pre + 'in_proj_qkv.weight')    # (8192,2048)
        self.wz = s.tensor_f32(pre + 'in_proj_z.weight')        # (4096,2048)
        self.wb = s.tensor_f32(pre + 'in_proj_b.weight')        # (32,2048)
        self.wa = s.tensor_f32(pre + 'in_proj_a.weight')        # (32,2048)
        self.conv = s.tensor_f32(pre + 'conv1d.weight').reshape(8192, 4)
        self.A_log = s.tensor_f32(pre + 'A_log').reshape(-1)
        self.dt_bias = s.tensor_f32(pre + 'dt_bias').reshape(-1)
        self.norm_w = s.tensor_f32(pre + 'norm.weight')        # (128,)
        self.wo = s.tensor_f32(pre + 'out_proj.weight')        # (2048,4096)

    def __call__(self, x):
        T = x.shape[0]
        qkv = x @ self.wqkv.T
        z = x @ self.wz.T
        b = x @ self.wb.T
        a = x @ self.wa.T
        xp = np.zeros((T + 3, 8192), np.float32)
        xp[3:] = qkv
        conv = np.zeros((T, 8192), np.float32)
        for j in range(4):
            conv += xp[j:j + T] * self.conv[:, j]
        conv = silu(conv)
        k16 = conv[:, 2048:4096].reshape(T, 16, 128)
        q16 = conv[:, :2048].reshape(T, 16, 128)
        v = conv[:, 4096:].reshape(T, 32, 128)
        z = z.reshape(T, 32, 128)
        l2 = lambda t: t / np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-6)
        k16 = l2(k16)
        q16 = l2(q16) * (128 ** -0.5)  # reference: scale after l2norm
        # k->v grouping: v-head 2h/2h+1 use k/q head h  (np.repeat(x,2,head))
        k = np.repeat(k16, 2, axis=1)                  # (T,32,128)
        q = np.repeat(q16, 2, axis=1)
        beta = sigmoid(b)
        g = -np.exp(self.A_log) * np.logaddexp(0.0, a + self.dt_bias)
        out = _chunked_delta(q, k, v, beta, g)
        # gated norm (RMSNormGated with output_gate_type='sigmoid'):
        # rms-normalize out per (token, v-head), then w, then sigmoid(z)
        var = np.mean(out * out, -1, keepdims=True)
        o = out * (1.0 / np.sqrt(var + 1e-6))
        o = o * self.norm_w[None, None, :] * sigmoid(z)
        return o.reshape(T, -1) @ self.wo.T


class FullAttn:
    """Qwen4ExpTextAttention with QSA indexer equivalence (T<=2048 prefill).

    16 q-heads; q_proj out 8192 = q(4096)|gate(4096) per head 256|256;
    2 kv-heads x8 repeat; q/k RMSNorm(1+w); rope 64/256 pairs(j,j+32);
    sigmoid gate before o_proj.
    """

    def __init__(self, s: DonorStreamer, L: int):
        pre = f'{P}layers.{L}.self_attn.'
        self.wq = s.tensor_f32(pre + 'q_proj.weight')     # (8192,2048)
        self.wk = s.tensor_f32(pre + 'k_proj.weight')     # (512,2048)
        self.wv = s.tensor_f32(pre + 'v_proj.weight')     # (512,2048)
        self.wo = s.tensor_f32(pre + 'o_proj.weight')     # (2048,4096)
        self.wqn = s.tensor_f32(pre + 'q_norm.weight')    # (256,)
        self.wkn = s.tensor_f32(pre + 'k_norm.weight')    # (256,)

    def __call__(self, x, cos, sin):
        T = x.shape[0]
        assert T <= 2048, 'QSA indexer equivalence requires T<=2048'
        qg = (x @ self.wq.T).reshape(T, 16, 512)
        q, gate = qg[..., :256], qg[..., 256:]
        q = rmsnorm_1pw(q, self.wqn)
        k = rmsnorm_1pw((x @ self.wk.T).reshape(T, 2, 256), self.wkn)
        v = (x @ self.wv.T).reshape(T, 2, 256)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        kh = np.repeat(k, 8, 1)
        vh = np.repeat(v, 8, 1)
        sc = np.einsum('thd,shd->hts', q, kh) * (256 ** -0.5)
        mask = np.triu(np.ones((T, T), bool), 1)
        sc = np.where(mask[None], -np.inf, sc)
        p = np.exp(sc - sc.max(-1, keepdims=True))
        p = p / p.sum(-1, keepdims=True)
        ao = np.einsum('hts,shd->thd', p, vh).reshape(T, -1)
        ao = ao * sigmoid(gate.reshape(T, -1))
        return ao @ self.wo.T


class MoE:
    """Qwen4ExpTextSparseMoeBlock — 256 experts fused + top-8 router + shared.

    full_fetch=False (default): per-expert on-demand slices, serial per
        expert — bounded RAM (8MB), but slow at scale (3MB/s observed).
    full_fetch=True: selection-first parallel fetch. The router decides the
        expert set BEFORE any expert bytes move (router weight is 1MB); then
        the SELECTED experts' byte ranges are fetched in parallel chunk
        requests and widened per expert on use. Peak RAM = bytes of the
        selected experts (typically 24-64 of 256 -> 30-80MB), never the full
        1.6GB fused tensors (which OOM'd a 4GB box at 64 seqs).
    capture: optional dict collects router_logits/probs/idx/w.
    """

    def __init__(self, s: DonorStreamer, L: int, E=256, I=512, topk=8,
                 full_fetch=False):
        self.s = s
        self.pre = f'{P}layers.{L}.mlp.'
        self.wr = s.tensor_f32(self.pre + 'gate.weight')                    # (256,2048) 1MB
        self.sh_g = s.tensor_f32(self.pre + 'shared_expert.gate_proj.weight')
        self.sh_u = s.tensor_f32(self.pre + 'shared_expert.up_proj.weight')
        self.sh_d = s.tensor_f32(self.pre + 'shared_expert.down_proj.weight')
        self.sg = s.tensor_f32(self.pre + 'shared_expert_gate.weight').reshape(-1)
        self.topk = topk
        self.full_fetch = full_fetch
        self._gu = None
        self._dn = None

    @staticmethod
    def _bf16_to_f32(buf, rows, cols):
        w = np.frombuffer(buf, np.uint16)
        x = (w.astype(np.uint32) << 16).view(np.float32)
        return x.reshape(rows, cols)

    GU_BYTES = 1024 * 2048 * 2      # one expert of gate_up (BF16)
    DN_BYTES = 2048 * 512 * 2       # one expert of down (BF16)

    def _fetch_selected(self, experts, workers=12):
        """Parallel chunked fetch of the byte ranges of the given experts."""
        from concurrent.futures import ThreadPoolExecutor
        gu_pre = self.pre + 'experts.gate_up_proj'
        dn_pre = self.pre + 'experts.down_proj'
        s = self.s
        hdr_gu = s.tensor_meta(gu_pre)
        hdr_dn = s.tensor_meta(dn_pre)
        a_gu = hdr_gu['data_offsets'][0]
        a_dn = hdr_dn['data_offsets'][0]
        jobs = []
        for e in experts:
            jobs.append((gu_pre, a_gu + e * self.GU_BYTES, self.GU_BYTES, 'gu', e))
            jobs.append((dn_pre, a_dn + e * self.DN_BYTES, self.DN_BYTES, 'dn', e))
        out = {}

        def work(j):
            name, off, n, kind, e = j
            data = s._range_read(s.weight_map[name], off, off + n, f'{kind}{e}')
            return (kind, e, data)

        with ThreadPoolExecutor(workers) as tp:
            for kind, e, data in tp.map(work, jobs):
                out[(kind, e)] = data
        return out

    def __call__(self, x, capture=None):
        logits = x @ self.wr.T
        probs = np.exp(logits - logits.max(-1, keepdims=True))
        probs = probs / probs.sum(-1, keepdims=True)
        order = np.argsort(-probs, 1, kind='stable')
        idx = order[:, :self.topk]
        w = np.take_along_axis(probs, idx, 1)
        w = w / w.sum(1, keepdims=True)
        y = np.zeros((x.shape[0], 2048), np.float32)
        contribution_l2_sum = np.zeros(self.wr.shape[0], np.float64)
        # per-selection weighted output norms, aligned with idx (N, topk)
        expert_norms = np.zeros((x.shape[0], self.topk), np.float32)
        if self.full_fetch:
            # windowed: fetch W experts at a time, compute, free — peak RAM
            # stays at W*(4.3+2.1)MB regardless of how many experts the
            # router picked (all-256 at 9938 tokens was 1.6GB -> OOM)
            sel = np.unique(idx)
            W = 24
            for w0 in range(0, len(sel), W):
                grp = sel[w0:w0 + W]
                bufs = self._fetch_selected(grp, workers=12)
                for e in grp:
                    tok, pos = np.where(idx == e)
                    gu_w = self._bf16_to_f32(bufs[('gu', int(e))], 1024, 2048)
                    dn_w = self._bf16_to_f32(bufs[('dn', int(e))], 2048, 512)
                    del bufs[('gu', int(e))], bufs[('dn', int(e))]
                    xe = x[tok]
                    gu = xe @ gu_w.T
                    g_, u_ = gu[:, :512], gu[:, 512:]
                    ye = (silu(g_) * u_) @ dn_w.T
                    ye = ye * w[tok, pos][:, None]
                    if capture is not None:
                        en = np.linalg.norm(ye, axis=1)
                        contribution_l2_sum[int(e)] += en.sum()
                        expert_norms[tok, pos] = en
                    np.add.at(y, tok, ye)
                del bufs
        else:
            for e in np.unique(idx):
                tok, pos = np.where(idx == e)
                gu_w = self.s.tensor_slice_f32(self.pre + 'experts.gate_up_proj', int(e))
                dn_w = self.s.tensor_slice_f32(self.pre + 'experts.down_proj', int(e))
                xe = x[tok]
                gu = xe @ gu_w.T
                g_, u_ = gu[:, :512], gu[:, 512:]
                ye = (silu(g_) * u_) @ dn_w.T
                ye = ye * w[tok, pos][:, None]
                if capture is not None:
                    contribution_l2_sum[int(e)] += np.linalg.norm(ye, axis=1).sum()
                np.add.at(y, tok, ye)
        sh = (silu(x @ self.sh_g.T) * (x @ self.sh_u.T)) @ self.sh_d.T
        y = y + sh * sigmoid(x @ self.sg)[:, None]
        if capture is not None:
            capture['topk_idx'] = idx
            capture['topk_w'] = w
            capture['contribution_l2_sum'] = contribution_l2_sum
            capture['router_logits'] = logits
            capture['expert_norms'] = expert_norms
        return y


class ModelMixer:
    """Model-level hyper_connection_mixer (use_combine=False): returns the
    mean over the 4 streams as the final hidden state (line 1690)."""

    def __init__(self, s: DonorStreamer):
        pre = f'{P}hyper_connection_mixer.'
        self.w_norm = s.tensor_f32(pre + 'hc_norm.weight')
        self.w_down = s.tensor_f32(pre + 'input_mix_weight_down.weight')
        self.w_up = s.tensor_f32(pre + 'input_mix_weight_up.weight')

    def __call__(self, x):
        normed = rmsnorm_grouped(x.reshape(x.shape[0], -1), self.w_norm)
        mix = sigmoid((silu(normed @ self.w_down.T / 4.0)) @ self.w_up.T)
        return (mix.reshape(x.shape[0], 4, 2048) * normed.reshape(x.shape[0], 4, 2048)).mean(1)


class DonorModel:
    """Layer-batched donor forward over HTTP ranges."""

    def __init__(self, streamer: DonorStreamer):
        self.s = streamer
        self.ple_mult = None
        self.ple_hs = None
        self.ple_ho = None
        self._fetch_ple_constants()

    # ---- PLE constants (I64, shard 33) ---------------------------------
    def _fetch_ple_constants(self):
        pre = f'{P}layers.1.ple.ple_embedding.'
        self.ple_mult = self.s.tensor_i64(pre + 'layer_multipliers')
        self.ple_hs = self.s.tensor_i64(pre + 'ngram_heads_vocab_sizes')
        self.ple_ho = self.s.tensor_i64(pre + 'ngram_heads_offsets')

    # ---- forward ---------------------------------------------------------
    def forward(self, seqs: List[np.ndarray], ple_rows: Optional[Dict[int, np.ndarray]],
                on_layer=None, capture_per_layer=None):
        """seqs: list of token-id arrays; all flow through layer-by-layer.

        ple_rows: pre-fetched ngram rows (PleRowFetcher). Required — PLE is
        part of the architecture (layer 1); skipping it would corrupt every
        downstream state.
        Returns final hidden states per seq AFTER model mixer (T, 2048).
        """
        # embedding (untied; gather rows)
        h_list = []
        for ids in seqs:
            h_list.append(self.s.embed_rows(np.asarray(ids, np.int64)))
        maxT = max(x.shape[0] for x in h_list)
        H = np.zeros((len(seqs), maxT, 4, 2048), np.float32)
        for i, h in enumerate(h_list):
            H[i, :h.shape[0]] = h.reshape(h.shape[0], 1, 2048) * np.array([1.0, 1.0, 1.0, 1.0], np.float32).reshape(1, 1, 4, 1)
        # layer 0..39
        for L in range(40):
            if on_layer:
                on_layer(L)
            # PLE at layer 1 (index 1): hidden = hidden + ple(hidden, ids)
            if L == 1:
                H = self._apply_ple(H, seqs, ple_rows)
            is_lin = self._is_linear(L)
            att = LinearAttn(self.s, L) if is_lin else FullAttn(self.s, L)
            moe = MoE(self.s, L)
            att_hc = GatedResidual(self.s, L, 'attn')
            moe_hc = GatedResidual(self.s, L, 'mlp')
            for i in range(len(seqs)):
                T = h_list[i].shape[0]
                x = H[i, :T].reshape(T, -1)                # (T,8192)
                # attn hyper-connection
                mixed, hyper_in, inj = att_hc(x)
                cos, sin = rope_tables(T)
                a = att(mixed) if is_lin else att(mixed, cos, sin)
                # per stream s: hyper + a * inj[:, s]  -> (T, 8192)
                x = hyper_in + (inj[:, :, None] * a[:, None, :]).reshape(T, 8192)
                # mlp hyper-connection
                mixed2, hyper_in2, inj2 = moe_hc(x)
                cap = {} if capture_per_layer is not None else None
                m = moe(mixed2, capture=cap)
                if cap is not None:
                    dst = capture_per_layer[L]
                    idx = cap["topk_idx"].reshape(-1)
                    weights = cap["topk_w"].reshape(-1)
                    dst["selection_count"] += np.bincount(idx, minlength=256)
                    np.add.at(dst["routing_weight_sum"], idx, weights)
                    dst["contribution_l2_sum"] += cap["contribution_l2_sum"]
                x = hyper_in2 + (inj2[:, :, None] * m[:, None, :]).reshape(T, 8192)
                H[i, :T] = x.reshape(T, 4, 2048)
            del att, moe, att_hc, moe_hc
        # final: model mixer over 4 streams
        out = []
        mixer = ModelMixer(self.s)
        for i in range(len(seqs)):
            T = h_list[i].shape[0]
            out.append(mixer(H[i, :T].reshape(T, -1)))
        return out

    def _is_linear(self, L):
        return L % 4 != 3   # layer_types: full at 3,7,11,...,39

    def _apply_ple(self, H, seqs, ple_rows):
        """PLE layer-1 injection: hidden = hidden + ple_out (T,4,2048)."""
        pre = f'{P}layers.1.ple.'
        s = self.s
        w_key = s.tensor_f32(pre + 'key_proj.weight')      # (8192, 2048)
        w_val = s.tensor_f32(pre + 'value_proj.weight')    # (2048, 2048)
        w_nk = s.tensor_f32(pre + 'norm_key.weight')       # (8192,)
        w_nq = s.tensor_f32(pre + 'norm_query.weight')     # (8192,)
        w_nc = s.tensor_f32(pre + 'norm_conv.weight')      # (8192,)
        conv_w = s.tensor_f32(pre + 'conv1d.weight').reshape(8192, 4)  # depthwise k=4 d=3
        for i, ids in enumerate(seqs):
            T = len(ids)                                  # true seq length
            x = H[i, :T].reshape(T, -1)                    # (T,8192)
            # ngram embedding rows for this seq
            emb = self._ple_emb(ids, ple_rows)             # (T, 2048)
            key = (emb @ w_key.T).reshape(T, 4, 2048)
            val = emb @ w_val.T                            # (T,2048)
            kn = rmsnorm_grouped(key.reshape(T, -1), w_nk).reshape(T, 4, 2048)
            qn = rmsnorm_grouped(x, w_nq).reshape(T, 4, 2048)
            gate = (kn * qn).sum(-1, keepdims=True) / math.sqrt(2048)
            gate = np.sqrt(np.abs(gate) + 1e-6) * np.sign(gate)
            gated = sigmoid(gate) * val[:, None, :]        # (T,4,2048)
            # norm_conv on gated (T,8192), then depthwise conv k=4 dil=3 + SiLU
            gn = rmsnorm_grouped(gated.reshape(T, -1), w_nc)
            xp = np.zeros((T + 9, 8192), np.float32)       # dilation 3: span 9
            xp[9:] = gn
            conv = np.zeros((T, 8192), np.float32)
            for j in range(4):
                conv += xp[j * 3:j * 3 + T] * conv_w[:, j]
            conv = silu(conv)
            out = gated.reshape(T, -1) + conv
            H[i, :T] = (H[i, :T].reshape(T, -1) + out).reshape(T, 4, 2048)
        return H

    def _ple_emb(self, ids, ple_rows):
        """(T, 2048) embedding from pre-fetched rows; hash same as fetcher."""
        m, hs, ho = self.ple_mult, self.ple_hs, self.ple_ho
        t = np.asarray(ids, np.int64)
        T = len(t)
        prev1 = np.empty(T, np.int64); prev2 = np.empty(T, np.int64)
        last_eos = -1
        for i in range(T):
            if t[i] == EOS:
                last_eos = i
            seg_start = last_eos + 1
            prev1[i] = t[i - 1] if i - 1 >= seg_start and i - 1 >= 0 else EOS
            prev2[i] = t[i - 2] if i - 2 >= seg_start and i - 2 >= 0 else EOS
        bi = (t * m[0]) ^ (prev1 * m[1])
        tri = bi ^ (prev2 * m[2])
        emb = np.zeros((T, 2048), np.float32)
        for h in range(16):
            src = bi if h < 8 else tri
            r = ho[h] + (src % hs[h])
            slot = emb[:, h * 128:(h + 1) * 128]
            slot[:] = np.stack([ple_rows[int(x)] for x in r])
        return emb

    def _tlen(self, H, i):
        return H[i].shape[0]
