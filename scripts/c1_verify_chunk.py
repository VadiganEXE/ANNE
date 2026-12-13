"""Verify donor LinearAttn (chunked) vs the torch-parity-tested per-token path,
on a real layer, then time both at capture scale."""
import sys, time
sys.path.insert(0, '.')
import numpy as np
from pathlib import Path
from anne.donor import DonorStreamer
from anne_np import donor_runner as DR

tok = open('/home/z/my-project/anne_repo/Hf.txt').read().strip()
s = DonorStreamer('orcarouter/Qwen4-35B-A3B-abliterated', Path('donor_index.json'),
                  token=tok, cache_dir='state/donor_hdrs')
rs = np.random.RandomState(3)
for L in (0, 5, 12):
    la = DR.LinearAttn(s, L)
    for T in (70, 512):
        x = rs.randn(T, 2048).astype(np.float32)
        t0 = time.time(); got = la(x); dt_new = time.time() - t0
        # old per-token loop, reconstructed inline (from git history form)
        qkv = x @ la.wqkv.T
        z = x @ la.wz.T
        b = x @ la.wb.T
        a = x @ la.wa.T
        xp = np.zeros((T + 3, 8192), np.float32); xp[3:] = qkv
        conv = np.zeros((T, 8192), np.float32)
        for j in range(4):
            conv += xp[j:j + T] * la.conv[:, j]
        from anne_np.donor_runner import silu, sigmoid
        conv = silu(conv)
        k16 = conv[:, 2048:4096].reshape(T, 16, 128)
        q16 = conv[:, :2048].reshape(T, 16, 128)
        v = conv[:, 4096:].reshape(T, 32, 128)
        z = z.reshape(T, 32, 128)
        l2 = lambda t: t / np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-6)
        k16 = l2(k16); q16 = l2(q16) * (128 ** -0.5)
        k = np.repeat(k16, 2, 1); q = np.repeat(q16, 2, 1)
        beta = sigmoid(b)
        g = -np.exp(la.A_log) * np.logaddexp(0.0, a + la.dt_bias)
        t0 = time.time()
        out = np.zeros((T, 32, 128), np.float32)
        S = np.zeros((32, 128, 128), np.float32)
        for t in range(T):
            S = S * np.exp(g[t])[:, None, None]
            kv_mem = np.einsum('hkd,hk->hd', S, k[t])
            delta = (v[t] - kv_mem) * beta[t][:, None]
            S = S + k[t][:, :, None] * delta[:, None, :]
            out[t] = np.einsum('hkd,hk->hd', S, q[t])
        var = np.mean(out * out, -1, keepdims=True)
        o = out * (1.0 / np.sqrt(var + 1e-6))
        o = o * la.norm_w[None, None, :] * sigmoid(z)
        ref = o.reshape(T, -1) @ la.wo.T
        dt_old = time.time() - t0
        err = np.abs(ref - got).max()
        print(f'L{L} T={T}: max|diff|={err:.2e}  old={dt_old:.2f}s new={dt_new:.2f}s '
              f'({dt_old/dt_new:.0f}x)')
        assert err < 1e-4, f'MISMATCH L{L} T={T}'
print('ALL OK')
