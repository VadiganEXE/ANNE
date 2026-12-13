"""B2b: PLE parity with a stub n-gram embedding (the real one is 82 GB).

The stub NgramEmbedding returns rows from the pre-fetched rmap using the
reference's own hash math, so the torch layer runs key_proj/value_proj/
norms/gate/conv on identical embedding values as the numpy path.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from transformers import AutoConfig  # noqa: E402
import transformers.models.qwen4_exp.modeling_qwen4_exp as MM  # noqa: E402

from anne.donor import DonorStreamer  # noqa: E402
from anne_np import donor_runner as DR  # noqa: E402

tok = open('/home/z/my-project/anne_repo/Hf.txt').read().strip()
s = DonorStreamer('orcarouter/Qwen4-35B-A3B-abliterated', ROOT / 'donor_index.json',
                  token=tok, cache_dir=ROOT / 'state/donor_hdrs')
cfg = AutoConfig.from_pretrained('orcarouter/Qwen4-35B-A3B-abliterated', token=tok).text_config


def setp(mod, attr, arr):
    parts = attr.split('.')
    o = mod
    for p in parts[:-1]:
        o = getattr(o, p)
    with torch.no_grad():
        getattr(o, parts[-1]).copy_(torch.from_numpy(np.ascontiguousarray(arr)))


def main():
    dm = DR.DonorModel(s)
    fetcher = DR.PleRowFetcher(s, dm.ple_mult, dm.ple_hs, dm.ple_ho)
    seq = np.array([248044, 5, 6, 248044, 9, 10, 11])
    rows = fetcher.needed_rows([seq])
    rmap = fetcher.fetch(rows)
    print(f'ple rows: {len(rows)} (for seq len {len(seq)})')

    # ---- stub the NgramEmbedding with an rmap-backed lookup
    class StubEmbed(torch.nn.Module):
        def __init__(self, rmap, *a, **k):
            super().__init__()
            self.rmap = rmap

        def forward(self, input_ids, cache=None, **kw):
            # reference NGramEmbedding: hash token ids -> (b, T, 16) row ids
            # -> (b, T, 2048). We reproduce the hash (identical to the numpy
            # fetcher) and serve rows from rmap.
            ids = input_ids.long().numpy()
            b, T = ids.shape
            m, hs, ho = dm.ple_mult, dm.ple_hs, dm.ple_ho
            emb = np.zeros((b, T, 2048), np.float32)
            for i in range(b):
                t = ids[i]
                prev1 = np.empty(T, np.int64)
                prev2 = np.empty(T, np.int64)
                last_eos = -1
                for j in range(T):
                    if t[j] == DR.EOS:
                        last_eos = j
                    seg = last_eos + 1
                    prev1[j] = t[j - 1] if j - 1 >= seg and j - 1 >= 0 else DR.EOS
                    prev2[j] = t[j - 2] if j - 2 >= seg and j - 2 >= 0 else DR.EOS
                bi = (t * m[0]) ^ (prev1 * m[1])
                tri = bi ^ (prev2 * m[2])
                for h in range(8):
                    r = ho[h] + (bi % hs[h])
                    for j in range(T):
                        emb[i, j, h * 128:(h + 1) * 128] = self.rmap[int(r[j])]
                for h in range(8, 16):
                    r = ho[h] + (tri % hs[h])
                    for j in range(T):
                        emb[i, j, h * 128:(h + 1) * 128] = self.rmap[int(r[j])]
            return torch.from_numpy(emb)

    orig_cls = MM.Qwen4ExpTextNGramEmbedding
    MM.Qwen4ExpTextNGramEmbedding = lambda cfg_, dim, li, pli: StubEmbed(rmap)
    try:
        ple_t = MM.Qwen4ExpTextPLELayer(cfg, 1, ple_layer_index=0)
    finally:
        MM.Qwen4ExpTextNGramEmbedding = orig_cls
    ple_t.ple_embedding = StubEmbed(rmap)

    pre1 = 'model.language_model.layers.1.ple.'
    setp(ple_t, 'key_proj.weight', s.tensor_f32(pre1 + 'key_proj.weight'))
    setp(ple_t, 'value_proj.weight', s.tensor_f32(pre1 + 'value_proj.weight'))
    setp(ple_t, 'norm_key.weight', s.tensor_f32(pre1 + 'norm_key.weight'))
    setp(ple_t, 'norm_query.weight', s.tensor_f32(pre1 + 'norm_query.weight'))
    setp(ple_t, 'norm_conv.weight', s.tensor_f32(pre1 + 'norm_conv.weight'))
    setp(ple_t, 'conv1d.weight', s.tensor_f32(pre1 + 'conv1d.weight'))

    H_in = (np.random.RandomState(3).randn(7, 8192) * 2).astype(np.float32)
    with torch.no_grad():
        ple_out_t = ple_t(torch.from_numpy(H_in).unsqueeze(0),
                          torch.tensor(seq)[None], cache=None)[0].numpy()

    H = np.zeros((1, 7, 4, 2048), np.float32)
    H[0] = H_in.reshape(7, 4, 2048)
    Hn = dm._apply_ple(H, [seq], rmap)
    ple_out_n = Hn[0].reshape(7, -1) - H_in    # what PLE added
    d = np.abs(ple_out_t - ple_out_n).max()
    sc = max(abs(ple_out_t).max(), 1e-9)
    print(f'PLE full layer: rel={d/sc:.6f} {"OK" if d/sc < 5e-3 else "DIFF"}')
    print('torch out[0,:5]:', ple_out_t[0, :5])
    print('numpy out[0,:5]:', ple_out_n[0, :5])


if __name__ == '__main__':
    main()
