"""Compute the 24 x 40 ERA compatibility matrix — v3 (stateless).

v3 redesign after the v2 OOM post-mortem (worker RSS 2.17GB, OOM-killed):
v2 cached every layer's Xs+hs in each worker (target 1.6GB + donor 2.7GB
including hs arrays pair_metrics never reads) — the caches were the
product of v1's cost model, where the SVD in ridge_solve (~15s of the
33s/pair) made factor reuse the win. Under solve/cholesky the factor
build is ~0.3s, so per-layer caches buy nothing and only burn RAM.

v3 is STATELESS per pair:
  - each pair opens both npz lazily, reads only the slices it needs
    (rows [:2048] fit + [2048:3072] holdout), closes the file;
  - peak transient memory per worker < 200MB (vs v2's 2.17GB);
  - no shared caches -> no OOM class, no fork copy-on-write traps.

A_out semantics fix (v2 bug): A_out maps donor expert output INTO the
target residual geometry — Yt is the TARGET layer's hs (spec §4.3),
not the donor's own hs. v2 regressed donor->donor, silently.

Result streaming (v1/v2 lesson): imap + chunksize=4, parent prints and
atomic-saves (tmp+rename) every 20 pairs; resume from the JSON.

Math per pair (fp32, lam = 1e-4 * tr/n):
  A_in  = (Xt^T Xt + lam I)^-1 (Xt^T Xd)      e_in on rows 2048:3072
  A_out = (Xd^T Xd + lam I)^-1 (Xd^T Yt)      e_out on rows 2048:3072
"""
import sys, json, time
from pathlib import Path
import numpy as np

sys.path.insert(0, '.')

CAP = Path('state/capture')
FIT = 2048
HOLD = 1024
LAM = 1e-4


def pair_metrics(tL, dL):
    """e_in, e_out for (target tL, donor dL). Stateless, no caches."""
    with np.load(CAP / 'target' / f'L{tL}.npz') as zt, \
         np.load(CAP / 'donor' / f'L{dL}.npz') as zd:
        # fit slices then holdout slices; npz member access is row-copy
        Xt_f = zt['Xs'][:FIT].astype(np.float32)
        Xt_h = zt['Xs'][FIT:FIT+HOLD].astype(np.float32)
        Yt_f = zt['hs'][:FIT].astype(np.float32)
        Yt_h = zt['hs'][FIT:FIT+HOLD].astype(np.float32)
        Xd_f = zd['Xs'][:FIT].astype(np.float32)
        Xd_h = zd['Xs'][FIT:FIT+HOLD].astype(np.float32)

    # A_in: target X -> donor X
    Stt = Xt_f.T @ Xt_f
    A_in = np.linalg.solve(
        Stt + LAM * (np.trace(Stt) / Stt.shape[0]) * np.eye(Stt.shape[0], dtype=np.float32),
        Xt_f.T @ Xd_f)
    e_in = float(np.linalg.norm(Xt_h @ A_in - Xd_h)
                 / max(float(np.linalg.norm(Xd_h)), 1e-9))
    # A_out: donor expert output -> TARGET residual stream (spec 4.3)
    Sdd = Xd_f.T @ Xd_f
    A_out = np.linalg.solve(
        Sdd + LAM * (np.trace(Sdd) / Sdd.shape[0]) * np.eye(Sdd.shape[0], dtype=np.float32),
        Xd_f.T @ Yt_f)
    e_out = float(np.linalg.norm(Xd_h @ A_out - Yt_h)
                  / max(float(np.linalg.norm(Yt_h)), 1e-9))
    return e_in, e_out


def verdict(e_in, e_out):
    if e_in < 0.10 and e_out < 0.15:
        return 'compatible_with_transform'
    if e_in < 0.25 and e_out < 0.35:
        return 'compatible_with_substantial_information_loss'
    return 'incompatible'


def _pair_star(job):
    return pair_metrics(*job)


def main():
    from multiprocessing import Pool
    dump = Path('state/layer_compat.json')
    results = {}
    if dump.exists():
        try:
            results = json.loads(dump.read_text())
            print(f'resume: {len(results)}/960 pairs done', flush=True)
        except Exception:
            results = {}
    jobs = [(t, d) for t in range(24) for d in range(40)
            if f'{t},{d}' not in results]
    print(f'{len(jobs)} pairs to compute', flush=True)
    t0 = time.time()
    n_done = 0
    with Pool(2) as pool:
        for (t, d), (e_in, e_out) in zip(
                jobs, pool.imap(_pair_star, jobs, chunksize=4)):
            results[f'{t},{d}'] = dict(e_in=round(e_in, 4), e_out=round(e_out, 4),
                                       verdict=verdict(e_in, e_out))
            n_done += 1
            if n_done % 20 == 0:
                tmp = dump.with_suffix('.tmp')
                tmp.write_text(json.dumps(results))
                tmp.replace(dump)
                print(f'{len(results)}/960, {time.time()-t0:.0f}s '
                      f'({(time.time()-t0)/n_done:.2f}s/pair)', flush=True)
    tmp = dump.with_suffix('.tmp')
    tmp.write_text(json.dumps(results))
    tmp.replace(dump)
    print('\n=== best donor per target layer (by e_in) ===', flush=True)
    for t in range(24):
        row = sorted((results[f'{t},{d}']['e_in'], d) for d in range(40))
        be, bd = row[0]
        v = results[f'{t},{bd}']['verdict']
        print(f'target L{t:2d}: best donor L{bd:2d} e_in={be:.4f} [{v}]  '
              f'2nd: L{row[1][1]:2d} ({row[1][0]:.4f})  '
              f'3rd: L{row[2][1]:2d} ({row[2][0]:.4f})', flush=True)
    print('\n=== best donor per target layer (by e_out) ===', flush=True)
    for t in range(24):
        row = sorted((results[f'{t},{d}']['e_out'], d) for d in range(40))
        be, bd = row[0]
        print(f'target L{t:2d}: best donor L{bd:2d} e_out={be:.4f}  '
              f'2nd: L{row[1][1]:2d} ({row[1][0]:.4f})', flush=True)
    print(f'\nDONE: {len(results)} pairs in {time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
