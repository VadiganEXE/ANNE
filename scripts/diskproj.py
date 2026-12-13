"""Exact disk projection for stage C of run 20261210-043038-68ca.

Measures (bytes, no rounding):
  fs avail, pack bytes + per-layer, samples bytes, base model bytes
Computes the projected free space at the worst moment of stage C
(output complete, all pack deleted) and prints a verdict.
"""
import os, stat

def fs_avail(path):
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize

def du_bytes(path):
    total = 0
    for root, dirs, files in os.walk(path):
        for f in files:
            fp = os.path.join(root, f)
            try:
                total += os.lstat(fp).st_size
            except OSError:
                pass
    return total

CACHE = '/home/z/my-project/anne_repo/cache/20261210-043038-68ca'
PACK = CACHE + '/pack'
SAMPLES = CACHE + '/samples'
BASE = '/home/z/my-project/anne_repo/basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated/model.safetensors'
OUT_SIZE = 3785700840  # bytes the fixed writer produces

avail = fs_avail('/')
pack = du_bytes(PACK)
samples = du_bytes(SAMPLES)
base = os.stat(BASE).st_size

import glob
npzs = glob.glob(PACK + '/*.npz')
n_layers = len(npzs)
per_layer = pack / max(n_layers, 1)

L_TOTAL = 24
pack_at_B_end = per_layer * L_TOTAL           # if npz sizes are uniform
remaining_pack_growth = pack_at_B_end - pack  # what stage B still adds

# stage C lifecycle:
#   start: samples rmtree'd (+samples), output begins
#   during: layer npz deleted after its last patch; approx tracks progress
#   end:   avail_end = avail - remaining_pack_growth + samples - OUT_SIZE + pack_at_B_end
avail_end = avail - remaining_pack_growth + samples - OUT_SIZE + pack_at_B_end
# worst point ~ f=1 if deletions track; the true min over f:
#   avail(f) = avail_now - remaining_growth - OUT_SIZE*f + pack_at_B_end*f
# monotone in f by (pack_at_B_end - OUT_SIZE); min at f=1 if pack < OUT_SIZE
print(f"fs avail now           : {avail/2**30:7.3f} GiB")
print(f"pack bytes ({n_layers}/24)    : {pack/2**30:7.3f} GiB  ({per_layer/2**20:.1f} MiB/layer)")
print(f"pack at stage-B end    : {pack_at_B_end/2**30:7.3f} GiB (projected)")
print(f"remaining stage-B grow : {remaining_pack_growth/2**30:7.3f} GiB")
print(f"samples (freed at C)   : {samples/2**30:7.3f} GiB")
print(f"output size at C end   : {OUT_SIZE/2**30:7.3f} GiB")
print(f"base model             : {base/2**30:7.3f} GiB")
print(f"--- projection ---")
print(f"avail at stage C start : {(avail - remaining_pack_growth + samples)/2**30:7.3f} GiB")
print(f"avail at stage C END   : {avail_end/2**30:7.3f} GiB")
margin = avail_end
if margin >= 300 * 2**20:
    print("VERDICT: OK - fits with >=300MiB margin")
elif margin >= 0:
    print("VERDICT: TIGHT - fits but <300MiB margin; free extras if possible")
else:
    print(f"VERDICT: SHORT by {-margin/2**20:.0f} MiB - MUST free space before stage C")
