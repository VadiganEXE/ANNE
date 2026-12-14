#!/usr/bin/env python3
"""Compare candidate/base NLL on the same held-out sequence set."""
import argparse,json,sys,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from anne_np.runner import Runner

def nll(runner,sequences,label):
    values=[]
    for i,ids in enumerate(sequences,1):
        ids=np.asarray(ids,dtype=np.int64); h=runner.forward(ids)
        values.append(float(runner.logZ_targets(h[:-1],ids[1:]).mean()))
        print(f"{label}: {i}/{len(sequences)}",flush=True)
    return float(np.mean(values))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--base",default=str(ROOT/"basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated"))
    ap.add_argument("--candidate",default=str(ROOT/"output/ANNE-candidate"))
    ap.add_argument("--max-nll-regression",type=float,default=.01)
    ap.add_argument("--sequences",type=int,default=48)
    a=ap.parse_args()
    manifest_path=Path(a.candidate)/"checkpoint_manifest.json"
    if not manifest_path.is_file(): raise SystemExit("candidate checkpoint manifest missing")
    checkpoint_manifest=json.loads(manifest_path.read_text())
    digest=hashlib.sha256()
    with open(Path(a.base)/"model.safetensors","rb") as base_file:
        for chunk in iter(lambda:base_file.read(8*1024*1024),b""): digest.update(chunk)
    if digest.hexdigest()!=checkpoint_manifest.get("base_sha256"):
        raise SystemExit("candidate was not built from the supplied base checkpoint")
    p=ROOT/"datasets/eval_seqs.npy"
    if not p.is_file(): raise SystemExit(f"missing {p}")
    seqs=list(np.load(p,allow_pickle=True))[:a.sequences]
    if not seqs: raise SystemExit("evaluation set empty")
    base=nll(Runner(a.base),seqs,"base")
    cand=nll(Runner(a.candidate),seqs,"candidate")
    delta=cand-base
    report={"base_nll":base,"candidate_nll":cand,"delta":delta,
            "max_allowed_regression":a.max_nll_regression,"passed":delta<=a.max_nll_regression,
            "sequences":len(seqs),"capability_gain_proven":False,
            "note":"NLL preservation is not proof of donor capability transfer."}
    (ROOT/"state/candidate_validation.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2)); return 0 if report["passed"] else 2

if __name__=="__main__": raise SystemExit(main())
