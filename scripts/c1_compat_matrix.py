"""Held-out target-MoE-input -> donor-MoE-input compatibility matrix."""
import json,time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
CAP=ROOT/"state/capture"
FIT,HOLD,LAM=2048,1024,1e-4

def pair_metrics(job):
    t,d=job
    with np.load(CAP/"target"/f"L{t}.npz") as zt, np.load(CAP/"donor"/f"L{d}.npz") as zd:
        if not np.array_equal(zt["sample_indices"],zd["sample_indices"]):
            raise ValueError(f"sample indices differ for target {t}, donor {d}")
        xtf=zt["Xs"][:FIT].astype(np.float32)
        xth=zt["Xs"][FIT:FIT+HOLD].astype(np.float32)
        xdf=zd["Xs"][:FIT].astype(np.float32)
        xdh=zd["Xs"][FIT:FIT+HOLD].astype(np.float32)
    gram=xtf.T@xtf
    reg=gram+LAM*(np.trace(gram)/gram.shape[0])*np.eye(gram.shape[0],dtype=np.float32)
    A=np.linalg.solve(reg,xtf.T@xdf)
    err=float(np.linalg.norm(xth@A-xdh)/max(float(np.linalg.norm(xdh)),1e-9))
    return t,d,err

def main():
    out=ROOT/"state/layer_compat.json"; results={}
    mt=json.loads((CAP/"target"/"capture_manifest.json").read_text())
    md=json.loads((CAP/"donor"/"capture_manifest.json").read_text())
    if mt.get("token_fingerprint")!=md.get("token_fingerprint"):
        raise SystemExit("target/donor captures have different token fingerprints")
    if mt.get("sample_seed")!=md.get("sample_seed"):
        raise SystemExit("target/donor captures have different sample seeds")
    if not mt.get("model_identity") or not md.get("model_identity"):
        raise SystemExit("capture manifests are outdated; rerun scripts/c1_capture.py for both models")
    fingerprint=":".join((mt["token_fingerprint"],str(mt["sample_seed"]),str(mt["sample_count"]),mt["model_identity"],md["model_identity"]))
    fp_path=ROOT/"state/layer_compat.fingerprint"
    old_fingerprint=fp_path.read_text().strip() if fp_path.exists() else None
    if old_fingerprint==fingerprint and out.exists():
        try: results=json.loads(out.read_text())
        except json.JSONDecodeError: results={}
    else:
        results={}
        fp_path.write_text(fingerprint)
    jobs=[(t,d) for t in range(24) for d in range(40) if f"{t},{d}" not in results]
    print(f"{len(jobs)} pairs remaining")
    started=time.time()
    with Pool(2) as pool:
        for n,(t,d,e) in enumerate(pool.imap(pair_metrics,jobs),1):
            results[f"{t},{d}"]={"e_in":round(e,6),"verdict":"compatible" if e<=.25 else "incompatible"}
            if n%20==0:
                tmp=out.with_suffix(".tmp"); tmp.write_text(json.dumps(results)); tmp.replace(out)
                print(f"{len(results)}/960 in {time.time()-started:.0f}s",flush=True)
    tmp=out.with_suffix(".tmp"); tmp.write_text(json.dumps(results)); tmp.replace(out)
    for t in range(24):
        e,d=min((results[f"{t},{d}"]["e_in"],d) for d in range(40))
        print(f"target L{t:02d}: best donor L{d:02d}, held-out e_in={e:.4f}")
    print(f"saved {len(results)} input-space compatibility pairs")

if __name__=="__main__": main()
