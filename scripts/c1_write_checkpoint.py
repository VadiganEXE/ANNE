#!/usr/bin/env python3
"""Write aligned expert patches into a new atomic safetensors checkpoint."""
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from anne.checkpoint import write_safetensors_atomic

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--base",default=str(ROOT/"basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated/model.safetensors"))
    ap.add_argument("--patches",default=str(ROOT/"state/aligned_patches.npz"))
    ap.add_argument("--output",default=str(ROOT/"output/ANNE-candidate/model.safetensors"))
    ap.add_argument("--overwrite",action="store_true")
    a=ap.parse_args()
    with np.load(a.patches,allow_pickle=False) as z:
        metadata=json.loads(str(z["meta"])); arrays={k:z[k] for k in z.files if k!="meta"}
    suffix={"g":"gate_proj.weight","u":"up_proj.weight","d":"down_proj.weight"}; patches={}
    for key,value in arrays.items():
        if key[0] not in suffix: raise ValueError(f"invalid patch key {key}")
        layer,slot=map(int,key[1:].split("_"))
        name=f"model.language_model.layers.{layer}.mlp.experts.{slot}.{suffix[key[0]]}"
        if name in patches: raise ValueError(f"duplicate patch tensor {name}")
        patches[name]=value
    report=write_safetensors_atomic(a.base,a.output,patches,overwrite=a.overwrite)
    report["alignment_evidence"]=metadata
    manifest=Path(a.output).parent/"checkpoint_manifest.json"
    manifest.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=="__main__": main()
