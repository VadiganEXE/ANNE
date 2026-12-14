#!/usr/bin/env python3
"""Write aligned expert patches into a new atomic safetensors checkpoint."""
import argparse,json,sys,shutil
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
    identities={ev.get("target_model_identity") for ev in metadata.get("evidence",[])}
    if len(identities)!=1 or None in identities:
        raise SystemExit("patch archive lacks a single verified target model identity")
    base_file=Path(a.base).resolve()
    base_stat=base_file.stat()
    actual_identity=f"{base_file}:{base_stat.st_size}:{base_stat.st_mtime_ns}"
    if actual_identity!=next(iter(identities)):
        raise SystemExit("patch archive was built for a different target checkpoint")
    base_dir=base_file.parent
    output_dir=Path(a.output).resolve().parent
    output_dir.mkdir(parents=True,exist_ok=True)
    # A standalone model directory also needs the base config/tokenizer files.
    for item in base_dir.iterdir():
        if item.is_file() and item.name != Path(a.base).name:
            destination=output_dir/item.name
            if not destination.exists():
                shutil.copy2(item,destination)
    report=write_safetensors_atomic(a.base,a.output,patches,overwrite=a.overwrite)
    report["alignment_evidence"]=metadata
    manifest=Path(a.output).parent/"checkpoint_manifest.json"
    manifest.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=="__main__": main()
