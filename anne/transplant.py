"""Build fail-closed expert patches from paired target/donor captures."""
from pathlib import Path
import numpy as np
from anne.functional_alignment import AlignmentConfig, AlignmentRejected
from anne.compression_frontier import build_expert_patch_frontier

def _load_npz(path):
    with np.load(path,allow_pickle=False) as z: return {k:z[k] for k in z.files}

def _pick_donor(target_mask, donor_topk, used):
    n=len(target_mask); count=int(donor_topk.max())+1
    masks=np.zeros((n,count),dtype=bool); rows=np.arange(n)
    for j in range(donor_topk.shape[1]): masks[rows,donor_topk[:,j].astype(np.int64)]=True
    best,best_score=-1,-1.0
    for e in range(count):
        if e in used: continue
        union=np.count_nonzero(target_mask|masks[:,e])
        score=np.count_nonzero(target_mask&masks[:,e])/max(union,1)
        if score>best_score: best,best_score=e,float(score)
    if best<0: raise AlignmentRejected("no unused donor expert candidate")
    return best,best_score

def build_layer_slot_patch(*,target_layer,target_slot,donor_layer,target_capture_dir,
                           donor_capture_dir,target_runner,donor_streamer,
                           config=AlignmentConfig(),used_donor_experts=None):
    used=used_donor_experts if used_donor_experts is not None else set()
    zt=_load_npz(Path(target_capture_dir)/f"L{target_layer}.npz")
    zd=_load_npz(Path(donor_capture_dir)/f"L{donor_layer}.npz")
    for label,z in (("target",zt),("donor",zd)):
        if "sample_indices" not in z: raise AlignmentRejected(f"{label} capture missing sample_indices; recapture")
    ti,di=np.asarray(zt["sample_indices"]),np.asarray(zd["sample_indices"])
    if ti.shape!=di.shape or not np.array_equal(ti,di): raise AlignmentRejected("sampled token indices differ")
    if len(ti)!=len(zt["Xs"]) or len(ti)!=len(zd["Xs"]): raise AlignmentRejected("sample row count mismatch")
    if int(ti.max())>=len(zt["topk"]) or int(di.max())>=len(zd["topk"]): raise AlignmentRejected("sample index out of range")
    tt,dt=zt["topk"][ti].astype(np.int64),zd["topk"][di].astype(np.int64)
    target_mask=np.any(tt==int(target_slot),axis=1); active=np.flatnonzero(target_mask)
    minimum=max(config.min_train_rows*2,config.keep_channels*3)
    if len(active)<minimum: raise AlignmentRejected(f"target L{target_layer}/E{target_slot}: {len(active)} routed rows; need {minimum}")
    donor_id,jaccard=_pick_donor(target_mask,dt,{e for layer,e in used if layer==donor_layer})
    xt=zt["Xs"][active].astype(np.float32); xd=zd["Xs"][active].astype(np.float32)
    yt=target_runner.expert_output(xt,int(target_layer),int(target_slot))
    pre=f"model.language_model.layers.{donor_layer}.mlp.experts."
    fused=donor_streamer.tensor_slice_f32(pre+"gate_up_proj",donor_id)
    down=donor_streamer.tensor_slice_f32(pre+"down_proj",donor_id)
    if fused.shape!=(1024,2048) or down.shape!=(2048,512):
        raise AlignmentRejected(f"unexpected donor shapes {fused.shape}, {down.shape}")
    fitted=build_expert_patch_frontier(xt,xd,yt,fused[:512],fused[512:],down,config)
    used.add((donor_layer,donor_id))
    evidence={"target_layer":int(target_layer),"target_slot":int(target_slot),
              "donor_layer":int(donor_layer),"donor_expert":int(donor_id),
              "router_mask_jaccard":jaccard,"routed_rows":int(len(active)),
              "alignment":fitted.report,"claim_scope":"functional_compatibility_only"}
    key=f"{target_layer}_{target_slot}"
    return {f"g{key}":fitted.gate,f"u{key}":fitted.up,f"d{key}":fitted.down},evidence

def save_patch_archive(path,patches,evidence):
    import json
    output=Path(path); output.parent.mkdir(parents=True,exist_ok=True)
    tmp=output.with_name(output.name+".tmp.npz")
    meta=json.dumps({"version":1,"evidence":evidence},separators=(",",":"))
    np.savez_compressed(tmp,meta=np.asarray(meta),**patches); tmp.replace(output)
