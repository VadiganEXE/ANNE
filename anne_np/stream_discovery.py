"""Dataset-driven streaming expert discovery for the Qwen4 donor.

Only HTTP byte ranges are fetched. Calibration sequences execute through the
architecture-specific donor runner; only provisionally selected expert slices
are persisted, as exact source-dtype bytes.
"""
from __future__ import annotations
import argparse, hashlib, json, os, random, time
from pathlib import Path
import numpy as np
from anne.donor import DonorStreamer
from anne_np.donor_runner import DonorModel, PleRowFetcher

ROOT = Path(__file__).resolve().parent.parent
TOKENIZER = ROOT / "basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated/tokenizer.json"
DATASETS = ROOT / "datasets"
OUT = ROOT / "experts/streamed_candidates"
LAYERS, EXPERTS = 40, 256

def load_sequences(tokenizer_path, dataset_dir, names, per_dataset, max_tokens, seed):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer_path))
    rng = random.Random(seed)
    seqs = []
    for name in names:
        path = Path(dataset_dir) / f"{name}.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(line).get("text", "") for line in path.read_text(encoding="utf-8").splitlines()]
        rows = [x for x in rows if isinstance(x, str) and x.strip()]
        rng.shuffle(rows)
        for text in rows[:per_dataset]:
            ids = tok.encode(text, add_special_tokens=False).ids[:max_tokens]
            if len(ids) >= 8:
                seqs.append((name, np.asarray(ids, dtype=np.int64)))
    if not seqs:
        raise RuntimeError("No calibration sequences found; build datasets/*.jsonl first")
    rng.shuffle(seqs)
    return seqs

def select_candidates(counts, weights, contribution, by_dataset, keep_per_layer):
    """Union globally useful and domain-specific active experts.

    Router frequency is one signal, never the sole criterion. Per-domain
    coverage is retained so rare specialists are not crowded out globally.
    """
    if keep_per_layer <= 0:
        raise ValueError("keep_per_layer must be positive")
    active = np.flatnonzero(counts > 0)
    if len(active) <= keep_per_layer:
        return active.tolist()

    # Reserve half the budget for globally strong experts, then distribute
    # the remainder across domain-specific rankings. This preserves specialist
    # coverage without allowing the candidate library to exceed its disk cap.
    selected = set(np.argsort(-contribution)[:max(1, keep_per_layer // 2)].tolist())
    selected.update(np.argsort(-weights)[:max(1, keep_per_layer // 4)].tolist())
    selected.update(np.argsort(-counts)[:max(1, keep_per_layer // 8)].tolist())
    domains = list(by_dataset.values())
    quota = max(1, (keep_per_layer - len(selected)) // max(1, len(domains)))
    for values in domains:
        selected.update(np.argsort(-values["contribution_l2_sum"])[:quota].tolist())
    selected = [int(e) for e in selected if counts[e] > 0]
    if len(selected) > keep_per_layer:
        # Prefer experts with a strong global score or a high rank in any
        # domain; the tie-breaker is total activation count.
        global_order = np.argsort(-contribution)
        global_rank = np.empty(len(weights), dtype=np.int64)
        global_rank[global_order] = np.arange(len(weights))
        domain_rank = np.full(len(weights), len(weights), dtype=np.int64)
        for values in domains:
            order = np.argsort(-values["contribution_l2_sum"])
            ranks = np.empty(len(weights), dtype=np.int64)
            ranks[order] = np.arange(len(weights))
            domain_rank = np.minimum(domain_rank, ranks)
        selected.sort(key=lambda e: (min(global_rank[e], domain_rank[e]), -counts[e]))
        selected = selected[:keep_per_layer]
    return sorted(selected)


def save_candidate(streamer, layer, expert, out_dir, stats, dataset_hits):
    prefix = f"model.language_model.layers.{layer}.mlp.experts."
    gu_name, dn_name = prefix+"gate_up_proj", prefix+"down_proj"
    gm, dm = streamer.tensor_meta(gu_name), streamer.tensor_meta(dn_name)
    if gm["dtype"] != dm["dtype"]:
        raise ValueError(f"L{layer} E{expert}: expert tensor dtype mismatch")
    gu = streamer.tensor_slice_bytes(gu_name, expert)
    dn = streamer.tensor_slice_bytes(dn_name, expert)
    dest = Path(out_dir)/f"layer_{layer:02d}"/f"expert_{expert:03d}"
    dest.mkdir(parents=True, exist_ok=True)
    tmp, final = dest/"weights.tmp", dest/"weights.bin"
    with tmp.open("wb") as f:
        f.write(gu); f.write(dn); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, final)
    meta = {
        "format":"anne-expert-raw-v1", "source_repo":streamer.repo_id,
        "layer":layer, "expert":expert, "dtype":gm["dtype"],
        "gate_up_shape":gm["shape"][1:], "down_shape":dm["shape"][1:],
        "gate_up_bytes":len(gu), "down_bytes":len(dn),
        "gate_up_sha256":hashlib.sha256(gu).hexdigest(),
        "down_sha256":hashlib.sha256(dn).hexdigest(),
        "weights_sha256":hashlib.sha256(final.read_bytes()).hexdigest(),
        "selection_count":int(stats["selection_count"][expert]),
        "routing_weight_sum":float(stats["routing_weight_sum"][expert]),
        "weighted_output_contribution_l2":float(stats["contribution_l2_sum"][expert]),
        "dataset_hits":dataset_hits,
        "selection_basis":"weighted expert output contribution + routing weight + activation frequency + per-domain coverage",
        "status":"provisional; requires alignment and held-out validation",
    }
    mt=dest/"metadata.tmp"; mt.write_text(json.dumps(meta,indent=2)); os.replace(mt,dest/"metadata.json")
    return meta

def run_stream_discovery(repo_id, index_path, token=None, tokenizer_path=TOKENIZER,
                         dataset_dir=DATASETS, output_dir=OUT,
                         datasets=("gsm8k","humaneval","arc","wikitext"),
                         samples_per_dataset=8, max_tokens=256, keep_per_layer=32,
                         seed=1337, on_progress=None, is_cancelled=None):
    emit=on_progress or (lambda *_:None)
    cancelled=is_cancelled or (lambda:False)
    seqs=load_sequences(tokenizer_path,dataset_dir,datasets,samples_per_dataset,max_tokens,seed)
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    s=DonorStreamer(repo_id,index_path,token=token,cache_dir=out/"headers")
    model=DonorModel(s)
    ple=PleRowFetcher(s,model.ple_mult,model.ple_hs,model.ple_ho,n_threads=16)
    stats=[{"selection_count":np.zeros(EXPERTS,np.int64),
            "routing_weight_sum":np.zeros(EXPERTS,np.float64),
            "contribution_l2_sum":np.zeros(EXPERTS,np.float64),
            "by_dataset":{}} for _ in range(LAYERS)]
    emit("start",{"sequences":len(seqs),"datasets":sorted({n for n,_ in seqs}),
                  "layers":LAYERS,"experts_per_layer":EXPERTS,
                  "donor_gb":round(s.total_bytes/1e9,2),
                  "policy":"HTTP byte ranges; no complete shard/model download"})
    t0=time.time()
    for i,(domain,ids) in enumerate(seqs,1):
        if cancelled():
            emit("cancelled",{"completed_sequences":i-1}); return None
        rows=ple.needed_rows([ids]); ple_rows=ple.fetch(rows)
        captures=[{"selection_count":np.zeros(EXPERTS,np.int64),
                   "routing_weight_sum":np.zeros(EXPERTS,np.float64),
                   "contribution_l2_sum":np.zeros(EXPERTS,np.float64)} for _ in range(LAYERS)]
        model.forward([ids],ple_rows,capture_per_layer=captures)
        for layer,cap in enumerate(captures):
            st=stats[layer]
            st["selection_count"]+=cap["selection_count"]
            st["routing_weight_sum"]+=cap["routing_weight_sum"]
            st["contribution_l2_sum"]+=cap["contribution_l2_sum"]
            ds=st["by_dataset"].setdefault(domain,{"selection_count":np.zeros(EXPERTS,np.int64),
                                                    "routing_weight_sum":np.zeros(EXPERTS,np.float64),
                                                    "contribution_l2_sum":np.zeros(EXPERTS,np.float64)})
            ds["selection_count"]+=cap["selection_count"]
            ds["routing_weight_sum"]+=cap["routing_weight_sum"]
            ds["contribution_l2_sum"]+=cap["contribution_l2_sum"]
        emit("sequence",{"done":i,"total":len(seqs),"domain":domain,"tokens":len(ids),
                         "seconds":round(time.time()-t0,1),
                         "streamed_gb":round(s.bytes_read/1e9,3),"requests":s.requests_made})
        del ple_rows,rows,captures
    manifest={"format":"anne-stream-discovery-v1","source_repo":repo_id,
              "calibration":{"datasets":sorted({n for n,_ in seqs}),"sequences":len(seqs),
                             "max_tokens":max_tokens,"seed":seed},
              "streaming":{"repo_bytes":s.total_bytes,"bytes_read":s.bytes_read,
                           "requests":s.requests_made,"mode":"HTTP range reads"},
              "layers":{},"candidates":[]}
    for layer,st in enumerate(stats):
        counts,weights=st["selection_count"],st["routing_weight_sum"]
        contribution=st["contribution_l2_sum"]
        selected=select_candidates(counts,weights,contribution,st["by_dataset"],keep_per_layer)
        manifest["layers"][str(layer)]={"selected_count":len(selected),
            "selection_count":counts.tolist(),"routing_weight_sum":weights.tolist(),
            "contribution_l2_sum":contribution.tolist(),
            "datasets":{name:{"selection_count":v["selection_count"].tolist(),
                              "routing_weight_sum":v["routing_weight_sum"].tolist(),
                              "contribution_l2_sum":v["contribution_l2_sum"].tolist()}
                        for name,v in st["by_dataset"].items()}}
        for expert in selected:
            if cancelled():
                emit("cancelled",{"phase":"extract","layer":layer}); return None
            rec=save_candidate(s,layer,expert,out,st,
                sorted(name for name,v in st["by_dataset"].items() if v["selection_count"][expert]>0))
            manifest["candidates"].append(rec)
        emit("layer_candidates",{"layer":layer,"selected":len(selected),
                                 "active":int(np.count_nonzero(counts))})
    manifest["elapsed_seconds"]=round(time.time()-t0,2)
    tmp=out/"discovery_manifest.tmp"; tmp.write_text(json.dumps(manifest,indent=2))
    os.replace(tmp,out/"discovery_manifest.json")
    emit("done",{"candidate_count":len(manifest["candidates"]),
                 "elapsed_seconds":manifest["elapsed_seconds"],
                 "streamed_gb":round(s.bytes_read/1e9,3),
                 "manifest":str(out/"discovery_manifest.json")})
    return manifest

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--repo",required=True); p.add_argument("--index",required=True)
    p.add_argument("--token",default=os.environ.get("HF_TOKEN"))
    p.add_argument("--tokenizer",type=Path,default=TOKENIZER)
    p.add_argument("--datasets-dir",type=Path,default=DATASETS)
    p.add_argument("--output",type=Path,default=OUT)
    p.add_argument("--samples-per-dataset",type=int,default=8)
    p.add_argument("--max-tokens",type=int,default=256)
    p.add_argument("--keep-per-layer",type=int,default=32)
    a=p.parse_args()
    run_stream_discovery(a.repo,a.index,a.token,a.tokenizer,a.datasets_dir,a.output,
        samples_per_dataset=a.samples_per_dataset,max_tokens=a.max_tokens,
        keep_per_layer=a.keep_per_layer,
        on_progress=lambda k,v:print(k,json.dumps(v),flush=True))
if __name__=="__main__": main()
