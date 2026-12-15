#!/usr/bin/env python3
"""Build behavior-preserving expert candidates from measured activation pairs.

The raw activation matrix is a diagnostic layer-ranking heuristic, not proof
that a donor expert function is incompatible. Expert patching still has its
own held-out functional checks and remains fail-closed.
"""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from anne.config import cfg
from anne.donor import DonorStreamer
from anne.functional_alignment import AlignmentConfig,AlignmentRejected
from anne.transplant import build_layer_slot_patch,save_patch_archive
from anne.capture_manifest import compatibility_fingerprint

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--base",default=cfg.base_model_path or str(ROOT/"basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated"))
    ap.add_argument("--donor-repo",default=cfg.donor_repo or "nokeepai/Qwen4-35B-A3B-Unbound")
    ap.add_argument("--slots-per-layer",type=int,required=True)
    ap.add_argument("--max-input-error",type=float,default=.25,help="deprecated; raw activation error is diagnostic only")
    ap.add_argument("--max-output-error",type=float,default=.35)
    ap.add_argument("--output",default=str(ROOT/"state/aligned_patches.npz"))
    a=ap.parse_args()
    if a.slots_per_layer<1: ap.error("--slots-per-layer must be positive")
    manifests=[]
    for side in ("target","donor"):
        p=ROOT/f"state/capture/{side}/capture_manifest.json"
        if not p.is_file(): raise SystemExit(f"missing {p}; recapture both models")
        manifests.append(json.loads(p.read_text()))
    if manifests[0].get("token_fingerprint")!=manifests[1].get("token_fingerprint"):
        raise SystemExit("target/donor token fingerprints differ")
    if manifests[0].get("sample_seed")!=manifests[1].get("sample_seed"):
        raise SystemExit("target/donor sample seeds differ")
    if not manifests[0].get("model_identity") or not manifests[1].get("model_identity"):
        raise SystemExit("capture manifests are outdated; rerun scripts/c1_capture.py for both models")
    base_file=Path(a.base)/"model.safetensors"
    if not base_file.is_file(): raise SystemExit(f"target checkpoint missing: {base_file}")
    base_stat=base_file.stat()
    target_identity=f"{base_file.resolve()}:{base_stat.st_size}:{base_stat.st_mtime_ns}"
    donor_index=ROOT/"donor_index.json"
    donor_stat=donor_index.stat()
    donor_identity=f"{a.donor_repo}:{donor_stat.st_size}:{donor_stat.st_mtime_ns}"
    if target_identity!=manifests[0]["model_identity"]:
        raise SystemExit("selected target checkpoint differs from the checkpoint used for activation capture")
    if donor_identity!=manifests[1]["model_identity"]:
        raise SystemExit("selected donor/index differs from the donor used for activation capture")
    shared = ("capture_schema_version", "token_fingerprint", "sequence_count",
              "token_count", "sample_seed", "sample_count", "sample_index_seed")
    if any(manifests[0].get(k) != manifests[1].get(k) for k in shared):
        raise SystemExit("target/donor capture manifests are not paired")
    fingerprint = compatibility_fingerprint(manifests[0], manifests[1], 6144, 2048, 1e-4)
    fp_path=ROOT/"state/layer_compat.fingerprint"
    if not fp_path.is_file() or fp_path.read_text().strip()!=fingerprint:
        raise SystemExit("layer compatibility matrix is stale; rerun scripts/c1_compat_matrix.py")
    pair_file = ROOT / "state/transplant_pairs.json"
    if not pair_file.is_file():
        raise SystemExit("missing state/transplant_pairs.json; run scripts/select_pairs.py")
    pair_data = json.loads(pair_file.read_text())
    if (pair_data.get("version") != 3
            or pair_data.get("compatibility_proven") is not False
            or pair_data.get("fingerprint") != fingerprint):
        raise SystemExit("layer-pair file is stale or uses the old compatibility gate; rerun scripts/select_pairs.py")
    candidates = pair_data.get("candidate_pairs", {})
    if len(candidates) != 24:
        raise SystemExit(f"expected 24 ranked target-layer candidates, found {len(candidates)}")
    slots=json.loads((ROOT/"state/ablation_slots.json").read_text())
    cfg.load_token()
    if not cfg.hf_token: raise SystemExit("HF token missing; set HF_TOKEN or create Hf.txt")
    stream=DonorStreamer(a.donor_repo,ROOT/"donor_index.json",token=cfg.hf_token,
                         cache_dir=ROOT/"state/donor_hdrs")
    for shard in stream.shards: stream.shard_header(shard)
    from anne_np.runner import Runner
    runner=Runner(a.base)
    acfg=AlignmentConfig(max_output_error=a.max_output_error)
    patches,evidence,used={ },[],set()
    for t,pair in sorted(candidates.items(),key=lambda kv:int(kv[0])):
        layer_candidates = pair.get("alternatives") or [
            {"donor_layer": pair["donor_layer"], "diagnostic_error": pair["diagnostic_error"]}
        ]
        for slot in slots[str(t)]["slots"][:a.slots_per_layer]:
            accepted = False
            failures = []
            for layer_candidate in layer_candidates:
                donor_layer = int(layer_candidate["donor_layer"])
                try:
                    built,ev=build_layer_slot_patch(
                        target_layer=int(t),target_slot=int(slot),donor_layer=donor_layer,
                        target_capture_dir=ROOT/"state/capture/target",
                        donor_capture_dir=ROOT/"state/capture/donor",target_runner=runner,
                        donor_streamer=stream,config=acfg,used_donor_experts=used)
                    if set(patches)&set(built): raise RuntimeError("duplicate target expert patch")
                    ev["target_model_identity"]=target_identity
                    ev["donor_model_identity"]=donor_identity
                    ev["layer_diagnostic_rank"]=layer_candidate
                    patches.update(built); evidence.append(ev)
                    print(f"accepted L{t}/E{slot} <- L{donor_layer}/E{ev['donor_expert']} "
                          f"(activation diagnostic={layer_candidate['diagnostic_error']:.4f}, "
                          f"function output error={ev['alignment']['expert_output_error_heldout']:.4f})")
                    accepted = True
                    break
                except AlignmentRejected as exc:
                    failures.append(f"L{donor_layer}: {exc}")
            if not accepted:
                print(f"rejected L{t}/E{slot}: " + " | ".join(failures))
    if not patches: raise SystemExit("all candidates rejected; no archive written")
    save_patch_archive(a.output,patches,evidence)
    print(f"saved {len(evidence)} expert patches to {a.output}")

if __name__=="__main__": main()
