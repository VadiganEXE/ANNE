"""Fail-closed target/donor layer pairing. Legacy e_out is ignored."""
import json
from pathlib import Path
from anne.layer_selection import select_compatible_pairs
from anne.capture_manifest import compatibility_fingerprint

ROOT=Path(__file__).resolve().parent.parent
DUMP=ROOT/"state/layer_compat.json"
OUT=ROOT/"state/transplant_pairs.json"

def main():
    results=json.loads(DUMP.read_text())
    if len(results)!=960: raise SystemExit(f"need 960 layer pairs, found {len(results)}")
    manifests=[]
    for side in ("target","donor"):
        p=ROOT/f"state/capture/{side}/capture_manifest.json"
        if not p.is_file(): raise SystemExit(f"missing capture manifest: {p}")
        manifests.append(json.loads(p.read_text()))
    if any(not m.get("model_identity") for m in manifests):
        raise SystemExit("capture manifests are outdated; recapture both models")
    shared = ("capture_schema_version", "token_fingerprint", "sequence_count",
              "token_count", "sample_seed", "sample_count", "sample_index_seed")
    if any(manifests[0].get(k) != manifests[1].get(k) for k in shared):
        raise SystemExit("target/donor capture manifests are not paired")
    fingerprint = compatibility_fingerprint(manifests[0], manifests[1], 6144, 2048, 1e-4)
    fp=ROOT/"state/layer_compat.fingerprint"
    if not fp.is_file() or fp.read_text().strip()!=fingerprint:
        raise SystemExit("layer matrix is stale; rerun scripts/c1_compat_matrix.py")
    accepted,rejected=select_compatible_pairs(results,max_input_error=.25)
    OUT.write_text(json.dumps({"version":2,"accepted":accepted,"rejected":rejected,
                               "selection_metric":"heldout_target_to_donor_input_error"},indent=2))
    print(f"accepted {len(accepted)}/24 layers; rejected {len(rejected)}")
    for t,r in sorted(rejected.items(),key=lambda x:int(x[0])):
        best=r["best_alternatives"][0]
        print(f"target L{t}: rejected; best donor L{best['donor_layer']} e_in={best['e_in']:.4f}")
    if not accepted: print("No compatible layer pair. No transplant is approved.")

if __name__=="__main__": main()
