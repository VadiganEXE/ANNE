"""Fail-closed target/donor layer pairing. Legacy e_out is ignored."""
import json
from pathlib import Path
from anne.layer_selection import rank_candidate_pairs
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
    candidates = rank_candidate_pairs(results)
    OUT.write_text(json.dumps({
        "version": 3,
        "candidate_pairs": candidates,
        "selection_metric": "diagnostic_raw_activation_error_only",
        "compatibility_proven": False,
        "fingerprint": fingerprint,
    }, indent=2))
    print(f"ranked donor-layer candidates for {len(candidates)}/24 target layers")
    for t, pair in sorted(candidates.items(), key=lambda item: int(item[0])):
        print(f"target L{t}: first candidate donor L{pair['donor_layer']} "
              f"(diagnostic error={pair['diagnostic_error']:.4f}; not a compatibility verdict)")

if __name__=="__main__": main()
