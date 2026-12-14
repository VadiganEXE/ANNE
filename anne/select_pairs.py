"""Fail-closed target/donor layer pairing. Legacy e_out is ignored."""
import json
from pathlib import Path
from anne.layer_selection import select_compatible_pairs

ROOT=Path(__file__).resolve().parent.parent
DUMP=ROOT/"state/layer_compat.json"
OUT=ROOT/"state/transplant_pairs.json"

def main():
    results=json.loads(DUMP.read_text())
    if len(results)!=960: raise SystemExit(f"need 960 layer pairs, found {len(results)}")
    accepted,rejected=select_compatible_pairs(results,max_input_error=.25)
    OUT.write_text(json.dumps({"version":2,"accepted":accepted,"rejected":rejected,
                               "selection_metric":"heldout_target_to_donor_input_error"},indent=2))
    print(f"accepted {len(accepted)}/24 layers; rejected {len(rejected)}")
    for t,r in sorted(rejected.items(),key=lambda x:int(x[0])):
        best=r["best_alternatives"][0]
        print(f"target L{t}: rejected; best donor L{best['donor_layer']} e_in={best['e_in']:.4f}")
    if not accepted: print("No compatible layer pair. No transplant is approved.")

if __name__=="__main__": main()
