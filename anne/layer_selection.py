"""Evidence-gated target/donor layer pairing."""
from __future__ import annotations
from typing import Any

def select_compatible_pairs(results: dict[str, dict[str, Any]], target_layers=24,
                            donor_layers=40, max_input_error=0.25):
    if not 0.0 < max_input_error < 10.0:
        raise ValueError("max_input_error must be in (0, 10)")
    accepted, rejected = {}, {}
    for target in range(target_layers):
        row = []
        for donor in range(donor_layers):
            key = f"{target},{donor}"
            if key not in results:
                raise ValueError(f"compatibility matrix missing {key}")
            error = float(results[key]["e_in"])
            if not 0.0 <= error < float("inf"):
                raise ValueError(f"invalid e_in for {key}: {error}")
            row.append((error, donor))
        error, donor = min(row)
        rec = {"target_layer": target, "donor_layer": donor, "e_in": error,
               "threshold": max_input_error, "compatible": error <= max_input_error,
               "best_alternatives": [{"donor_layer": d, "e_in": e}
                                     for e, d in sorted(row)[:3]]}
        (accepted if rec["compatible"] else rejected)[str(target)] = rec
    return accepted, rejected
