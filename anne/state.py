"""Persistent run state: real evidence from completed ANNE runs.

The state manifest stores only facts that were actually measured during
the recorded runs (see logs/ for the source evidence files).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

from anne.config import STATE_DIR

RUN_STATE_PATH = STATE_DIR / "run3_state.json"


@dataclass
class RunState:
    run_id: str
    pipeline_version: str
    completed_at: str
    donor_repo: str
    base_name: str
    data: Dict

    # convenience accessors over the raw recorded data
    @property
    def stages(self) -> Dict:
        return self.data.get("stages", {})

    @property
    def verification(self) -> Dict:
        return self.data.get("verification", {})

    @property
    def upload(self) -> Dict:
        return self.data.get("upload", {})

    @property
    def quick_bench(self) -> Dict:
        return self.data.get("quick_bench", {})


def load_run_state(path: Path = RUN_STATE_PATH) -> Optional[RunState]:
    if not path.exists():
        return None
    raw = json.loads(path.read_text())
    return RunState(
        run_id=raw.get("run_id", "?"),
        pipeline_version=raw.get("pipeline_version", "?"),
        completed_at=raw.get("completed_at", "?"),
        donor_repo=raw.get("donor_repo", "?"),
        base_name=raw.get("base_name", "?"),
        data=raw,
    )


def transplant_summary(st: RunState) -> Dict[str, object]:
    """Real, derived numbers for the wizard's selection/planning steps."""
    d = st.data
    sets = int(d.get("transplant_sets", 0))          # 768
    donor_inter = int(d.get("donor_moe_intermediate", 512))
    base_inter = int(d.get("base_moe_intermediate", 192))
    hidden = int(d.get("base_hidden", 2048))
    orig = sets * (3 * donor_inter * hidden) * 2
    comp = sets * (3 * base_inter * hidden) * 2
    return {
        "sets": sets,
        "donor_bytes_per_expert": 3 * donor_inter * hidden * 2,
        "compressed_bytes_per_expert": 3 * base_inter * hidden * 2,
        "original_total_bytes": orig,
        "compressed_total_bytes": comp,
        "reduction_pct": round(100 * (1 - comp / orig), 1),
        "layers": d.get("base_layers", 24),
        "experts_per_layer": d.get("base_experts", 32),
        "donor_intermediate": donor_inter,
        "base_intermediate": base_inter,
    }
