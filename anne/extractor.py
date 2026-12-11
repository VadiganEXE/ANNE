"""
Expert extraction engine.
Preserve every expert that activates at least once.
Stream from disk, never load full model.
"""
from __future__ import annotations
import json
import hashlib
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Iterator
from anne.config import cfg, EXPERTS_DIR

@dataclass
class ExpertMeta:
    anne_id: str
    source_model: str
    layer: int
    expert_idx: int
    gate_shape: tuple
    up_shape: tuple
    down_shape: tuple
    activation_freq: float = 0.0
    selection_count: int = 0
    avg_routing_weight: float = 0.0
    capability_tags: List[str] = None
    checksum: str = ""

    def __post_init__(self):
        if self.capability_tags is None:
            self.capability_tags = []

class ExpertLibrary:
    def __init__(self, root: Path = EXPERTS_DIR):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest_path = root / "manifest.json"
        self.experts: Dict[str, ExpertMeta] = {}
        self._load()

    def _load(self):
        if self.manifest_path.exists():
            data = json.loads(self.manifest_path.read_text())
            for e in data.get("experts", []):
                meta = ExpertMeta(**e)
                self.experts[meta.anne_id] = meta

    def save(self):
        payload = {
            "version": 1,
            "count": len(self.experts),
            "experts": [asdict(e) for e in self.experts.values()]
        }
        self.manifest_path.write_text(json.dumps(payload, indent=2))

    def add(self, meta: ExpertMeta):
        self.experts[meta.anne_id] = meta
        self.save()

    def select_percent(self, pct: int, key: str = "activation_freq") -> List[ExpertMeta]:
        """Return top pct% of experts ranked by key."""
        ranked = sorted(self.experts.values(), key=lambda e: getattr(e, key, 0), reverse=True)
        n = max(1, int(len(ranked) * pct / 100))
        return ranked[:n]


def stream_extract_placeholder(donor_path: str, datasets: list) -> Iterator[str]:
    """Placeholder generator that yields status messages.
    Real implementation will open safetensors shards one at a time,
    run router profiling on calibration data, and write every activated
    expert into the ExpertLibrary.
    """
    yield "Opening donor (streaming)…"
    yield "Scanning layers…"
    yield "Profiling routers on calibration set…"
    yield "Extracting activated experts (preserve 100%)…"
    yield "Writing expert library + manifest…"
    yield "Done (placeholder)."
