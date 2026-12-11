"""Global configuration and resource limits for ANNE."""
from __future__ import annotations
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
EXPERTS_DIR = ROOT / "experts"
OUTPUT_DIR = ROOT / "output"
LOGS_DIR = ROOT / "logs"
BASEMODELS_DIR = ROOT / "basemodels"
DATASETS_DIR = ROOT / "datasets"

for d in (EXPERTS_DIR, OUTPUT_DIR, LOGS_DIR, BASEMODELS_DIR, DATASETS_DIR):
    d.mkdir(parents=True, exist_ok=True)

@dataclass
class ResourceLimits:
    """Configurable memory / disk budgets (Low-RAM mode)."""
    ram_budget_gb: float = 8.0          # hard cap
    vram_budget_gb: float = 4.0
    tensor_chunk_mb: int = 256
    keep_shards_on_disk: bool = True
    max_parallel_experts: int = 4

@dataclass
class ANNEConfig:
    mode: str = "low_ram"               # "low_ram" | "normal"
    limits: ResourceLimits = field(default_factory=ResourceLimits)
    hf_token: Optional[str] = None
    base_model_path: Optional[str] = None
    donor_repo: Optional[str] = None
    calibration_datasets: list = field(default_factory=list)
    extraction_manifest: Path = field(default_factory=lambda: EXPERTS_DIR / "manifest.json")
    seed: int = 42

    def load_token(self) -> None:
        token_file = ROOT / "Hf.txt"
        if token_file.exists():
            self.hf_token = token_file.read_text().strip()
        elif os.environ.get("HF_TOKEN"):
            self.hf_token = os.environ["HF_TOKEN"]

cfg = ANNEConfig()
cfg.load_token()
