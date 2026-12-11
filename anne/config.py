"""Global configuration, resource limits and persisted settings for ANNE."""
from __future__ import annotations

import json
import os
import psutil
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
STATE_DIR = ROOT / "state"
EXPERTS_DIR = ROOT / "experts"
OUTPUT_DIR = ROOT / "output"
LOGS_DIR = ROOT / "logs"
BASEMODELS_DIR = ROOT / "basemodels"
DATASETS_DIR = ROOT / "datasets"
SETTINGS_PATH = STATE_DIR / "settings.json"

for d in (STATE_DIR, EXPERTS_DIR, LOGS_DIR, BASEMODELS_DIR, DATASETS_DIR):
    d.mkdir(parents=True, exist_ok=True)


@dataclass
class ResourceLimits:
    """Configurable memory / disk budgets."""
    ram_budget_gb: float = 8.0
    vram_budget_gb: float = 4.0
    tensor_chunk_mb: int = 256
    keep_shards_on_disk: bool = True
    max_parallel_experts: int = 4

    @staticmethod
    def suggested() -> "ResourceLimits":
        """Sensible defaults for the machine ANNE is running on."""
        ram_total = psutil.virtual_memory().total / 1e9
        return ResourceLimits(
            ram_budget_gb=round(ram_total * 0.75, 1),
            vram_budget_gb=4.0,
        )


@dataclass
class ANNEConfig:
    mode: str = "normal"            # "low_ram" | "normal"
    limits: ResourceLimits = field(default_factory=ResourceLimits.suggested)
    hf_token: Optional[str] = None
    base_model_path: Optional[str] = None
    donor_repo: Optional[str] = None
    donor_stream: bool = True       # Normal Mode: stream only huge donors (>= ~20 GB)
    calibration_datasets: list = field(default_factory=lambda: ["gsm8k", "humaneval", "arc"])
    extraction_manifest: Path = field(default_factory=lambda: EXPERTS_DIR / "manifest.json")
    seed: int = 42

    # ---- settings persistence (remember the user's preferred mode) ----
    def save(self) -> None:
        payload = {
            "mode": self.mode,
            "limits": asdict(self.limits),
            "base_model_path": self.base_model_path,
            "donor_repo": self.donor_repo,
            "calibration_datasets": self.calibration_datasets,
            "seed": self.seed,
        }
        SETTINGS_PATH.write_text(json.dumps(payload, indent=2))

    def load(self) -> None:
        if SETTINGS_PATH.exists():
            try:
                data = json.loads(SETTINGS_PATH.read_text())
                self.mode = data.get("mode", self.mode)
                lim = data.get("limits")
                if isinstance(lim, dict):
                    self.limits = ResourceLimits(**{k: v for k, v in lim.items()
                                                    if k in ResourceLimits.__dataclass_fields__})
                self.base_model_path = data.get("base_model_path", self.base_model_path)
                self.donor_repo = data.get("donor_repo", self.donor_repo)
                self.calibration_datasets = data.get("calibration_datasets", self.calibration_datasets)
            except (json.JSONDecodeError, TypeError):
                pass

    def load_token(self) -> None:
        token_file = ROOT / "Hf.txt"
        if token_file.exists():
            self.hf_token = token_file.read_text().strip()
        elif os.environ.get("HF_TOKEN"):
            self.hf_token = os.environ["HF_TOKEN"]

    def describe_mode(self) -> str:
        if self.mode == "low_ram":
            return ("Low-RAM / Storage Mode: tensors are streamed from disk or HTTP "
                    "ranges, strict RAM/VRAM budgets, resumable operations.")
        return ("Normal User Mode: models are downloaded locally when practical, "
                "streaming is reserved for very large donors, more caching is allowed.")


cfg = ANNEConfig()
cfg.load()
cfg.load_token()
