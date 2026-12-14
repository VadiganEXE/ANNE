#!/usr/bin/env python3
"""Rank conservative target expert slots (leave-one-out proxy)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from anne.ablation import main
if __name__ == "__main__":
    main()
