#!/usr/bin/env python3
"""
ANNE — Autonomous Neural Network Extraction
Launch the step-by-step GUI wizard.
"""
from __future__ import annotations
import sys
from pathlib import Path

# Ensure package is importable
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

def main():
    try:
        from gui.wizard import main as gui_main
        gui_main()
    except Exception as e:
        print("Failed to start GUI:", e)
        print("Falling back to CLI status…")
        from anne.config import cfg
        print(f"Mode: {cfg.mode}")
        print(f"Token loaded: {bool(cfg.hf_token)}")
        print("Run with a display to use the full wizard.")

if __name__ == "__main__":
    main()
