#!/usr/bin/env python3
"""
ANNE — Autonomous Neural Network Extraction
Launch the step-by-step dark-mode GUI wizard.

  python main.py            # interactive
  python main.py --demo     # scripted end-to-end walkthrough (for recording)
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def main():
    demo = "--demo" in sys.argv
    try:
        from gui.wizard import main as gui_main
        gui_main(demo=demo)
    except Exception as e:
        print("Failed to start GUI:", e)
        print("Falling back to CLI status…")
        from anne.config import cfg
        print(f"Mode: {cfg.mode}")
        print(f"Token loaded: {bool(cfg.hf_token)}")
        print("Run with a display (or Xvfb) to use the full wizard.")
        raise


if __name__ == "__main__":
    main()
