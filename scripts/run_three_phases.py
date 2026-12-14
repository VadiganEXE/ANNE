#!/usr/bin/env python3
"""Run ANNE's three gated MoE transplant phases in dependency order.

This is an orchestration entry point, not a bypass around evidence gates.
Any failed stage stops the run and prevents later checkpoint publication.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_stage(label: str, args: list[str]) -> None:
    print(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] {label}", flush=True)
    print("$ " + " ".join(args), flush=True)
    subprocess.run(args, cwd=ROOT, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-capture", action="store_true",
                        help="reuse existing captures; identity/fingerprint gates still run")
    parser.add_argument("--slots-per-layer", type=int, default=1)
    parser.add_argument("--max-input-error", type=float, default=0.25)
    parser.add_argument("--max-output-error", type=float, default=0.35)
    parser.add_argument("--max-nll-regression", type=float, default=0.01)
    parser.add_argument("--sequences", type=int, default=48)
    args = parser.parse_args()
    if args.slots_per_layer < 1:
        parser.error("--slots-per-layer must be positive")

    py = sys.executable
    try:
        # Phase 1: paired profiling and conservative candidate selection.
        if not args.skip_capture:
            run_stage("Phase 1a — capture target activations",
                      [py, "scripts/c1_capture.py", "target"])
            run_stage("Phase 1b — capture donor activations",
                      [py, "scripts/c1_capture.py", "donor"])
        run_stage("Phase 1c — measure all target/donor layer pairs",
                  [py, "scripts/c1_compat_matrix.py"])
        run_stage("Phase 1d — select only compatible layer pairs",
                  [py, "scripts/select_pairs.py"])
        run_stage("Phase 1e — rank conservative target slots",
                  [py, "scripts/ablation.py"])

        # Phase 2: compression frontier + folded Ridge/Procrustes alignment.
        run_stage("Phase 2 — build adaptive-width aligned expert patches",
                  [py, "scripts/c1_build_patches.py",
                   "--slots-per-layer", str(args.slots_per_layer),
                   "--max-input-error", str(args.max_input_error),
                   "--max-output-error", str(args.max_output_error)])

        # Phase 3: fixed-layout atomic graft + same-runner verification.
        run_stage("Phase 3a — write a new checkpoint atomically",
                  [py, "scripts/c1_write_checkpoint.py"])
        run_stage("Phase 3b — verify base/candidate NLL",
                  [py, "scripts/c1_verify_checkpoint.py",
                   "--max-nll-regression", str(args.max_nll_regression),
                   "--sequences", str(args.sequences)])
    except subprocess.CalledProcessError as exc:
        print(f"STOPPED: stage exited with code {exc.returncode}; "
              "no later stage was run.", file=sys.stderr)
        return int(exc.returncode or 1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
