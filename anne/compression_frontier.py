"""Adaptive effective-width search for fixed-layout MoE expert grafts.

The target checkpoint has a fixed expert intermediate width. This module
searches smaller *effective* widths, evaluates each on held-out rows, and
pads the selected patch with zero channels so its physical tensor shapes
remain compatible with the target checkpoint. No runtime adapter is added.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Iterable

import numpy as np

from anne.functional_alignment import (
    AlignmentConfig,
    AlignmentRejected,
    ExpertPatch,
    build_expert_patch,
)


def build_expert_patch_frontier(
    target_inputs: np.ndarray,
    donor_inputs: np.ndarray,
    target_outputs: np.ndarray,
    donor_gate: np.ndarray,
    donor_up: np.ndarray,
    donor_down: np.ndarray,
    config: AlignmentConfig = AlignmentConfig(),
    widths: Iterable[int] | None = None,
) -> ExpertPatch:
    """Return the narrowest held-out-passing patch, padded to target width.

    Candidate widths are tested in ascending order. The first width passing
    both input-space and expert-output error gates is selected. The returned
    gate/up/down arrays retain the target physical intermediate width:
    inactive padded channels are exactly zero.

    This keeps parameter count and stock inference tensor layouts unchanged,
    while making effective channel use measurable rather than assuming all
    192 target channels are necessary.
    """
    gate = np.asarray(donor_gate)
    up = np.asarray(donor_up)
    down = np.asarray(donor_down)
    if gate.ndim != 2 or up.shape != gate.shape:
        raise ValueError("donor gate/up must be equal rank-2 matrices")
    if down.shape != (gate.shape[1], gate.shape[0]):
        raise ValueError("donor down shape must be (hidden, donor_width)")
    target_width = int(config.keep_channels)
    if target_width < 1 or target_width > gate.shape[0]:
        raise ValueError("config.keep_channels must be within donor width")

    if widths is None:
        candidates = (32, 48, 64, 96, 128, 160, target_width)
    else:
        candidates = tuple(int(w) for w in widths)
    candidates = sorted({w for w in candidates if 1 <= w <= target_width})
    if not candidates or candidates[-1] != target_width:
        candidates = sorted(set(candidates) | {target_width})

    failures: list[str] = []
    for width in candidates:
        try:
            fitted = build_expert_patch(
                target_inputs,
                donor_inputs,
                target_outputs,
                gate,
                up,
                down,
                replace(config, keep_channels=width),
            )
        except AlignmentRejected as exc:
            failures.append(f"{width}: {exc}")
            continue

        padded_gate = np.zeros((target_width, gate.shape[1]), dtype=np.float32)
        padded_up = np.zeros_like(padded_gate)
        padded_down = np.zeros((down.shape[0], target_width), dtype=np.float32)
        padded_gate[:width] = fitted.gate
        padded_up[:width] = fitted.up
        padded_down[:, :width] = fitted.down

        report = dict(fitted.report)
        report.update({
            "effective_width": width,
            "physical_width": target_width,
            "effective_channel_fraction": width / target_width,
            "compression_search": list(candidates),
            "rejected_widths": failures,
            "padding": "zero_channels_preserve_target_tensor_shape",
        })
        return ExpertPatch(
            gate=padded_gate,
            up=padded_up,
            down=padded_down,
            report=report,
        )

    detail = "; ".join(failures) if failures else "no valid widths"
    raise AlignmentRejected(
        f"no effective width passed held-out alignment for physical width "
        f"{target_width}; tested {candidates}; {detail}"
    )
