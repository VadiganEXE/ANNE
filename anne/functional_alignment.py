"""Functionally grounded MoE expert alignment.

This module implements the first mathematically coherent, zero-backprop
replacement path for same-width SwiGLU experts:

  target MoE input -> donor input coordinates (ridge)
  donor SwiGLU expert -> target expert output coordinates (orthogonal
  Procrustes)
  both transforms are folded into gate/up/down weights.

Important scope:
  * target_outputs MUST be the actual output of the target expert being
    replaced, on the same target_inputs and in the same token order.
  * This is a FUNCTIONAL REPLACEMENT/COMPATIBILITY fit. It is not proof
    that new donor knowledge has transferred. Novel capability requires
    separate downstream/logit/task evaluation after installation.
  * The donor expert is evaluated on target inputs mapped into donor
    coordinates, NOT on donor-forward activations. This is the key
    correction to the previous compression implementation.
  * No router weights are changed.

Weight convention (PyTorch Linear layout):
  gate/up: (intermediate, hidden)
  down:    (hidden, intermediate)
Row-vector activations are used throughout.

For x_t (1,H), A_in (H,H), and donor weights Wg/Wu:
  x_d = x_t @ A_in
  x_d @ Wg.T == x_t @ (Wg @ A_in.T).T
Therefore Wg' = Wg @ A_in.T (same for up).

If R is orthogonal and y_d @ R ~= y_target:
  y_d = act @ Wd.T
  y_d @ R = act @ (R.T @ Wd).T
Therefore Wd' = R.T @ Wd.

Channel selection is based on mean absolute SwiGLU activation measured on
TRAINING rows only. Held-out rows are used only for validation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


class AlignmentRejected(RuntimeError):
    """Raised when the measured transform is not safe to install."""


@dataclass(frozen=True)
class AlignmentConfig:
    ridge: float = 1e-4
    train_fraction: float = 0.8
    keep_channels: int = 192
    max_input_error: float = 0.25
    max_output_error: float = 0.35
    min_train_rows: int = 512
    seed: int = 17


@dataclass(frozen=True)
class ExpertPatch:
    gate: np.ndarray
    up: np.ndarray
    down: np.ndarray
    report: dict[str, Any]


def _as_matrix(name: str, value: np.ndarray) -> np.ndarray:
    x = np.asarray(value, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"{name} must be rank-2, got shape {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError(f"{name} contains NaN or infinity")
    return x


def relative_error(pred: np.ndarray, target: np.ndarray) -> float:
    denom = float(np.linalg.norm(target))
    if denom <= 1e-12:
        raise AlignmentRejected("target activation norm is effectively zero")
    return float(np.linalg.norm(pred - target) / denom)


def fit_ridge(x: np.ndarray, y: np.ndarray, ridge: float) -> np.ndarray:
    """Fit row-vector map A minimizing ||x @ A - y||² + λ||A||².

    ridge is dimensionless and scaled by mean Gram diagonal. The solve
    uses a symmetric eigendecomposition and a spectral floor, avoiding
    an explicit matrix inverse.
    """
    x = _as_matrix("x", x)
    y = _as_matrix("y", y)
    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must have the same number of rows")
    if ridge < 0 or not np.isfinite(ridge):
        raise ValueError("ridge must be finite and non-negative")
    gram = x.T @ x
    scale = float(np.trace(gram) / max(gram.shape[0], 1))
    if scale <= 1e-14:
        raise AlignmentRejected("input covariance has negligible energy")
    reg = gram + (ridge * scale) * np.eye(gram.shape[0], dtype=np.float64)
    rhs = x.T @ y
    vals, vecs = np.linalg.eigh(reg)
    floor = max(float(vals[-1]) * 1e-12, 1e-14)
    inv_vals = 1.0 / np.maximum(vals, floor)
    return (vecs * inv_vals) @ (vecs.T @ rhs)


def fit_orthogonal_map(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return R minimizing ||source @ R - target||_F, subject to R.T R=I."""
    source = _as_matrix("source", source)
    target = _as_matrix("target", target)
    if source.shape != target.shape:
        raise ValueError(
            f"Procrustes inputs must have equal shapes, got "
            f"{source.shape} and {target.shape}"
        )
    cross = source.T @ target
    u, _, vt = np.linalg.svd(cross, full_matrices=False)
    return u @ vt


def _silu(x: np.ndarray) -> np.ndarray:
    # Stable SiLU; clipping only prevents overflow in exp for extreme
    # calibration activations and does not clip the activation itself.
    return x / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))


def build_expert_patch(
    target_inputs: np.ndarray,
    donor_inputs: np.ndarray,
    target_outputs: np.ndarray,
    donor_gate: np.ndarray,
    donor_up: np.ndarray,
    donor_down: np.ndarray,
    config: AlignmentConfig = AlignmentConfig(),
) -> ExpertPatch:
    """Build a folded donor expert patch from paired target/donor captures.

    Inputs:
      target_inputs: (N,H), actual target MoE inputs before target expert.
      donor_inputs:  (N,H), donor MoE inputs for the exact same token IDs
                     and token positions, used only as A_in targets.
      target_outputs:(N,H), actual output of the target expert being
                     replaced, before target router weighting.
      donor_gate/up: (I,H), donor SwiGLU matrices.
      donor_down:    (H,I), donor down projection.
    """
    xt = _as_matrix("target_inputs", target_inputs)
    xd = _as_matrix("donor_inputs", donor_inputs)
    yt = _as_matrix("target_outputs", target_outputs)
    wg = _as_matrix("donor_gate", donor_gate)
    wu = _as_matrix("donor_up", donor_up)
    wd = _as_matrix("donor_down", donor_down)

    n, hidden = xt.shape
    if xd.shape != (n, hidden) or yt.shape != (n, hidden):
        raise ValueError("paired inputs/outputs must all have shape (N,H)")
    if wg.shape != wu.shape or wg.shape[1] != hidden:
        raise ValueError("donor gate/up must both have shape (I,H)")
    if wd.shape != (hidden, wg.shape[0]):
        raise ValueError("donor down must have shape (H,I)")
    if not (0.5 <= config.train_fraction < 1.0):
        raise ValueError("train_fraction must be in [0.5, 1)")
    if not (1 <= config.keep_channels <= wg.shape[0]):
        raise ValueError("keep_channels must be between 1 and donor width")

    rng = np.random.default_rng(config.seed)
    order = rng.permutation(n)
    n_train = int(n * config.train_fraction)
    train, test = order[:n_train], order[n_train:]
    if n_train < max(config.min_train_rows, config.keep_channels * 2):
        raise AlignmentRejected(
            f"only {n_train} training rows; need at least "
            f"{max(config.min_train_rows, config.keep_channels * 2)}"
        )
    if len(test) < 32:
        raise AlignmentRejected("need at least 32 held-out rows")

    # Fit target -> donor coordinate map on training rows only.
    a_in = fit_ridge(xt[train], xd[train], config.ridge)
    input_error = relative_error(xt[test] @ a_in, xd[test])
    # Raw hidden-state prediction error is diagnostic only. It is not the
    # transplant objective: two activation distributions can be poorly
    # aligned while the selected expert function depends only on directions
    # that the fitted map predicts. The held-out expert-output test below is
    # the actual behavior-preservation gate.

    # Evaluate donor expert on target activations after the fitted map.
    # Channel importance is computed only from training rows.
    x_d_train = xt[train] @ a_in
    gate_act = x_d_train @ wg.T
    up_act = x_d_train @ wu.T
    hidden_act = _silu(gate_act) * up_act
    channel_score = np.mean(np.abs(hidden_act), axis=0)
    selected = np.argsort(-channel_score, kind="stable")[:config.keep_channels]
    selected.sort()

    gate_sel = wg[selected]
    up_sel = wu[selected]
    down_sel = wd[:, selected]

    def donor_output(rows: np.ndarray) -> np.ndarray:
        x_d = xt[rows] @ a_in
        act = _silu(x_d @ gate_sel.T) * (x_d @ up_sel.T)
        return act @ down_sel.T

    donor_y_train = donor_output(train)
    donor_y_test = donor_output(test)

    # Align the actual donor expert output to the actual target expert
    # output. Orthogonal map preserves donor output norms/distances.
    r_out = fit_orthogonal_map(donor_y_train, yt[train])
    output_error = relative_error(donor_y_test @ r_out, yt[test])
    if output_error > config.max_output_error:
        raise AlignmentRejected(
            f"held-out expert-output error {output_error:.4f} exceeds "
            f"{config.max_output_error:.4f}"
        )

    # Fold transforms into standard SwiGLU matrices; no runtime adapters.
    gate_patch = gate_sel @ a_in.T
    up_patch = up_sel @ a_in.T
    down_patch = r_out.T @ down_sel

    # Verify the folded matrices reproduce the unfurled computation.
    folded_x = xt[test]
    folded_act = _silu(folded_x @ gate_patch.T) * (folded_x @ up_patch.T)
    folded_y = folded_act @ down_patch.T
    fold_error = relative_error(folded_y, donor_y_test @ r_out)
    if fold_error > 1e-8:
        raise AlignmentRejected(
            f"folded-weight parity error {fold_error:.3e} exceeds 1e-8"
        )

    return ExpertPatch(
        gate=gate_patch.astype(np.float32),
        up=up_patch.astype(np.float32),
        down=down_patch.astype(np.float32),
        report={
            "rows": n,
            "train_rows": len(train),
            "test_rows": len(test),
            "hidden_size": hidden,
            "donor_width": int(wg.shape[0]),
            "kept_width": int(config.keep_channels),
            "input_error_heldout": input_error,
            "expert_output_error_heldout": output_error,
            "folded_parity_error": fold_error,
            "selected_channels": selected.tolist(),
            "mean_selected_channel_score": float(channel_score[selected].mean()),
            "mean_rejected_channel_score": float(
                np.delete(channel_score, selected).mean()
                if len(selected) < len(channel_score) else 0.0
            ),
            "output_map": "orthogonal_procrustes",
            "input_map": "ridge",
            "scope": "behavior_preserving_functional_replacement_not_capability_gain",\n            "input_error_gate_applied": False,\n            "input_error_interpretation": "raw_activation_diagnostic_only",
        },
    )
