# Functional expert alignment: corrected transplant contract

## What was wrong

The previous `anne/compress.py` used donor-forward hidden states to score
and evaluate donor channels, then wrote donor gate/up weights directly into
a target expert. It did not fold the target-to-donor input transform into
those weights. At target inference, the donor matrices therefore received
target-basis activations, not the donor-basis activations used to produce the
reported fit.

It also fitted the down projection against the target MoE input/residual
(`hs`) rather than against the actual output of the target expert being
replaced. That fit was not an expert-output alignment measurement.

## Corrected mathematical path

For paired calibration rows with identical token IDs and positions:

1. Fit `A_in` on training rows:
   `X_target @ A_in ~= X_donor`.
2. Run the donor SwiGLU expert on `X_target @ A_in`, not on cached donor
   activations. Select channels using training-row activation statistics.
3. Compare the donor expert's actual output against the actual target expert
   output for the same target inputs.
4. Fit an orthogonal Procrustes output map `R` on training rows:
   `Y_donor @ R ~= Y_target`.
5. Fold both maps into the standard expert matrices:
   - `gate_new = gate_selected @ A_in.T`
   - `up_new = up_selected @ A_in.T`
   - `down_new = R.T @ down_selected`
6. Recompute the folded expert on held-out target inputs and reject it if
   either input-space or output-space error exceeds configured thresholds.

This is implemented in `anne/functional_alignment.py`. It is NumPy-only and
does not add runtime adapters or alter router weights.

## Critical interpretation

This path establishes whether a donor expert can be represented as a
functionally compatible replacement for a target expert over the measured
calibration distribution. Since the output map is fitted to the target
expert's outputs, this is not proof of novel donor capability transfer.
After installation, donor-specific STEM/reasoning/coding capability must be
measured on held-out tasks and compared with the unmodified base model.
A low NLL regression alone is not a capability-transfer result.

## Why the old transplant script is blocked

`anne/compress.py` is fail-closed until it is refactored to consume the new
patch API, validate actual target expert outputs, and pass the complete
checkpoint writer/evaluator integration. Do not use the legacy v0.3 patch
artifacts as if they were functionally aligned.
