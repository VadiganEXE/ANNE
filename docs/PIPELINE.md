# ANNE cross-model expert pipeline

1. Keep the pristine target under `basemodels/`; set `HF_TOKEN` or create
   ignored local `Hf.txt`. Verify `donor_index.json` belongs to the donor.
2. Run `python scripts/c1_capture.py target` and then
   `python scripts/c1_capture.py donor`. Each side stores a token fingerprint
   and deterministic sampled token indices.
3. Run `python scripts/c1_compat_matrix.py` to measure held-out
   target-MoE-input -> donor-MoE-input ridge errors for all 24x40 pairs.
4. Run `python scripts/select_pairs.py`. Only pairs with e_in <= 0.25 pass.
   The old e_out residual-space fit is no longer used for selection.
5. Run `python scripts/ablation.py` for a candidate shortlist. Its current
   ranking is a routing-weight × expert-output-norm proxy, not exact causal
   ablation; it is not proof that a slot is redundant.
6. Run `python scripts/c1_build_patches.py --slots-per-layer 1`. It
   searches effective widths in ascending order, chooses the narrowest
   held-out-passing width, and zero-pads to the target physical width. It
   recomputes actual target expert outputs on routed target activations,
   selects donor experts by router-mask overlap, and rejects held-out
   alignment failures.
7. Run `python scripts/c1_write_checkpoint.py`. The writer validates
   tensor keys/shapes/dtypes and uses a temp file, fsync, and atomic
   no-clobber publication. The base is never modified.
8. Run `python scripts/c1_verify_checkpoint.py`. Candidate NLL must remain
   within 0.01 of base on the same evaluation set.

Passing functional alignment means a donor expert approximates the replaced
target expert on the measured activation distribution. It does NOT prove
donor-specific knowledge transfer. NLL preservation is not capability gain.
A held-out STEM/reasoning/coding benchmark suite must demonstrate gains.

Qwen4 has a four-stream 8192-wide residual state, but the MoE expert input
after its hyper-connection mixer is 2048 wide. The pipeline captures the
latter. Same dimensions do not imply same representation basis; layer pairs
are measured and fail closed.

Run all gated phases with `python scripts/run_three_phases.py`; see
`docs/THREE_PHASES.md` for the execution contract. Run synthetic tests with
`python -m unittest discover -s tests -v`. These
do not replace full-checkpoint inference or domain benchmark evaluation.
