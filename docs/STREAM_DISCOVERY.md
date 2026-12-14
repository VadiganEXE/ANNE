# Streaming donor expert discovery

The Step 3 GUI job runs calibration sequences through the architecture-specific Qwen4 donor runner. It does not download complete safetensors shards.

## Data path

1. Read the HF index and shard headers.
2. Execute each calibration sequence through the 40-layer donor forward path.
3. Fetch ordinary tensors and expert slices using HTTP byte ranges.
4. Collect per-layer top-k selection counts, normalized routing-weight sums, and each expert's measured weighted output-contribution L2 norm, split by calibration dataset.
5. Retain the union of globally high-scoring experts and per-domain candidates.
6. Fetch only selected experts' fused gate/up and down byte ranges.
7. Store exact source-dtype bytes in experts/streamed_candidates/, with per-expert shape, dtype, source, and SHA-256 metadata.

The donor's PLE table is not downloaded. Only n-gram rows needed by the current calibration sequence are fetched.

## Important limits

- The default GUI pass uses 8 sequences per available dataset, 256 tokens per sequence, and at most 32 candidates per layer. Increase samples_per_dataset and max_tokens in the run_stream_discovery call for a larger profile. At 32 candidates per layer, the expert payload ceiling is approximately 8.1 GB for this donor's 6.3 MB expert layout.
- Candidate selection is provisional. Weighted output-contribution magnitude, router frequency, and routing weight are discovery signals, not proof of causal task value; causal ablation is still required.
- Candidates must still pass target/donor representation alignment, held-out reconstruction, compression-frontier tests, and model-level evaluation before transplantation.
- The runner executes the donor's full architecture, including PLE and hyperconnections. It is CPU/IO intensive and intended for the user's laptop, not the constrained ChatGPT execution container.
- HTTP range reads avoid local shard files. The output directory contains only selected expert tensors, cached shard headers, and the discovery manifest.

## CLI

    python -m anne_np.stream_discovery --repo nokeepai/Qwen4-35B-A3B-Unbound --index donor_index.json --samples-per-dataset 8 --max-tokens 256 --keep-per-layer 64

Set HF_TOKEN in the process environment for gated/private repositories. Do not put tokens in command history or commit them to the repository.
