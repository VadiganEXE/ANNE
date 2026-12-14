# ANNE v0.5 Real-Model Run — Phase B: Target Baseline

Date: 2026-12-14 (UTC) · Model: `luvette/Qwen3.5-2B-MoE-A1.3B-abliterated`

All numbers below were produced this session by direct execution on the real
downloaded checkpoint. Evidence files in §G.

## A. Checkpoint acquisition and verification

- Downloaded `model.safetensors` (3,776,699,672 bytes) in 62 s (60.9 MB/s,
  10 parallel range streams) plus all config/tokenizer files.
- **sha256 verified against the HF LFS record** via `paths-info`:
  local = remote = `bb167bbb2ff4e180c64448f2b71d44fc4f0f8916de745d5e6f9cb01c931d3fa6`.
  This is byte-identical to the base checkpoint used for every historical
  measurement in this repo (the `bb167bbb…` recorded in prior evidence).
- Repo revision: `e1f4895b0a1896e8be841258fe080b9aeb731b73`.
- Config verified against the live file: 24 layers, hidden 2048, 32 experts,
  top-12, shared expert 32, MoE width 192, vocab 248320, tied embeddings,
  hybrid attention (linear except full at every 4th layer per `layer_types`).
- Original checkpoint preserved read-only under `basemodels/`; nothing has
  modified it (the transplant writer never writes in place).

## B. Tokenizer compatibility (measured, not assumed)

`state/run5/tokenizer_parity.json`: the target tokenizer and the donor's
`tokenizer-compat/tokenizer.json` produce **identical token IDs on 13/13
cases** — 2 samples from each calibration domain (gsm8k, humaneval, arc,
wikitext) plus factual/code/unicode/emoji/number edge cases. Both are the
same 248,077-entry BPE. Consequence: paired target/donor captures with
identical token IDs are valid, and donor-vs-target comparisons share
tokenization.

## C. Same-runner baseline NLL (the gate metric)

Evaluator: `anne_np.runner` (numpy, fp32; BF16 weights widened then
F16-rounded at read — identical treatment for base and candidate, so
same-runner comparisons are exact). Eval set: the standing 48-sequence
`datasets/eval_seqs.npy` (set sha256 recorded in the evidence file).

**Baseline NLL (eval48, n=48) = 1.236852**

This reproduces the repo's historical standing baseline of 1.2369 exactly —
same checkpoint, same runner, same sequences. The post-transplant gate
(`scripts/c1_verify_checkpoint.py`) requires candidate ≤ base + 0.01 on this
metric with the same runner.

Held-out per-domain NLL (8 sequences/domain, excluded from the calibration
capture set by replicating its RandomState(7) picks; `state/run5/domain_eval.json`):

| Domain | Mean NLL (n=8) |
|---|---|
| gsm8k (math) | 1.1645 |
| humaneval (code) | 1.3578 |
| arc (science MC text) | 2.0923 |
| wikitext (general) | 3.2263 |

These give a domain-resolved regression signal (the old broken run moved NLL
from 1.24 to 9.46, so this metric is highly sensitive to expert corruption).

## D. Task benchmark (ARC)

- Letter-cloze scoring implemented and validated (top-3 predictions after
  "Answer:" are the option letters; NLL machinery independently validated by
  the exact baseline reproduction; greedy generation works).
- Zero-shot: accuracy 0.115 (n=26). 2-shot: 0.042 (n=24, stopped).
  The model understands the format but discriminates weakly — **at/below
  chance, so letter-cloze ARC is not a usable regression benchmark for this
  model**. Full evidence retained (`state/run5/arc_zeroshot_progress.jsonl`,
  `arc2_progress.jsonl`, `arc_2shot_baseline.json`).
- Continuation-scored ARC (4 forwards/question ≈ 90 s) was **not run** —
  compute-bound on this 2-core container; reported as not run rather than
  substituted.
- Regression detection therefore rests on: eval48 NLL (gate), per-domain NLL,
  and generation smoke (below).

## E. Generation smoke test (qualitative "can it talk")

Greedy decoding, base model, deterministic (verified byte-equal on repeat):

- "The capital of France is" → "The capital of France is Paris. The capital
  of the United States is Washington"
- "def quicksort(arr): … pivot" → continues with valid Python ("pivot = 0\n
  while len(arr) >")
- "Write one sentence about the ocean." → repeats the instruction then "The
  ocean is a vast" (greedy repetition typical of a small base model)

## F. Baseline status

Phase B is complete: the pristine target is verified, baselined, and
preserved; evaluation implementations are the same ones the post-transplant
gate will use. Hardware: 2 CPU cores, ~4.1 GB RAM, no GPU; total Phase B
compute ≈ 75 minutes (all resumable scripts under `scripts/`).

## G. Evidence files

- `state/run5/target_download_report.json` — files, sizes, throughput.
- `state/run5/tokenizer_parity.json` — 13/13 identical.
- `state/run5/baseline_nll.json` + `nll_progress.jsonl` — gate metric +
  per-sequence values + set/model hashes.
- `state/run5/domain_eval.json` — held-out per-domain sequences + provenance.
- `state/run5/arc_zeroshot_progress.jsonl`, `arc2_progress.jsonl`,
  `arc_2shot_baseline.json` — task-benchmark evidence (not discriminative).
- `state/run5/gen_baseline.json` — generation smoke + determinism.
