# ANNE — Autonomous Neural Network Extraction

**Extract first. Preserve everything. Evaluate second. Let the user choose what to implant.**

ANNE is a MoE expert extraction, compression, and transplantation system that never overwrites the original models and never discards rare experts automatically.

## Quick Start

```bash
pip install -r requirements.txt
python main.py
```

A dark-mode step-by-step wizard opens:

1. **Mode** — Low-RAM / Storage Mode or Normal Mode
2. **Models** — Select base MoE + donor MoE (local folder or HF repo)
3. **Audit** — Architecture & tensor compatibility check
4. **Extract** — Full donor extraction (preserve 100% of activated experts)
5. **Library** — Rank & select percentage of extracted experts
6. **Compress** — Create independent compressed variants (originals kept)
7. **Implant** — Replace selected base experts → write new checkpoint to `./output/`

## Design Principles

- No gradient descent / backprop / LoRA / distillation
- Closed-form math only (ridge, Wanda, Procrustes, etc.)
- Stream tensors from disk — never load full models
- Original base & donor models are never modified
- Every activated expert is preserved by default
- User controls every selection and compression decision

## Directory Layout

```
ANNE/
├── main.py              # Launch the GUI
├── gui/wizard.py        # Step-by-step dark GUI
├── anne/                # Core backend modules
├── experts/             # Extracted expert library + manifests
├── output/              # Final implanted models
├── basemodels/          # Local base models
├── datasets/            # Calibration / evaluation data
└── logs/
```

## Current Status

- Full wizard GUI implemented
- Resource-aware config (Low-RAM mode)
- Extraction / compression / implantation backend hooks ready for connection
- Designed for Qwen MoE, Mixtral, DeepSeek MoE and compatible architectures

## Next Backend Connections

The GUI is ready. Connect the real streaming extraction, Wanda compressor, residual aligner, and progressive checkpoint writer to the corresponding buttons and progress bars.
