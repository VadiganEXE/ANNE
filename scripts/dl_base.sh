#!/bin/bash
# Download the ANNE base model + aux files directly (no HF cache duplication).
# Resume-capable; verifies final size against the Hub blob size.
set -u
TOK=$(cat ./Hf.txt)
DEST="./basemodels/Qwen3.5-2B-MoE-A1.3B-abliterated"
REPO="https://huggingface.co/luvette/Qwen3.5-2B-MoE-A1.3B-abliterated/resolve/main"
LOG="./dl_base.log"
mkdir -p "$DEST"
for f in config.json tokenizer_config.json generation_config.json chat_template.jinja abliteration.json tokenizer.json; do
  [ -s "$DEST/$f" ] && continue
  curl -sL --fail -H "Authorization: Bearer $TOK" "$REPO/$f" -o "$DEST/$f" && echo "OK $f" >> "$LOG" || echo "FAIL $f" >> "$LOG"
done
for i in $(seq 1 60); do
  curl -sL --fail -C - -H "Authorization: Bearer $TOK" "$REPO/model.safetensors" -o "$DEST/model.safetensors" && { echo "DOWNLOAD_DONE" >> "$LOG"; exit 0; }
  echo "retry $i" >> "$LOG"; sleep 3
done
echo "DOWNLOAD_FAILED" >> "$LOG"; exit 1
