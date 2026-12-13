#!/bin/bash
# Parallel HTTP-range throughput benchmark against the donor repo on HF.
# Decides whether a multi-GB donor activation capture is feasible this session.
# Usage: bench_net.sh [repo_id] ; writes result to logs/bench_net.log
set -u
D="${1:-orcarouter/Qwen4-35B-A3B-abliterated}"
LOG="$(dirname "$0")/../logs/bench_net.log"
mkdir -p "$(dirname "$LOG")"
TOK=$(cat /home/z/my-project/anne_repo/Hf.txt 2>/dev/null || true)
URL="https://huggingface.co/$D/resolve/main/model-00016-of-00033.safetensors"
AUTH=()
[ -n "$TOK" ] && AUTH=(-H "Authorization: Bearer $TOK")
OUT=/tmp/anne_bench
rm -rf "$OUT"; mkdir -p "$OUT"
{
  echo "target: $URL"
  T0=$(date +%s)
  P=6; CH=33554432  # 6 parallel x 32 MiB
  for i in $(seq 0 $((P-1))); do
    S=$((i * CH)); E=$((S + CH - 1))
    (curl -sL --fail "${AUTH[@]}" -r "$S-$E" -o "$OUT/part_$i" "$URL" || echo "FAIL $i") &
  done
  wait
  T1=$(date +%s)
  BYTES=$(du -sb "$OUT" | cut -f1)
  RATE=$(python3 -c "print(f'{$BYTES/max($T1-$T0,1)/1e6:.1f}')")
  echo "bytes=$BYTES secs=$((T1-T0)) rate=${RATE} MB/s (6 streams)"
  echo "expected: $((P*CH)) bytes"
} >> "$LOG" 2>&1
