#!/bin/sh
set -eu

# Reference revisions used by the saved benchmark in benchmarks/raw/.
BASELINE=8c246c4
KV=7eb7daa
LOGIT_OPT=97e2fea

MODEL=${MODEL:-models/Qwen3-0.6B-Q8_0.gguf}
OUT=${OUT:-benchmarks/raw-new}
mkdir -p "$OUT"

echo "Build the three revisions in separate worktrees at:"
echo "  baseline: $BASELINE"
echo "  kv:       $KV"
echo "  logit-opt:$LOGIT_OPT"
echo "Then apply equivalent timing instrumentation and run each binary with:"
echo "  /usr/bin/time -v ./qwen3 $MODEL -tokens N > $OUT/run.log 2>&1"
echo "Workloads: N in 2 4 8 16, repeated three times."
