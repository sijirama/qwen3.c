# Qwen3 Optimization Benchmark Index

This file is the append-only index of benchmarked engine revisions. Each entry
records the commit used so future benchmarks can reproduce the comparison.

## Benchmark contract

- Model: `models/Qwen3-0.6B-Q8_0.gguf`
- Prompt: `Explain what a computer is in one sentence. /no_think`
- Prompt length: 21 tokens
- Generation lengths: 2, 4, 8, and 16 tokens
- Repeats: 3 per workload
- Compiler baseline: `clang -std=c11 -Wall -Wextra -Wpedantic -g -lpcre2-8 -lm`
- Timing results: medians of three runs

The detailed methodology and raw logs are in [`results`](results),
[`README.md`](README.md), and `raw/`.

## Baseline and scalar optimizations

| Revision | Commit | 2 tokens | 4 tokens | 8 tokens | 16 tokens |
| --- | --- | ---: | ---: | ---: | ---: |
| Baseline, no KV cache | `8c246c4` | 392.94 s | 691.01 s | 1,026.55 s | 2,132.70 s |
| Naive KV cache | `7eb7daa` | 194.46 s | 217.99 s | 233.75 s | 286.67 s |
| KV cache + logits optimization | `97e2fea` | 100.31 s | 139.74 s | 142.30 s | 154.32 s |

The values above are median process wall times. The combined baseline-to-
logits-optimization improvement was 74.5%, 79.8%, 86.1%, and 92.8% for the
four generation lengths respectively.

The controlled KV-versus-logits investigation is recorded in
`raw/controlled/` and the final section of [`results`](results). It showed
that the logits optimization improves prefill but does not provide a
consistent decode-forward speedup.

## Future entries

New optimization branches should append a row or section here containing:

- optimization name;
- commit hash;
- compiler flags and CPU/thread settings;
- generation lengths and repeat count;
- median wall time, prefill time, decode time, throughput, and peak RSS;
- links to raw logs and any numerical-validation results.
