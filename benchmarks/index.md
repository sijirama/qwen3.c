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

## SIMD and SIMD+OpenMP benchmark

This entry used the same model, prompt, token lengths, three repeats, and
compiler baseline. The reference revision is `main` at `a445eaf`; SIMD is
`4d739ee`; and SIMD+OpenMP is `690efc1`. SIMD used `-mavx2 -mfma`. OpenMP
used `-mavx2 -mfma -fopenmp` with 1, 4, and 8 threads. The scalar fallback
is named `linear_q8_0_scalar`.

Median process wall times, in seconds:

| Implementation | Commit | 2 tokens | 4 tokens | 8 tokens | 16 tokens |
| --- | --- | ---: | ---: | ---: | ---: |
| Main, scalar reference | `a445eaf` | 57.395 | 64.981 | 81.817 | 105.006 |
| SIMD, 1 thread | `4d739ee` | 8.890 | 10.132 | 12.436 | 17.828 |
| SIMD+OpenMP, 1 thread | `690efc1` | 9.376 | 10.133 | 15.324 | 18.506 |
| SIMD+OpenMP, 4 threads | `690efc1` | 5.096 | 5.887 | 8.455 | 9.941 |
| SIMD+OpenMP, 8 threads | `690efc1` | 3.541 | 4.246 | 5.706 | 8.727 |

Median prefill/decode-forward timings, in seconds:

| Implementation | 2 pre / dec | 4 pre / dec | 8 pre / dec | 16 pre / dec |
| --- | ---: | ---: | ---: | ---: |
| Main, scalar reference | 53.958 / 3.427 | 54.605 / 10.364 | 54.782 / 25.920 | 52.511 / 52.476 |
| SIMD, 1 thread | 8.322 / 0.561 | 8.425 / 1.678 | 8.582 / 3.844 | 8.843 / 8.973 |
| OpenMP, 4 threads | 4.745 / 0.334 | 4.885 / 0.991 | 6.081 / 2.365 | 4.836 / 5.367 |
| OpenMP, 8 threads | 3.272 / 0.243 | 3.504 / 0.759 | 3.446 / 1.842 | 3.357 / 3.896 |

Relative to scalar `main`, SIMD reduced total wall time by 84.5%, 84.4%,
84.8%, and 83.0% for 2, 4, 8, and 16 generated tokens respectively. The
8-thread OpenMP build reduced it by 93.8%, 93.5%, 93.0%, and 91.7%. Relative
to 1-thread SIMD, 4-thread OpenMP was 1.74x, 1.72x, 1.47x, and 1.79x
faster; 8-thread OpenMP was 2.51x, 2.39x, 2.18x, and 2.04x faster.

The logits allocation was 607,744 bytes in every run. Peak RSS medians were
approximately 639 MiB for scalar/SIMD and 641--644 MiB for OpenMP. All 60
processes exited successfully, with no NaN, infinity, sanitizer, or crash
markers in the captured output. Raw logs are in [`raw/simd/`](raw/simd/).
These runs validate performance and process health only; they do not replace
numerical equivalence testing against the scalar implementation.

## Attention-V AVX2/FMA kernel

This benchmark evaluates the uncommitted working-tree change based on
`1be5621`, which adds an AVX2/FMA weighted-value accumulation kernel inside
attention while preserving the scalar fallback. It is compared with the two
previous optimization revisions: SIMD-linear `4d739ee` and SIMD+OpenMP
`690efc1`. The existing SIMD and OpenMP results use the same model, prompt,
compiler flags, and three-repeat 2/4/8/16-token contract. The new kernel was
run at 1, 4, and 8 OpenMP threads for three repetitions each.

Median total wall time in seconds:

| Implementation / threads | 2 tokens | 4 tokens | 8 tokens | 16 tokens |
| --- | ---: | ---: | ---: | ---: |
| SIMD-linear, 1 thread (`4d739ee`) | 8.890 | 10.132 | 12.436 | 17.828 |
| SIMD+OpenMP, 1 thread (`690efc1`) | 9.376 | 10.133 | 15.324 | 18.506 |
| SIMD+OpenMP, 4 threads (`690efc1`) | 5.096 | 5.887 | 8.455 | 9.941 |
| SIMD+OpenMP, 8 threads (`690efc1`) | 3.541 | 4.246 | 5.706 | 8.727 |
| Attention-V + OpenMP, 1 thread | 11.963 | 15.898 | 21.708 | 19.806 |
| Attention-V + OpenMP, 4 threads | 4.856 | 5.330 | 6.767 | 9.306 |
| Attention-V + OpenMP, 8 threads | 3.209 | 3.874 | 4.562 | 6.145 |

Relative to the previous 8-thread SIMD+OpenMP implementation, the Attention-V
kernel changed total wall time by -9.4%, -8.8%, -20.0%, and -29.6% for 2, 4,
8, and 16 generated tokens respectively. At four threads the changes were
-4.7%, -9.5%, -20.0%, and -6.4%. At one thread it was slower by 27.6%, 56.8%,
41.7%, and 7.0%. Thus the kernel is beneficial at higher thread counts but
does not improve the single-thread path.

For the 8-thread runs, the median prefill/decode-forward timings were:

| Tokens | Previous OpenMP prefill / decode | Attention-V prefill / decode |
| ---: | ---: | ---: |
| 2 | 3.272 / 0.243 s | 2.957 / 0.220 s |
| 4 | 3.504 / 0.759 s | 3.007 / 0.856 s |
| 8 | 3.446 / 1.842 s | 3.059 / 1.488 s |
| 16 | 3.357 / 3.896 s | 2.929 / 3.195 s |

The generated output matched the previous OpenMP implementation in the
tested workloads. All 36 new processes exited successfully, with no NaN,
infinity, sanitizer, or crash markers. An ASan/UBSan two-token smoke run also
completed without diagnostics. Raw logs are in
[`raw/attention-v/`](raw/attention-v/).

## Attention QK AVX2/FMA kernel

This is the next working-tree optimization on top of the attention-V kernel.
It vectorizes the Q·K dot product with AVX2/FMA while retaining the V kernel
and scalar fallback. The four-way comparison is SIMD-linear, SIMD+OpenMP,
attention-V, and attention-QK+V. The QK+V source is based on `1be5621` and
was not committed during this benchmark.

Median total wall time in seconds:

| Implementation / threads | 2 tokens | 4 tokens | 8 tokens | 16 tokens |
| --- | ---: | ---: | ---: | ---: |
| SIMD-linear, 1 thread (`4d739ee`) | 8.890 | 10.132 | 12.436 | 17.828 |
| SIMD+OpenMP, 8 threads (`690efc1`) | 3.541 | 4.246 | 5.706 | 8.727 |
| Attention-V, 8 threads | 3.209 | 3.874 | 4.562 | 6.145 |
| Attention-QK+V, 8 threads | 3.788 | 4.040 | 5.862 | 9.011 |

Compared directly with the recorded attention-V results, QK+V speedup was
-18.0%, -4.3%, -28.5%, and -46.6% at 8 threads for 2/4/8/16 tokens. At 4
threads it was -33.7%, -28.0%, -66.9%, and -4.6%; at one thread it was
16.8%, 43.4%, 46.3%, and 10.0%. Positive values mean QK+V was faster.
These measurements do not show a stable end-to-end speedup from the QK
kernel; the 8-thread attention-V implementation remains the better measured
default.

QK+V prefill/decode-forward medians were:

| Threads | Tokens | Prefill / TTFT proxy | Decode |
| ---: | ---: | ---: | ---: |
| 1 | 2 | 9.016 s | 0.800 s |
| 1 | 4 | 7.547 s | 1.434 s |
| 1 | 8 | 8.048 s | 3.520 s |
| 1 | 16 | 9.105 s | 8.391 s |
| 4 | 2 | 6.121 s | 0.365 s |
| 4 | 4 | 5.024 s | 1.789 s |
| 4 | 8 | 7.979 s | 3.301 s |
| 4 | 16 | 4.916 s | 4.517 s |
| 8 | 2 | 3.447 s | 0.288 s |
| 8 | 4 | 3.200 s | 0.888 s |
| 8 | 8 | 4.133 s | 1.493 s |
| 8 | 16 | 3.984 s | 4.519 s |

All 36 QK+V processes completed successfully. Generated output matched the
attention-V run for the tested prompt. The QK+V ASan/UBSan two-token smoke
run completed without diagnostics. Raw logs are in
[`raw/attention-qk/`](raw/attention-qk/).

## Attention stage breakdown

The current QK+V working-tree implementation was instrumented temporarily at
8 OpenMP threads. Timings include all 28 transformer layers, the 21-token
prefill, and all decode forwards for each workload. Each workload was run
three times; values below are medians. QKV includes the Q, K, and V linear
projections. QK, softmax, weighted V, and output projection measure the
corresponding attention stages only.

| Generated tokens | QKV | QK | Softmax | Weighted V | Output projection | Forward total |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.840 s | 0.066 s | 0.002 s | 0.017 s | 0.428 s | 3.357 s |
| 4 | 0.940 s | 0.093 s | 0.002 s | 0.025 s | 0.459 s | 3.651 s |
| 8 | 1.076 s | 0.117 s | 0.003 s | 0.030 s | 0.520 s | 4.562 s |
| 16 | 1.441 s | 0.224 s | 0.005 s | 0.057 s | 0.691 s | 6.371 s |

Stage shares of total forward time:

| Generated tokens | QK share | Softmax share | Weighted V share | Measured attention subtotal |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 1.97% | 0.05% | 0.50% | 40.3% |
| 4 | 2.54% | 0.06% | 0.69% | 41.6% |
| 8 | 2.56% | 0.06% | 0.65% | 38.2% |
| 16 | 3.51% | 0.07% | 0.90% | 38.0% |

QK is therefore a small fraction of end-to-end inference time. The largest
measured attention costs are QKV projections and the attention output
projection. Softmax and weighted V are currently negligible by comparison.
This evidence does not justify spending substantial time on another QK
kernel yet. The temporary instrumentation was not left in the source; raw
logs are in [`raw/attention-stages/`](raw/attention-stages/).

## Full forward-function breakdown

The current QK+V working-tree implementation was instrumented temporarily at
8 OpenMP threads. Timings cover the complete `qwen3_forward()` call,
including all 28 layers, prefill, and decode forwards. Each workload was run
three times; values below are medians. Stage percentages are approximate
because each stage and the total are independently timed per run.

| Generated tokens | Embedding | Attention norm | Attention | Attn residual | FFN norm | MLP | FFN residual | Final norm | Logits |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.000 s | 0.014 s | 1.996 s | 0.003 s | 0.014 s | 2.536 s | 0.003 s | 0.000 s | 0.204 s |
| 4 | 0.000 s | 0.010 s | 2.494 s | 0.003 s | 0.011 s | 3.065 s | 0.003 s | 0.000 s | 0.245 s |
| 8 | 0.001 s | 0.013 s | 2.581 s | 0.003 s | 0.012 s | 3.184 s | 0.003 s | 0.000 s | 0.513 s |
| 16 | 0.000 s | 0.017 s | 4.283 s | 0.005 s | 0.017 s | 5.123 s | 0.005 s | 0.000 s | 1.362 s |

Measured total forward times were 4.691, 5.832, 6.310, and 10.821 seconds
for 2/4/8/16 generated tokens respectively. Approximate shares:

| Generated tokens | Attention | MLP | Final logits | All normalization combined |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 42.6% | 54.1% | 4.3% | 0.6% |
| 4 | 42.8% | 52.6% | 4.2% | 0.4% |
| 8 | 40.9% | 50.5% | 8.1% | 0.4% |
| 16 | 39.6% | 47.3% | 12.6% | 0.3% |

The MLP is the largest forward-pass cost, followed by attention. The final
logits projection becomes increasingly important at longer generation
lengths. Embedding lookup and residual additions are negligible, while all
normalization stages together remain below 1% in these measurements. Raw
stage logs are in [`raw/forward-stages/`](raw/forward-stages/); the temporary
instrumentation was not added to the source.

## Future entries

New optimization branches should append a row or section here containing:

- optimization name;
- commit hash;
- compiler flags and CPU/thread settings;
- generation lengths and repeat count;
- median wall time, prefill time, decode time, throughput, and peak RSS;
- links to raw logs and any numerical-validation results.
