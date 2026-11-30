# Qwen3 three-version benchmark

This benchmark compares the three detached revisions used for the run:

| Version | Commit |
| --- | --- |
| baseline (no KV cache) | `8c246c4` |
| KV cache | `7eb7daa` |
| KV cache + logits optimization | `97e2fea` |

Model:

`models/Qwen3-0.6B-Q8_0.gguf`

Prompt:

`Explain what a computer is in one sentence. /no_think`

The prompt tokenized to 21 tokens. Each version was built with:

```sh
clang -std=c11 -Wall -Wextra -Wpedantic -g -lpcre2-8 -lm
```

Each workload used `-tokens 2`, `-tokens 4`, `-tokens 8`, and `-tokens 16`,
with three concurrent-process repeats per version. The raw stdout/stderr and
`/usr/bin/time -v` records are in `benchmarks/raw/`.

The benchmark instrumentation was temporary and applied only in detached
worktrees; the three commits above were not changed. The reported timing
fields are model load, first forward/prefill (also used as TTFT), subsequent
decode forwards, and process wall time. Decode throughput uses `generated - 1`
tokens because the first generated token is produced by the prefill forward.

To reproduce the process layout, build each detached revision in its own
worktree, apply equivalent timing instrumentation, then run:

```sh
for repeat in 1 2 3; do
  for tokens in 2 4 8 16; do
    /usr/bin/time -v ./qwen3 models/Qwen3-0.6B-Q8_0.gguf \
      -tokens "$tokens" > "results_r${repeat}_t${tokens}.log" 2>&1 &
  done
  wait
done
```

No attention, quantization, threading, or other optimization was added for
this benchmark.
