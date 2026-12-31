#!/usr/bin/env bash
# run from the qwen3 repository root. never modifies main.c or qwen3.
set -Eeuo pipefail
export LC_ALL=C

MODEL="${1:-models/Qwen3-0.6B-Q8_0.gguf}"
SOURCE="${SOURCE:-main.c}"
RUNS="${RUNS:-1}"
THREADS="${THREADS:-8}"
CC="${CC:-gcc}"
CHECK_LOGITS="${CHECK_LOGITS:-0}"
OUT="${OUT:-benchmarks/chunked-prefill-$(date +%Y%m%d-%H%M%S)}"
BUDGETS=(256 8 16 32)

[[ -f "$SOURCE" ]] || { echo "Missing $SOURCE. Run from your repo root." >&2; exit 1; }
[[ -f "$MODEL" ]] || { echo "Missing model: $MODEL" >&2; exit 1; }
[[ "$RUNS" =~ ^[1-9][0-9]*$ && "$THREADS" =~ ^[1-9][0-9]*$ ]] || { echo "RUNS and THREADS must be positive integers." >&2; exit 1; }
[[ "$CHECK_LOGITS" == 0 || "$CHECK_LOGITS" == 1 ]] || { echo "CHECK_LOGITS must be 0 or 1." >&2; exit 1; }
for cmd in "$CC" python3; do command -v "$cmd" >/dev/null || { echo "Missing $cmd" >&2; exit 1; }; done
[[ -x /usr/bin/time ]] || { echo "Install GNU time (sudo apt install time)." >&2; exit 1; }
[[ ! -e "$OUT" ]] || { echo "Output directory already exists: $OUT" >&2; exit 1; }
mkdir -p "$OUT"
OUT="$(realpath "$OUT")"
export OMP_NUM_THREADS="$THREADS" OMP_DYNAMIC=FALSE
read -r -a FLAGS <<< "${CFLAGS:--O3 -std=c11 -Wall -Wextra -mavx2 -mfma -fopenmp}"
read -r -a LIBS <<< "${LDLIBS:--lpcre2-8 -lm}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
printf 'model=%s\nsource=%s\nthreads=%s\nruns=%s\ncompiler=%s\nflags=%s\nlogit_dumps=%s\n' "$MODEL" "$SOURCE" "$THREADS" "$RUNS" "$CC" "${FLAGS[*]}" "$CHECK_LOGITS" > "$OUT/config.txt"
"$CC" --version | head -1 >> "$OUT/config.txt"
sha256sum "$SOURCE" >> "$OUT/config.txt"

# add lightweight diagnostics to a temporary copy of the source.
python3 - "$SOURCE" "$TMP/bench.c" <<'PY'
import sys
from pathlib import Path
s = Path(sys.argv[1]).read_text()
def once(old, new):
    if s.count(old) != 1:
        raise SystemExit(f"Cannot instrument this version of main.c: missing/ambiguous {old!r}. Use the chunked-prefill source.")
    return s.replace(old, new, 1)

if "MAX_BATCH_TOKENS" not in s or "qwen3_engine_commit_prefill" not in s:
    raise SystemExit("Chunked-prefill implementation not found in main.c.")

anchor = "bool qwen3_engine_sample(Qwen3Engine* engine) {"
s = once(anchor, r'''
static double bench_start;
static FILE* bench_logits_file;
static double bench_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

// validate the scheduler using the persistent request state before forward.
static bool bench_check_batch(Qwen3Engine* e) {
    size_t counts[MAX_ACTIVE_REQUESTS] = {0};
    size_t partial = 0, decoding = 0, prefilling = 0;
    bool saw_prefill = false;
    if(e->batch_size == 0 || e->batch_size > MAX_BATCH_TOKENS)
        return false;
    for(size_t t = 0; t < e->batch_size; t++) {
        const BatchToken* b = &e->batch[t];
        if(b->seq_id >= MAX_ACTIVE_REQUESTS) return false;
        Qwen3Request* r = &e->active[b->seq_id];
        if(r->state == PREFILL) {
            saw_prefill = true;
            prefilling++;
            if(b->position != r->prefill_processed + counts[b->seq_id] ||
               b->position >= r->prompt_ids.count ||
               b->token_id != r->prompt_ids.items[b->position] ||
               b->needs_logits != (b->position == r->prompt_ids.count - 1))
                return false;
        } else if(r->state == DECODE) {
            decoding++;
            if(saw_prefill || counts[b->seq_id] || !r->generated_count ||
               b->position != r->prompt_ids.count + r->generated_count - 1 ||
               b->token_id != r->generated[r->generated_count - 1] ||
               !b->needs_logits) return false;
        } else return false;
        counts[b->seq_id]++;
    }
    size_t available = 0, min_unfinished = SIZE_MAX, max_prefill = 0;
    for(size_t i = 0; i < MAX_ACTIVE_REQUESTS; i++) {
        Qwen3Request* r = &e->active[i];
        if(r->state == DECODE) {
            if(counts[i] != 1) return false;
            available++;
        } else if(r->state == PREFILL) {
            if(r->prefill_processed >= r->prompt_ids.count) return false;
            size_t pending = r->prompt_ids.count - r->prefill_processed;
            if(counts[i] == 0 || counts[i] > pending) return false;
            available += pending;
            if(counts[i] > max_prefill) max_prefill = counts[i];
            if(counts[i] < pending) {
                partial++;
                if(counts[i] < min_unfinished) min_unfinished = counts[i];
            }
        } else if(counts[i]) return false;
    }
    if(e->batch_size != (available < MAX_BATCH_TOKENS ? available : MAX_BATCH_TOKENS))
        return false;
    if(min_unfinished != SIZE_MAX && max_prefill - min_unfinished > 1)
        return false;
    fprintf(stderr, "BENCH_BATCH %zu %zu %zu %zu\n",
            e->batch_size, prefilling, decoding, partial);
    return true;
}

// after forward and prefill commit, every layer must agree with the cursor.
static bool bench_check_cache(Qwen3Engine* e) {
    for(size_t i = 0; i < MAX_ACTIVE_REQUESTS; i++) {
        Qwen3Request* r = &e->active[i];
        if(r->state != PREFILL && r->state != DECODE) continue;
        size_t expected = r->state == PREFILL ? r->prefill_processed :
                          r->prompt_ids.count + r->generated_count;
        for(size_t l = 0; l < e->model->config.num_layers; l++)
            if(r->caches[l].length < 0 ||
               (size_t)r->caches[l].length != expected) return false;
    }
    return true;
}
''' + anchor)
s = once("        uint32_t next_token = argmax(logits, vocab_size);", r'''
        for(size_t j = 0; j < vocab_size; j++)
            if(!isfinite(logits[j])) {
                fprintf(stderr, "BENCH_ERROR nonfinite logits\n");
                return false;
            }
        uint32_t next_token = argmax(logits, vocab_size);
        fprintf(stderr, "BENCH_TOKEN %u %zu %u %.9f\n",
                request->request_id, request->generated_count, next_token,
                bench_now() - bench_start);
        if(bench_logits_file) {
            uint32_t header[3] = {request->request_id,
                (uint32_t)request->generated_count, (uint32_t)vocab_size};
            if(fwrite(header, sizeof(uint32_t), 3, bench_logits_file) != 3 ||
               fwrite(logits, sizeof(float), vocab_size, bench_logits_file) != vocab_size)
                return false;
        }
''')
s = once("        // process the current batch", r'''
        if(!bench_check_batch(engine)) {
            fprintf(stderr, "BENCH_ERROR invalid batch\n");
            return false;
        }

        // process the current batch''')
s = once("        if(!qwen3_engine_sample(engine))", r'''
        if(!bench_check_cache(engine)) {
            fprintf(stderr, "BENCH_ERROR inconsistent cache lengths\n");
            return false;
        }

        if(!qwen3_engine_sample(engine))''')
s = once("    bool success = qwen3_generate(&engine);", r'''
    const char* bench_path = getenv("BENCH_LOGITS_FILE");
    if(bench_path && *bench_path) {
        bench_logits_file = fopen(bench_path, "wb");
        if(!bench_logits_file) {
            perror("bench logits");
            qwen3_engine_destroy(&engine);
            return 1;
        }
    }
    bench_start = bench_now();
    bool success = qwen3_generate(&engine);
    fprintf(stderr, "BENCH_GENERATION %.9f\n", bench_now() - bench_start);
    if(bench_logits_file && fclose(bench_logits_file) != 0) success = false;
''')
Path(sys.argv[2]).write_text(s)
PY

# compile the same temporary source and same flags for every token budget.
for budget in "${BUDGETS[@]}"; do
    echo "Building budget=$budget ..."
    "$CC" "${FLAGS[@]}" -DMAX_BATCH_TOKENS="$budget" "$TMP/bench.c" "${LIBS[@]}" -o "$TMP/qwen3-$budget"
done
# rotate run order across repetitions to reduce order effects.
for ((r=1;r<=RUNS;r++)); do
    for ((j=0;j<${#BUDGETS[@]};j++)); do
        budget="${BUDGETS[$(((j+r-1)%${#BUDGETS[@]}))]}"
        tag="$OUT/budget-${budget}-run-${r}"
        echo "Running budget=$budget repetition=$r/$RUNS ..."
        dump=""
        if [[ "$CHECK_LOGITS" == 1 && "$r" == 1 ]]; then dump="$tag.logits.bin"; fi
        if ! BENCH_LOGITS_FILE="$dump" /usr/bin/time -f '%e %M' -o "$tag.time" \
            "$TMP/qwen3-$budget" "$MODEL" > "$tag.stdout" 2> "$tag.stderr"; then
            echo "FAILED: $tag (see stderr)" >&2
            tail -20 "$tag.stderr" >&2
            exit 1
        fi
    done
done

python3 - "$OUT" "$RUNS" "$CHECK_LOGITS" <<'PY' | tee "$OUT/report.txt"
import sys, re, csv, math, struct, array, statistics as st
from pathlib import Path
from collections import defaultdict
out, runs, check_logits = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
budgets = [256,8,16,32]
def pct(v,p):
    if not v: return float("nan")
    v=sorted(v); k=(len(v)-1)*p; lo=int(k); hi=min(lo+1,len(v)-1)
    return v[lo]+(v[hi]-v[lo])*(k-lo)
def mean(v): return st.mean(v) if v else float("nan")
rows=[]; ref=None; ref_text=None; failures=[]
for budget in budgets:
    for r in range(1,runs+1):
        tag=out/f"budget-{budget}-run-{r}"
        stderr=Path(str(tag)+".stderr").read_text()
        stdout=Path(str(tag)+".stdout").read_text(errors="replace")
        elapsed,rss=map(float,Path(str(tag)+".time").read_text().split())
        batches=[]; tokens=defaultdict(list); times=defaultdict(list); generation=None
        for line in stderr.splitlines():
            p=line.split()
            if not p: continue
            if p[0]=="BENCH_BATCH": batches.append(tuple(map(int,p[1:])))
            elif p[0]=="BENCH_TOKEN":
                rid,idx,tok=map(int,p[1:4])
                if idx!=len(tokens[rid]): failures.append(f"{tag.name}: noncontiguous sampling index")
                tokens[rid].append(tok)
                if tok not in (151643,151645): times[rid].append(float(p[4]))
            elif p[0]=="BENCH_GENERATION": generation=float(p[1])
            elif p[0]=="BENCH_ERROR": failures.append(f"{tag.name}: {line}")
        retired=set(map(int,re.findall(r"\[retire\] request (\d+)",stdout)))
        admitted=set(map(int,re.findall(r"\[admit\] request (\d+)",stdout)))
        if not batches or not tokens or not generation or admitted!=retired or admitted!=set(tokens):
            raise SystemExit(f"Incomplete run: {tag}")
        if any(n>budget or n!=p+d or n==0 for n,p,d,_ in batches):
            failures.append(f"{tag.name}: invalid budget")
        text={int(k):v for k,v in re.findall(r"^Request (\d+): ([\s\S]*?)(?=\n\[retire\]|\Z)",stdout,re.M)}
        if ref is None: ref=dict(tokens);ref_text=text
        match=dict(tokens)==ref and text==ref_text
        if not match: failures.append(f"{tag.name}: token IDs or decoded text differ from 256 reference")
        count=sum(map(len,times.values()))
        first=[ts[0] for ts in times.values() if ts]
        gaps=[b-a for ts in times.values() for a,b in zip(ts,ts[1:])]
        tpot=[(ts[-1]-ts[0])/(len(ts)-1) for ts in times.values() if len(ts)>1]
        mixed=sum(bool(p and d) for _,p,d,_ in batches)
        partial=sum(bool(x) for *_,x in batches)
        row=dict(budget=budget,run=r,wall_s=elapsed,generation_s=generation,
                 output_tokens=count,tokens_per_s=count/generation,
                 ttft_mean_ms=mean(first)*1000,ttft_p95_ms=pct(first,.95)*1000,
                 tpot_mean_ms=mean(tpot)*1000,itl_p95_ms=pct(gaps,.95)*1000,
                 peak_rss_mib=rss/1024,steps=len(batches),mixed_steps=mixed,
                 partial_steps=partial,max_batch=max(n for n,*_ in batches),
                 matches_reference=match)
        rows.append(row)
        with (out/f"{tag.name}-tokens.txt").open("w") as f:
            for rid,ids in sorted(tokens.items()): print(rid, *ids, file=f)
        with (out/f"{tag.name}-latency.csv").open("w") as f:
            w=csv.writer(f);w.writerow(["request_id","output_index","seconds_since_generation_start","itl_seconds"])
            for rid,ts in sorted(times.items()):
                for i,t in enumerate(ts): w.writerow([rid,i,t,t-ts[i-1] if i else ""])
with (out/"summary.csv").open("w") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print("Median across runs (TTFT from generation start includes queue wait; throughput excludes model loading)")
print(f"{'budget':>6} {'wall s':>9} {'gen s':>9} {'tok/s':>7} {'TTFT ms':>10} {'TPOT ms':>10} {'ITL p95 ms':>12} {'RSS MiB':>9} {'mixed':>7} {'partial':>7} {'IDs/text':>9}")
for b in budgets:
    rr=[x for x in rows if x["budget"]==b]
    med=lambda k:st.median(x[k] for x in rr)
    print(f"{b:6} {med('wall_s'):9.3f} {med('generation_s'):9.3f} {med('tokens_per_s'):7.2f} {med('ttft_mean_ms'):10.1f} {med('tpot_mean_ms'):10.1f} {med('itl_p95_ms'):12.1f} {med('peak_rss_mib'):9.1f} {med('mixed_steps'):7.0f} {med('partial_steps'):7.0f} {'PASS' if all(x['matches_reference'] for x in rr) else 'FAIL':>9}")
if any(x["partial_steps"] for x in rows if x["budget"]==256):
    print("NOTE: budget 256 also chunks this workload; it is a reference, not an unchunked baseline.")
if not any(x["mixed_steps"] for x in rows):
    failures.append("No mixed prefill/decode steps observed: workload did not exercise that path.")
if not any(x["partial_steps"] for x in rows):
    failures.append("No partial prefill steps observed: workload did not exercise chunking.")
if check_logits:
    def index(path):
        d={}
        with path.open("rb") as f:
            while h:=f.read(12):
                if len(h)!=12: raise ValueError("Truncated logit header")
                rid,idx,n=struct.unpack("=III",h)
                key=(rid,idx)
                if key in d: raise ValueError("Duplicate logit row")
                d[key]=(f.tell(),n);f.seek(n*4,1)
            if f.tell()!=path.stat().st_size: raise ValueError("Truncated logit data")
        return d
    base=out/"budget-256-run-1.logits.bin"; ix=index(base)
    for b in budgets[1:]:
        path=out/f"budget-{b}-run-1.logits.bin"; iy=index(path)
        if ix.keys()!=iy.keys():
            failures.append(f"budget {b}: logit row keys differ")
            continue
        maximum=0.; ss=0.; count=0
        with base.open("rb") as a,path.open("rb") as c:
            for k,(offset,n) in ix.items():
                offset2,n2=iy[k]
                if n!=n2: raise ValueError("Vocab mismatch")
                a.seek(offset);c.seek(offset2)
                x=array.array("f");y=array.array("f")
                x.fromfile(a,n);y.fromfile(c,n)
                for v,w in zip(x,y):
                    d=abs(v-w);maximum=max(maximum,d);ss+=d*d
                count+=n
        print(f"budget {b}: max logit error={maximum:.8g}, RMSE={math.sqrt(ss/count):.8g}")
        if maximum > 1e-3:
            failures.append(f"budget {b}: logit max error exceeds 1e-3")
    print("Logit dump overhead is included in run 1 timings; run without CHECK_LOGITS for clean timing.")
print("Budget, decode priority, share fairness, causal positions, cache lengths and finite sampled logits: checked by every run.")
if failures:
    print("FAIL/WARN:")
    for f in failures: print(" -",f)
    sys.exit(1)
print("PASS: all runs completed, mixed/chunked paths exercised, output IDs/text match reference.")
PY
echo "Results: $OUT/report.txt and $OUT/summary.csv"
