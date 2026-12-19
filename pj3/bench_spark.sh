#!/usr/bin/env bash
# bench_spark.sh - PJ3 inverted-index benchmark matrix.
# docs: 1K/10K/100K/1M  x  master: local[1/2/4/8]
# Produces results_pj3.csv with raw runs + a # summary_median section.
set -eo pipefail
cd "$(dirname "$0")"

ENV=/data/xyh/conda_envs/pj_spark
export JAVA_HOME="$ENV"
source /home/user/miniconda3/etc/profile.d/conda.sh
conda activate "$ENV"
export PATH="$ENV/bin:$PATH"
export PYSPARK_PYTHON="$ENV/bin/python"
export PYSPARK_DRIVER_PYTHON="$ENV/bin/python"

SIZES=(1000 10000 100000 1000000)
WORKERS=(1 2 4 8)
OUT=results_pj3.csv
RAW=data/.raw_bench.tmp
: > "$RAW"

for n in "${SIZES[@]}"; do
  gen_file="data/bench_${n}.txt"
  if [ ! -s "$gen_file" ]; then
    echo "== generating ${n} docs =="
    python spark_inverted_index.py --gen "$n" --gen-file "$gen_file" --gen-only
  fi

  runs=3
  if [ "$n" -ge 1000000 ]; then runs=1; elif [ "$n" -ge 100000 ]; then runs=2; fi

  for w in "${WORKERS[@]}"; do
    for r in $(seq 1 "$runs"); do
      out_line=$(python spark_inverted_index.py --input "$gen_file" --master "local[$w]" --docs "$n" --no-output 2>>"data/.spark_run.log")
      t=$(printf '%s\n' "$out_line" | sed -n 's/.*time_ms=\([0-9.]*\).*/\1/p')
      if [ -z "$t" ]; then
        echo "ERROR: could not parse time from: $out_line" >&2
        tail -40 data/.spark_run.log >&2
        exit 1
      fi
      echo "$n,$w,$t,$r" >> "$RAW"
      echo "$out_line"
    done
  done
done

python - "$RAW" "$OUT" <<'PY'
import sys
import statistics

raw, out = sys.argv[1], sys.argv[2]
rows = []
with open(raw) as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        n, w, t, r = line.split(",")
        rows.append((int(n), int(w), float(t), int(r)))

baselines = {}
for n in sorted({r[0] for r in rows}):
    ts = [r[2] for r in rows if r[0] == n and r[1] == 1]
    baselines[n] = statistics.median(ts)

with open(out, "w") as f:
    f.write("docs,workers,time_ms,run,speedup_vs_1\n")
    for n, w, t, r in rows:
        f.write(f"{n},{w},{t:.3f},{r},{baselines[n] / t:.3f}\n")
    f.write("\n# summary_median\n")
    f.write("docs,workers,median_time_ms,speedup_vs_1\n")
    for n in sorted({r[0] for r in rows}):
        for w in sorted({r[1] for r in rows if r[0] == n}):
            ts = [r[2] for r in rows if r[0] == n and r[1] == w]
            med = statistics.median(ts)
            f.write(f"{n},{w},{med:.3f},{baselines[n] / med:.3f}\n")
print("wrote", out)
PY
rm -f "$RAW"
echo "DONE results_pj3.csv"
