#!/usr/bin/env bash
# patch-dense work queue (run from induction/): every task is (run, stage, spec, a few checkpoints); each GPU slot
# claims the next unclaimed task with an atomic mkdir. Claim tags are task line numbers, so tasks.txt must not be
# changed while a run is in progress (an amendment that cuts the other runs is made before their tasks start). Order: main P5, main P6, then the other runs' P5 and P6 (so a
# shortfall falls on the other runs, never main). No task is claimed after DEADLINE (epoch seconds), so the
# reduction and analysis always run inside the time cap; unfinished tasks are listed in missing_tasks.txt.
#   bash run_queue.sh EXP_DIR NSLOTS DEADLINE
set -euo pipefail
E=$1; N=$2; DEADLINE=$3
G=/workspace-global/induction-dense/runs
OUT=runs/patch-dense
NG=$(nvidia-smi -L | wc -l)
T=$(( ${ORCH_CPUS:-8} / N )); [ "$T" -ge 1 ] || T=1
python3 - > $E/tasks.txt <<'EOF'
# one line per task: run what spec stride select_only eval_only light steps(comma)
def chunks(xs, k):
    return [xs[i:i + k] for i in range(0, len(xs), k)]
P5_MAIN = sorted({256, 384, 1000, 1280, 1536, 2048} | set(range(512, 1025, 16)))
P6_MAIN = sorted({0, 1000} | set(range(256, 2049, 16)))
P5_OTHER = sorted({384, 1000, 1280, 1536} | set(range(512, 1025, 16)))
P6_OTHER = sorted({0, 1000} | set(range(384, 1537, 16)))
lines = []
def add(run, what, spec, stride, sel, ev, steps, k):
    for c in chunks(steps, k):
        lines.append(f"{run} {what} {spec} {stride} {sel} {ev} 0 {','.join(map(str, c))}")
add("main", "p5", "dense", 1, 0, 1, P5_MAIN, 2)            # eval families only: every P5 measure is read on eval
add("main", "p5", "clean", 1, 0, 1, [0, 64, 128, 192, 320], 5)   # early attention baseline (clean run only)
add("main", "p5", "dense_sel", 1, 1, 0, [4096], 1)         # select families: candidate-head rule
add("main", "p6", "full", 1, 0, 0, P6_MAIN, 4)
for r in ("seed1", "seed2", "perm"):
    add(r, "p5", "dense", 2, 0, 1, P5_OTHER, 2)
    add(r, "p5", "clean", 2, 0, 1, [0, 64, 128, 192, 256, 320], 6)
    add(r, "p5", "dense_sel", 1, 1, 0, [4096], 1)
for r in ("seed1", "seed2", "perm"):
    add(r, "p6", "full", 1, 0, 0, P6_OTHER, 4)
print("\n".join(lines))
EOF
NT=$(wc -l < $E/tasks.txt)
mkdir -p $OUT/claims
for d in $OUT/claims/t*; do if [ -d "$d" ] && [ ! -e "$d/ok" ]; then rm -rf "$d"; fi; done    # stale claims of an aborted launch
worker() {   # two passes: the second retries (once) any task that failed in the first
  local i=$1
  for pass in 1 2; do
    local n=0
    while read -r run what spec stride sel ev light steps; do
      n=$((n + 1))
      local tag=t$(printf %03d $n) claim
      local dir=$OUT/$run/$what; [ "$spec" = dense_sel ] && dir=$OUT/$run/p5sel; [ "$spec" = clean ] && dir=$OUT/$run/p5att
      if [ $pass = 1 ]; then claim=$OUT/claims/$tag; else
        [ -e $OUT/claims/$tag/ok ] || [ ! -e $OUT/claims/$tag/failed ] && continue; claim=$OUT/claims/$tag.retry; fi
      [ -e $claim ] && continue
      [ "$(date +%s)" -lt "$DEADLINE" ] || { echo "slot $i: deadline reached" >> $E/queue_slot$i.log; return 0; }
      mkdir $claim 2>/dev/null || continue
      if CUDA_VISIBLE_DEVICES=$(( i % NG )) OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T \
        python3 -m patch.run --what $what --source $G/$run --manifest results/pythia/manifest --out $dir \
          --steps $steps --p5_spec $spec --p5_cells primary --fam_stride $stride --p5_select_only $sel \
          --p5_eval_only $ev --p6_light $light < /dev/null >> $E/queue_slot$i.log 2>&1; then
        touch $OUT/claims/$tag/ok
      else
        touch $OUT/claims/$tag/failed; echo "task $tag ($run $what $steps) FAILED, pass $pass (slot $i)" >> $E/queue_failed.txt
      fi
      echo "$(ls -d $OUT/claims/t*/ok 2>/dev/null | wc -l)/$NT tasks done" > ${ORCH_PROGRESS:-/dev/null}
    done < $E/tasks.txt
  done
}
pids=()
for i in $(seq 0 $((N - 1))); do worker $i & pids+=($!); done
for p in "${pids[@]}"; do wait $p; done
n=0; : > $E/missing_tasks.txt
while read -r line; do n=$((n + 1)); [ -e $OUT/claims/t$(printf %03d $n)/ok ] || echo "$line" >> $E/missing_tasks.txt; done < $E/tasks.txt
echo "done: $(ls -d $OUT/claims/t*/ok 2>/dev/null | wc -l)/$NT tasks; missing: $(wc -l < $E/missing_tasks.txt)"
