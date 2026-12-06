#!/usr/bin/env bash
# Work queue over GPUs: every task is one (stage, checkpoint) pair; each GPU slot claims the next unclaimed task
# with an atomic mkdir and runs it. P5 tasks (long) are listed first, then P6 tasks with steps <= 10000 first.
#   bash run_queue.sh EXP_DIR NSLOTS SOURCE OUTROOT [extra patch.run args]      (run from induction/)
set -euo pipefail
E=$1; N=$2; SRC=$3; OUT=$4; shift 4
NG=$(nvidia-smi -L | wc -l)
T=$(( ${ORCH_CPUS:-8} / N )); [ "$T" -ge 1 ] || T=1
P5="0 128 256 512 1000 2000 3000 4000 8000 16000 64000 143000"
P6=$(python3 -c "
from pythia.common import checkpoint_steps
s = checkpoint_steps(); print(' '.join(map(str, [x for x in s if x <= 10000] + [x for x in s if x > 10000])))")
TASKS="$(for s in $P5; do echo p5_$s; done) $(for s in $P6; do echo p6_$s; done)"
mkdir -p $OUT/claims
worker() {
  local i=$1; shift
  for t in $TASKS; do
    local what=${t%%_*} step=${t#*_}
    [ -e $OUT/$what/step$step/DONE ] && continue
    mkdir $OUT/claims/$t 2>/dev/null || continue
    CUDA_VISIBLE_DEVICES=$(( i % NG )) OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T \
      python3 -m patch.run --what $what --source $SRC --manifest results/pythia/manifest \
        --out $OUT/$what --steps $step "$@" >> $E/queue_slot$i.log 2>&1 \
      || echo "task $t FAILED (slot $i)" >> $E/queue_failed.txt
    echo "$(ls $OUT/p5/*/DONE 2>/dev/null | wc -l)/12 P5, $(ls $OUT/p6/*/DONE 2>/dev/null | wc -l)/154 P6 checkpoints done" > ${ORCH_PROGRESS:-/dev/null}
  done
}
pids=()
for i in $(seq 0 $((N - 1))); do worker $i "$@" & pids+=($!); done
for p in "${pids[@]}"; do wait $p; done
n5=$(ls $OUT/p5/*/DONE 2>/dev/null | wc -l); n6=$(ls $OUT/p6/*/DONE 2>/dev/null | wc -l)
echo "done: $n5/12 P5, $n6/154 P6"
[ "$n5" -eq 12 ] && [ "$n6" -eq 154 ]
