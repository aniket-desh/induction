#!/usr/bin/env bash
# Run pythia.run over all 154 checkpoints of one model, one process per GPU slot; run from induction/.
#   bash pythia/run_shards.sh MODEL OUT NPROC LOGDIR [extra pythia.run args]
# MODEL is a Hub name (EleutherAI/pythia-160m). Each shard writes LOGDIR/<tag>_shard<i>.log; a failed checkpoint is
# logged and skipped, and the script exits nonzero if any shard reported a failure. Rerunning resumes (DONE files).
# Processes take checkpoints by claim files (run.py --claim, common.claim_next), so a slow GPU does fewer of them;
# claims left by an earlier pass (a crash or a failed step) are deleted first, so a rerun retries those steps.
# If OUT/STEPS exists, its comma-separated list replaces "all" (used for the coarse seeds 5-9 under the budget cap).
set -euo pipefail
MODEL=$1; OUT=$2; N=$3; LOG=$4; shift 4
STEPS=all; [ -f "$OUT/STEPS" ] && STEPS=$(tr -d ' \n' < "$OUT/STEPS")
TAG=$(basename "$MODEL")
NG=$(nvidia-smi -L | wc -l)
T=$(( ${ORCH_CPUS:-8} / N )); [ "$T" -ge 1 ] || T=1
find "$OUT" -mindepth 2 -maxdepth 2 -name CLAIM -delete 2>/dev/null || true
pids=()
for i in $(seq 0 $((N - 1))); do
  CUDA_VISIBLE_DEVICES=$(( i % NG )) OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T \
    python3 -m pythia.run --model "$MODEL" --manifest results/pythia/manifest --out "$OUT" --steps "$STEPS" \
      --shard $i/$N --claim "$@" > "$LOG/${TAG}_shard$i.log" 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait $p || rc=1; done
echo "$TAG: checkpoints done: $(ls "$OUT"/*/DONE 2>/dev/null | wc -l) (steps: $STEPS)"
exit $rc
