#!/usr/bin/env bash
# One pythia.run process per slot, sharding the 154 checkpoints; run from induction/.
#   bash run_main.sh EXP_DIR NPROC [extra pythia.run args]
set -euo pipefail
E=$1; N=$2; shift 2
NG=$(nvidia-smi -L | wc -l)
T=$(( ${ORCH_CPUS:-8} / N )); [ "$T" -ge 1 ] || T=1
pids=()
for i in $(seq 0 $((N - 1))); do
  CUDA_VISIBLE_DEVICES=$(( i % NG )) OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T \
    python3 -m pythia.run --model EleutherAI/pythia-70m --manifest results/pythia/manifest \
      --out runs/pythia70m-main --steps all --n_primary 8192 --n_other 1024 --shard $i/$N "$@" \
      > $E/run_shard$i.log 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait $p || rc=1; done
ls runs/pythia70m-main | grep -c step > /dev/null
echo "checkpoints done: $(ls runs/pythia70m-main/*/DONE | wc -l) of 154"
exit $rc
