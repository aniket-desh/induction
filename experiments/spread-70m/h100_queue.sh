#!/bin/bash
# Second worker (amendment 1): runs the steps listed in LIST (comma-separated, in the order to run them: the steps
# neither worker had done, from the end of the A40's order), split over NP runner processes on one GPU (process i
# takes every NP-th step), each keeping the listed order (--order given). Steps with DONE are skipped.
#   bash h100_queue.sh $E NP LIST
set -uo pipefail
E=$1; NP=${2:-3}; LIST=$3
read -ra S <<< "$(tr ',' ' ' < $LIST)"
export OMP_NUM_THREADS=$(( ${ORCH_CPUS:-6} / NP ))
for ((i = 0; i < NP; i++)); do
  L=$(for ((j = i; j < ${#S[@]}; j += NP)); do printf "%s," "${S[$j]}"; done)
  echo "process $i: ${L%,}"
  ORCH_PROGRESS=/dev/null python3 -m spread.run --out runs/spread-70m --order given --steps "${L%,}" 2>&1 \
    | grep -v --line-buffered Warning >> $E/h100_run_$i.log &
done
wait
