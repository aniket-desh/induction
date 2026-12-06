#!/usr/bin/env bash
# One dense replica run end to end on one worker, run from induction/:
#   bash dense/run_full.sh EXP_DIR RUN INIT ORDER [MEASURE_RELEASED]
# RUN: name (folder under runs/ and meas/); INIT: released | seed:N; ORDER: pythia | perm:SEED.
# 1. copy inputs from the global volume to container disk (the volume refuses renames, so nothing is written to it
#    except by `fetch.py copy`);
# 2. train 4096 iterations on all GPUs, while a background loop copies finished checkpoints (DONE present) to
#    $G/runs/RUN every 5 minutes;
# 3. run ind-core's P2-P4 pipeline (pythia.run --ckpt_root) on the primary cells at every saved
#    checkpoint, one process per GPU, sharded; with MEASURE_RELEASED=1 also on the released checkpoints <= 4000;
#    Right after training: held-out loss and parameter distance against the released checkpoints <= 4000
#    (dense/validate.py compare).
# 4. pythia.analyze summaries into EXP_DIR/summary_RUN (and summary_released); replica-vs-released agreement on
#    behaviour and spectra at the released steps (dense/agree.py, only with MEASURE_RELEASED=1; for the other runs
#    it runs in the separate cross-run analysis once the released measurements are on the global volume);
# 5. copy checkpoints and per-checkpoint measurements to the global volume.
set -euo pipefail
E=$1; RUN=$2; INIT=$3; ORDER=$4; MREL=${5:-0}
G=/workspace-global/induction-dense
W=/root/dense
MAN=results/pythia/manifest
NG=$(nvidia-smi -L | wc -l)
T=$(( ${ORCH_CPUS:-8} / NG )); [ "$T" -ge 1 ] || T=1
export OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T TOKENIZERS_PARALLELISM=false
mkdir -p $W/data $W/released $W/runs $W/meas
prog() { [ -n "${ORCH_PROGRESS:-}" ] && echo "$RUN: $*" > "$ORCH_PROGRESS" || true; }

prog "copying inputs"
[ -f $W/data/train_rows_u4200.bin ] || cp $G/data/train_rows_u4200.bin $W/data/
cp $G/data/val_rows_512.npy $W/data/
python3 - <<EOF
import json, sys; sys.path.insert(0, ".")
from dense.fetch import sha256
rec = json.load(open("$G/data/train_rows_u4200.bin.json"))
assert sha256("$W/data/train_rows_u4200.bin") == rec["sha256"], "training rows corrupted in copy"
print("training rows sha256 ok")
EOF
python3 -m dense.fetch copy $G/released --out $W/released > /dev/null
if [ "$INIT" = released ]; then INIT_ARG=released:$W/released/step0; else INIT_ARG=$INIT; fi

prog "training"
SAVES=$(python3 -c "from dense.common import save_steps; print(','.join(map(str, save_steps(4096))))")
rm -f $W/stop_sync
# Background copy to the global volume. A training checkpoint is copied only once it can no longer be rewritten:
# its step is <= the last resume point (resume_it.json) or training has finished, so a resume after a crash never
# leaves two trajectories mixed on the volume. Measurement folders are copied once they have DONE.
sync_once() {
  local rit=-1
  [ -f $W/runs/$RUN/resume_it.json ] && rit=$(python3 -c "import json; print(json.load(open('$W/runs/$RUN/resume_it.json'))['it'])")
  [ -f $W/runs/$RUN/TRAIN_DONE ] && rit=999999
  for d in $W/runs/$RUN/step*; do
    [ -d $d ] || continue
    n=$(basename $d); n=${n#step}
    if [ -f $d/DONE ] && [ $n -le $rit ] && [ ! -f $G/runs/$RUN/step$n/DONE ]; then
      python3 -m dense.fetch copy $d --out $G/runs/$RUN/step$n > /dev/null
    fi
  done
  for d in $W/meas/*/step*; do
    [ -d $d ] || continue
    r=$(basename $(dirname $d))
    if [ -f $d/DONE ] && [ ! -f $G/meas/$r/$(basename $d)/DONE ]; then
      python3 -m dense.fetch copy $d --out $G/meas/$r/$(basename $d) > /dev/null
    fi
  done
}
( while [ ! -f $W/stop_sync ]; do
    sync_once || true
    for k in $(seq 30); do [ -f $W/stop_sync ] && break; sleep 10; done
  done ) &
SYNC=$!
torchrun --standalone --nproc_per_node $NG -m dense.train --data $W/data/train_rows_u4200.bin --init $INIT_ARG \
  --config_dir $W/released/step0 --order $ORDER --updates 4096 --micro ${MICRO:-32} --match_grad_scale ${MATCH:-1} --out $W/runs/$RUN 2>&1 | tee -a $E/train_$RUN.log
cp $W/runs/$RUN/train_log.jsonl $E/train_log_$RUN.jsonl
cp $W/runs/$RUN/run.json $E/run_$RUN.json
prog "held-out loss and parameters at the released steps"
python3 -m dense.validate compare --replica $W/runs/$RUN --released $W/released --val $W/data/val_rows_512.npy \
  --steps 0,1,2,4,8,16,32,64,128,256,512,1000,2000,3000,4000 --out $E/compare_$RUN.json 2>&1 | tee $E/compare_$RUN.log

measure() {   # measure ROOT OUT STEPS
  local root=$1 out=$2 steps=$3 pids=() rc=0
  for i in $(seq 0 $((NG - 1))); do
    CUDA_VISIBLE_DEVICES=$i python3 -m pythia.run --ckpt_root $root --model $(basename $out) --manifest $MAN --out $out \
      --steps $steps --cells primary --n_primary 8192 --slot_steps '' --shard $i/$NG > $E/measure_$(basename $out)_$i.log 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p || rc=1; done
  return $rc
}
prog "measuring"
if [ "$MREL" = 1 ]; then      # released checkpoints first: the validation reference
  REL=0,1,2,4,8,16,32,64,128,256,512,1000,2000,3000,4000
  measure $W/released $W/meas/released $REL || echo "measure: some released steps failed; continuing"
  python3 -m pythia.analyze --run $W/meas/released --manifest $MAN --out $E/summary_released 2>&1 | tee $E/analyze_released.log
fi
measure $W/runs/$RUN $W/meas/$RUN $SAVES || echo "measure: some steps failed (see measure logs); continuing"
python3 -m pythia.analyze --run $W/meas/$RUN --manifest $MAN --out $E/summary_$RUN 2>&1 | tee $E/analyze_$RUN.log
if [ "$MREL" = 1 ]; then
  python3 -m dense.agree --rep $W/meas/$RUN --rel $W/meas/released --manifest $MAN \
    --out $E/agreement_$RUN.json 2>&1 | tee $E/agreement_$RUN.log
fi
prog "copying measurements"
touch $W/stop_sync; wait $SYNC || true
sync_once
python3 -m dense.fetch copy $W/runs/$RUN --out $G/runs/$RUN
python3 -m dense.fetch copy $W/meas --out $G/meas
du -sh $G/runs/$RUN $G/meas/* > $E/global_sizes_$RUN.txt
prog "done"
