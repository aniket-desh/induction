# The step-64 decision rule re-applied with every run in the adopted configuration (micro-batch 32, original
# per-micro-batch gradient scale): the two shifted-data controls rerun the same way.
set -euo pipefail
E=/workspace/persistence/$EXP_DIR
W=/root/dense
cd /workspace/persistence/induction
NG=$(nvidia-smi -L | wc -l)
export OMP_NUM_THREADS=$(( ${ORCH_CPUS:-8} / NG > 0 ? ${ORCH_CPUS:-8} / NG : 1 ))
T="torchrun --standalone --nproc_per_node $NG -m dense.train --data $W/data/train_rows_u4200.bin --init released:$W/released/step0 --updates 64 --save 0,1,2,3,4,8,16,32,48,64 --micro 32 --match_grad_scale 1"
( time $T --order offset:1    --out $W/runs/pilot-m32match-offset1 ) 2>&1 | tee $E/train_m32match_offset1.log
( time $T --order offset:2000 --out $W/runs/pilot-m32match-offset2000 ) 2>&1 | tee $E/train_m32match_offset2000.log
( time $T --order pythia --micro 16 --out $W/runs/pilot-m16match ) 2>&1 | tee $E/train_m16match.log
C="python3 -m dense.validate compare --val $W/data/val_rows_512.npy --steps 0,1,2,4,8,16,32,64"
for r in m32match-offset1 m32match-offset2000 m16match; do
  cp $W/runs/pilot-$r/train_log.jsonl $E/train_log_$r.jsonl
  $C --replica $W/runs/pilot-$r --released $W/released --out $E/compare_$r.json 2>&1 | tee $E/compare_$r.log
done
python3 -m dense.fetch copy $W/runs --out /workspace-global/induction-dense/runs
