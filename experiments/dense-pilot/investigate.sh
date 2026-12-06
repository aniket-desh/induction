# Recipe investigation after the step-64 decision rule failed (see Amendments): does matching the original's
# per-micro-batch fp16 gradient scale (micro-batch 32, backward of each micro-batch's own mean x loss scale)
# reduce the replica-to-released distance? Also reruns the replica-vs-replica floor with consistent rounding.
set -euo pipefail
E=/workspace/persistence/$EXP_DIR
W=/root/dense
cd /workspace/persistence/induction
NG=$(nvidia-smi -L | wc -l)
export OMP_NUM_THREADS=$(( ${ORCH_CPUS:-8} / NG > 0 ? ${ORCH_CPUS:-8} / NG : 1 ))
T="torchrun --standalone --nproc_per_node $NG -m dense.train --data $W/data/train_rows_u4200.bin --init released:$W/released/step0 --updates 64 --save 0,1,2,3,4,8,16,32,48,64 --order pythia"
( time $T --micro 32 --match_grad_scale 1 --out $W/runs/pilot-pythia-m32match ) 2>&1 | tee $E/train_pythia_m32match.log
( time $T --micro 32 --match_grad_scale 0 --out $W/runs/pilot-pythia-m32 ) 2>&1 | tee $E/train_pythia_m32.log
C="python3 -m dense.validate compare --val $W/data/val_rows_512.npy --steps 0,1,2,4,8,16,32,64"
for r in pythia-m32match pythia-m32; do
  cp $W/runs/pilot-$r/train_log.jsonl $E/train_log_$r.jsonl
  $C --replica $W/runs/pilot-$r --released $W/released --out $E/compare_$r.json 2>&1 | tee $E/compare_$r.log
done
$C --replica $W/runs/pilot-pythia --released $W/runs/pilot-pythia-micro8 --out $E/compare_pythia_vs_micro8.json 2>&1 | tee $E/compare_pythia_vs_micro8.log
$C --replica $W/runs/pilot-pythia-m32match --released $W/runs/pilot-pythia --out $E/compare_m32match_vs_pythia.json 2>&1 | tee $E/compare_m32match_vs_pythia.log
python3 -m dense.fetch copy $W/runs --out /workspace-global/induction-dense/runs
