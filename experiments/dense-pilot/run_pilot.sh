set -euo pipefail
E=/workspace/persistence/$EXP_DIR
G=/workspace-global/induction-dense
W=/root/dense
cd /workspace/persistence/induction
export TOKENIZERS_PARALLELISM=false
pip install -q --break-system-packages -r dense/requirements.txt
pip freeze > $E/pip_freeze.txt; nvidia-smi > $E/nvidia_smi.txt
python3 dense/common.py | tee $E/common_check.log
( time python3 -m dense.fetch data --out $W/data --updates 4200 ) 2>&1 | tee $E/fetch_data.log
( time python3 -m dense.fetch val --out $W/data --rows 512 ) 2>&1 | tee $E/fetch_val.log
( time python3 -m dense.fetch released --out $W/released --steps 0,1,2,4,8,16,32,64,128,256,512,1000,2000,3000,4000 ) 2>&1 | tee $E/fetch_released.log
cp $W/data/*.json $E/
python3 -m dense.validate weights --released $W/released --out $E/weights.json 2>&1 | tee $E/weights.log
python3 -m dense.validate order --released $W/released --data $W/data/train_rows_u4200.bin --steps 1000,2000,3000 --out $E/order.json 2>&1 | tee $E/order.log
NG=$(nvidia-smi -L | wc -l)
export OMP_NUM_THREADS=$(( ${ORCH_CPUS:-8} / NG > 0 ? ${ORCH_CPUS:-8} / NG : 1 ))
T="torchrun --standalone --nproc_per_node $NG -m dense.train --data $W/data/train_rows_u4200.bin --init released:$W/released/step0 --updates 64 --save 0,1,2,3,4,8,16,32,48,64"
( time $T --micro 16 --order pythia      --out $W/runs/pilot-pythia ) 2>&1 | tee $E/train_pythia.log
( time $T --micro 8  --order pythia      --out $W/runs/pilot-pythia-micro8 ) 2>&1 | tee $E/train_pythia_micro8.log
( time $T --micro 16 --order offset:1    --out $W/runs/pilot-offset1 ) 2>&1 | tee $E/train_offset1.log
( time $T --micro 16 --order offset:2000 --out $W/runs/pilot-offset2000 ) 2>&1 | tee $E/train_offset2000.log
( time torchrun --standalone --nproc_per_node $NG -m dense.train --data $W/data/train_rows_u4200.bin --init released:$W/released/step0 --micro 16 --order pythia --updates 24 --compile 1 --no_save_after -1 --out /root/timing-compile ) 2>&1 | tee $E/train_compile.log || echo "compile run failed" | tee -a $E/train_compile.log
for r in pythia pythia-micro8 offset1 offset2000; do cp $W/runs/pilot-$r/train_log.jsonl $E/train_log_$r.jsonl; done
cp /root/timing-compile/train_log.jsonl $E/train_log_compile.jsonl || true
C="python3 -m dense.validate compare --val $W/data/val_rows_512.npy --steps 0,1,2,4,8,16,32,64"
for r in pythia pythia-micro8 offset1 offset2000; do
  $C --replica $W/runs/pilot-$r --released $W/released --out $E/compare_$r.json 2>&1 | tee $E/compare_$r.log
done
$C --replica $W/runs/pilot-pythia --released $W/runs/pilot-pythia-micro8 --out $E/compare_pythia_vs_micro8.json 2>&1 | tee $E/compare_pythia_vs_micro8.log
python3 -m dense.fetch copy $W/data --out $G/data
python3 -m dense.fetch copy $W/released --out $G/released
python3 -m dense.fetch copy $W/runs --out $G/runs
du -sh $G/* > $E/global_sizes.txt
