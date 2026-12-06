# Smoke test of the measurement chain the full runs use: pythia.run --ckpt_root on released and replica steps
# 0 and 64 (timing per checkpoint, primary cells, 8192 families), then dense.agree and dense.order on them.
set -euo pipefail
E=/workspace/persistence/$EXP_DIR
W=/root/dense
cd /workspace/persistence/induction
MAN=results/pythia/manifest
(cd $MAN && sha256sum -c SHA256SUMS)
i=0; pids=()
for spec in "released 0" "released 64" "runs/pilot-pythia 0" "runs/pilot-pythia 64"; do
  set -- $spec
  root=$W/$1; out=$W/meas_smoke/$(basename $1)
  ( time CUDA_VISIBLE_DEVICES=$i python3 -m pythia.run --ckpt_root $root --model $(basename $1) --manifest $MAN --out $out \
      --steps $2 --cells primary --n_primary 8192 --slot_steps '' ) > $E/smoke_measure_$i.log 2>&1 &
  pids+=($!); i=$((i + 1))
done
for p in "${pids[@]}"; do wait $p; done
tail -n 3 $E/smoke_measure_*.log
python3 -m dense.agree --rep $W/meas_smoke/pilot-pythia --rel $W/meas_smoke/released --manifest $MAN --out $E/smoke_agree.json 2>&1 | tee $E/smoke_agree.log
python3 -m dense.order --meas $W/meas_smoke/pilot-pythia --manifest $MAN --lstar 3 --out $E/smoke_order.json 2>&1 | tail -5 | tee $E/smoke_order.log
