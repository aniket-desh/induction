#!/usr/bin/env bash
# patch-dense job (run from the repo root with $EXP_DIR set): queue over all GPUs, then the reductions.
set -euo pipefail
E=$PWD/$EXP_DIR
cd induction
pip install -q --break-system-packages -r pythia/requirements.txt
pip freeze > $E/pip_freeze.txt
nvidia-smi > $E/nvidia_smi.txt
sha256sum patch/*.py pythia/*.py dense/*.py > $E/code_sha256.txt
DEADLINE=$(( $(date +%s) + 4*3600 + 600 ))          # no task is claimed after 4 h 10 min
bash $E/run_queue.sh $E $(nvidia-smi -L | wc -l) $DEADLINE 2>&1 | tee $E/run_queue.log
mkdir -p $E/summary
pids=()
for r in main seed1 seed2 perm; do
  W=1536; if [ $r = main ]; then W=2048; fi
  python3 -m patch.dense_curves --run runs/patch-dense/$r --meas /workspace-global/induction-dense/meas/$r \
    --manifest results/pythia/manifest --window $W --out $E/summary/curves_$r.npz > $E/curves_$r.log 2>&1 &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
du -sh runs/patch-dense/* > $E/output_size.txt
ls -la $E/summary
[ $fail = 0 ] || { echo 'a reduction failed: see curves_<run>.log'; exit 1; }
