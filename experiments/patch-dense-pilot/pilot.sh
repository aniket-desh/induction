#!/usr/bin/env bash
# patch-dense-pilot: six configurations, sequential on one GPU, timed. Run from the repo root with $EXP_DIR set.
set -euo pipefail
E=$PWD/$EXP_DIR
cd induction
pip install -q --break-system-packages -r pythia/requirements.txt
pip freeze > $E/pip_freeze.txt
nvidia-smi > $E/nvidia_smi.txt
sha256sum patch/*.py pythia/*.py > $E/code_sha256.txt
REL=/workspace-global/induction-dense/released
REP=/workspace-global/induction-dense/runs/main
O=runs/patch-dense-pilot
M="--manifest results/pythia/manifest"
: > $E/timings.txt
run() {   # tag source step args...
  local tag=$1 src=$2 step=$3; shift 3
  local t0=$(date +%s)
  python3 -m patch.run --source $src $M --out $O/$tag --steps $step "$@" 2>&1 | tee -a $E/pilot_$tag.log
  echo "$tag $(( $(date +%s) - t0 )) s" | tee -a $E/timings.txt
}
run p5_dense    $REL 1000 --what p5 --p5_spec dense --p5_cells primary
run p5_dense_s2 $REL 1000 --what p5 --p5_spec dense --p5_cells primary --fam_stride 2
run p5_sel      $REL 1000 --what p5 --p5_spec dense_sel --p5_cells primary --p5_select_only 1
run p6_nolight  $REL 1000 --what p6 --p6_light 0
run rep_p5      $REP 0    --what p5 --p5_spec dense --p5_cells primary --fam_stride 2
run rep_p6      $REP 0    --what p6 --p6_light 0
du -sh $O/* > $E/output_size.txt
