#!/usr/bin/env bash
# P7 pilot: four GPU slots in parallel, run from induction/. Usage: bash scale_pilot.sh EXP_DIR
set -euo pipefail
E=$1
M=results/pythia/manifest
R=runs/pythia-scale-pilot
T=$(( ${ORCH_CPUS:-16} / 4 ))
slot() {  # gpu, log, commands...
  local g=$1 log=$2; shift 2
  ( export CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T; set -e; "$@" ) > $E/$log 2>&1
}
timing() {  # model tag n_primary tf32
  python3 -m pythia.run --model EleutherAI/$1 --manifest $M --out $R/$2 --steps 143000 --cells primary \
    --n_primary $3 --spectra_cells primary --jack_eig 0 --tf32 $4
}
chk() { mkdir -p $E/checks_$1; python3 -m pythia.checks --manifest $M --out $E/checks_$1 --model EleutherAI/$1 --skip_structure ${2:-1}; }
slot 0 gpu0.log bash -c "$(declare -f chk timing); M=$M R=$R E=$E; chk pythia-160m 0 && timing pythia-160m 160m_fp32 8192 0 && timing pythia-160m 160m_tf32 8192 1 && chk pythia-160m-deduped" &
p0=$!
slot 1 gpu1.log bash -c "$(declare -f chk timing); M=$M R=$R E=$E; chk pythia-410m && timing pythia-410m 410m_fp32 8192 0 && timing pythia-410m 410m_tf32 8192 1 && chk pythia-410m-deduped" &
p1=$!
slot 2 gpu2.log bash -c "$(declare -f chk timing); M=$M R=$R E=$E; chk pythia-1b && timing pythia-1b 1b_tf32 16384 1 && timing pythia-1b 1b_fp32 16384 0 && chk pythia-1b-deduped" &
p2=$!
slot 3 gpu3.log bash -c "$(declare -f chk timing); M=$M R=$R E=$E; chk pythia-70m-deduped && chk pythia-70m-seed1 && timing pythia-70m-deduped 70md_fp32 8192 0 && python3 -m pythia.run --model EleutherAI/pythia-70m-deduped --manifest $M --out $R/70md_all --steps 143000 --cells all --spectra_cells all --jack_eig 1" &
p3=$!
rc=0
for p in $p0 $p1 $p2 $p3; do wait $p || rc=1; done
for m in 160m 410m 1b; do
  [ -d $R/${m}_fp32/step143000 ] && [ -d $R/${m}_tf32/step143000 ] && \
    python3 $E/compare_tf32.py $R/${m}_fp32/step143000 $R/${m}_tf32/step143000 > $E/tf32_compare_$m.json || true
done
for d in $R/*/step143000; do echo "$d $(python3 -c "import json;d=json.load(open('$d/info.json'));print(sum(v for k,v in d['timing_s'].items() if '/' not in k), d['batch_tokens'], d['tf32'])")"; done > $E/timing.txt
exit $rc
