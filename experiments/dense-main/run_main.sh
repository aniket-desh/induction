set -euo pipefail
E=/workspace/persistence/$EXP_DIR
cd /workspace/persistence/induction
pip install -q --break-system-packages -r dense/requirements.txt
pip freeze > $E/pip_freeze.txt; nvidia-smi > $E/nvidia_smi.txt
(cd results/pythia/manifest && sha256sum -c SHA256SUMS) | tee $E/manifest_check.log
bash dense/run_full.sh $E main released pythia 1
