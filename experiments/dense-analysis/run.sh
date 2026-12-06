set -euo pipefail
export E=/workspace/persistence/$EXP_DIR
G=/workspace-global/induction-dense
cd /workspace/persistence/induction
pip freeze > $E/pip_freeze.txt
(cd results/pythia/manifest && sha256sum -c SHA256SUMS) | tee $E/manifest_check.log
for r in main seed1 seed2 perm released; do echo "$r: $(ls $G/meas/$r/*/DONE | wc -l) measured checkpoints"; done | tee $E/inputs.log
python3 - <<'PY' | tee $E/lstar.log
import json, os, numpy as np
cell = "random_decoy-first_q128_d32"
p = "experiments/pythia70m-main/summary/patch.npz"
if os.path.exists(p):
    l, src = json.loads(str(np.load(p)["lstar"]))[cell], "pythia70m-main summary (select split, step 143000)"
else:
    P = np.load("experiments/dense-main/summary_main/patch.npz")
    sel = P[f"{cell}/select"][-1, 2, :-1, 3, 0]          # last step, edge, layers 0..L-1, comp m-c, mean
    l, src = int(np.argmax(sel)), "fallback: dense-main step 4096 select-split argmax (pythia70m-main summary absent)"
json.dump(dict(lstar=int(l), source=src), open(os.environ["E"] + "/lstar.json", "w"))
print(l, src)
PY
L=$(python3 -c "import json; print(json.load(open('$E/lstar.json'))['lstar'])")
for r in main seed1 seed2 perm; do
  python3 -m dense.agree --rep $G/meas/$r --rel $G/meas/released --manifest results/pythia/manifest --out $E/agreement_$r.json 2>&1 | tee $E/agreement_$r.log
  python3 -m dense.order --meas $G/meas/$r --manifest results/pythia/manifest --lstar $L --out $E/order_$r.json 2>&1 | tee $E/order_$r.log
done
python3 -m dense.usability --compare "experiments/dense-{run}/compare_{run}.json" --agreement "$E/agreement_{run}.json" --out $E/usability.json 2>&1 | tee $E/usability.log
