---
name: dense-analysis
title: Cross-run analysis of the four dense Pythia-70M replica runs — usability against the released checkpoints and the order of changes
status: done
gpu: NVIDIA L40S,NVIDIA A40,NVIDIA RTX A6000,NVIDIA H100 80GB HBM3
count: 1
min_gpu_gb:
hours: 2
budget_usd: 10
disk_gb: 60
data:
secrets:
approved_utc: 2026-12-02T05:16:07Z
result: supported
finished_utc: 2026-12-02T06:12:53Z
writeup: induction/experiments/dense-main/README.md
---

# Cross-run analysis of the four dense replica runs

## Question

`dense-main` fixed, before any dense curve existed, how the four dense runs (`dense-main`, `dense-seed1`,
`dense-seed2`, `dense-perm`) are read: whether the replica is usable as a dense view of the released Pythia-70M
run (criteria (a)–(d)), and in which order I, Δmatch, Δcontrol, copy accuracy, the relative PR differences and the
source→query edge patch change (crossing times with jackknife intervals). This job computes those readings from
the per-checkpoint measurements on the global volume. It runs nothing new on a GPU; a GPU pod is used only
because worker images are built for it.

## Hypothesis

None beyond `dense-main`'s; this is the pre-registered analysis of its runs.

## Method

All rules and formulas are in `dense-main`'s "Fixed analysis choices" and the docstrings of `dense/agree.py`,
`dense/order.py`, `dense/usability.py`; nothing is chosen here.

- `dense.agree` for each run against the released checkpoints' measurements (`meas/released`, 15 steps): per-step
  Δmatch, Δcontrol, I, copy accuracy with paired bootstrap intervals; spectra with paired jackknife intervals.
- `dense.order` for each run with one ℓ*: the `lstar` of the primary cell in pythia70m-main's summary
  (`induction/experiments/pythia70m-main/summary/patch.npz`, select split, step 143000) if it exists in the code
  copy, otherwise the select-split argmax of match − control at step 4096 of `dense-main`'s summary, recorded in
  `lstar.json` with its source. Crossings (onset and half-rise), the 8 fixed pairs per cell and level, and a
  bootstrap SE of I's crossings as a check of the jackknife SE.
- `dense.usability` for (a)–(d) from the four `compare_<run>.json` files (written by each run right after training)
  and the agreement files.

## Inputs

`/workspace-global/induction-dense/meas/{main,seed1,seed2,perm,released}/step{N}/` (behaviour, spectra and patch
files per checkpoint, written by the four runs); the four runs' experiment folders in the code copy (their
`compare_<run>.json` and `summary_<run>/`), merged before launch; the committed prompt manifest.

## Commands

```bash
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
```

## Expected outputs

`$EXP_DIR/`: `agreement_<run>.json`, `order_<run>.json`, `usability.json`, `lstar.json`, logs (a few MB). The
figure and write-up are made on the coordinator from these and the runs' summaries.

## Controls

The released checkpoints (reference), and the three variability runs as calibration for criterion (d), as fixed
in `dense-main`.

## Success and failure criteria

Success: every command finishes and the three kinds of output exist for all four runs. A run with missing
checkpoints is analysed on what exists and the missing steps are listed (inputs.log). The scientific readings are
`dense-main`'s.

## Time and cost

Reads about 30 MB per checkpoint × 687 checkpoints from the global volume (~20 GB) and does numpy work:
estimated 20–40 min. Cap 2 h; worst case about $8 on the cheapest listed GPU type, H100 at most $9.

## If something fails

A crash: fix the script on the coordinator, push, rerun (each command is independent). Missing inputs: wait for the
run concerned, or analyse without it and say so in the write-up.

## Fixed rules

The analysis rules of `dense-main` are not changed. ℓ* comes from the source named above, decided before the order
analysis runs.

## Questions asked before launch

None: covered by the user's standing go-ahead (PLAN.md ground rule 2).

## Review

skipped: an analysis-only job that executes `dense-main`'s reviewed analysis rules (reviewed twice with the code in
`dense/order.py`, `dense/agree.py`); the only choice here, the source of ℓ*, is the one `dense-main` fixed.

## Amendments

## Outcome

Run 2026-12-02 05:16 UTC on one L40S, 44 min, about $0.80. Readings in [dense-main/README.md](../dense-main/README.md).
- All commands finished; agreement, order and usability outputs exist for all four runs; ℓ* = 3 from
  pythia70m-main's summary (the primary source).
