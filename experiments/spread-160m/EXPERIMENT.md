---
name: spread-160m
title: Key-dependent spread of a source-token swap through pythia-160m activations at all 154 checkpoints
status: draft
gpu: NVIDIA L40S,NVIDIA GeForce RTX 4090
count: 1
min_gpu_gb: 24
hours: 9
budget_usd: 10
disk_gb: 100
data:
secrets:
---

# Key-dependent spread of a source-token swap through pythia-160m activations at all 154 checkpoints

## Question

Stage C of `coordination/prompt-spread.md`, run because stage A (`experiments/spread-70m`) passed its gate. The same
measurement as stage A on `EleutherAI/pythia-160m`, to test one prediction: the site where Q at the query appears
moves with the layer that carries the source's value to the query. In pythia-160m that layer is 4 at the onset
(step 1000) and 5 at the end of training (`experiments/pythia-scaling/README.md`, "The 160M value pathway moves from
layer 4 to layer 5": value patch, match − control, at step 1000 almost all through layer 4; ℓ* = 5 at step 143000).

## Hypothesis

The jump layer (below) of Q at the query is 4 at step 1000 and 5 at step 143000, in both primary cells. Against it:
the same jump layer at both steps, or a jump layer other than 4 at step 1000.

## Method

Identical to stage A (`experiments/spread-70m/EXPERIMENT.md`, Method), with `--source EleutherAI/pythia-160m`: the
same manifest, cells (seven decoy-first q = 128 distance cells per filler at 1024 families, the two d = 32 primary
cells at 8192), all 154 checkpoints, float32 with TF32 off, observables, storage, normalisations, jackknife,
summary and figures. pythia-160m has 12 layers, so 14 sites (resid_pre_0, resid_post_0..11, ln_final). The code is
`induction/spread/` at this definition's commit (stage A's code plus the jump-layer output of `spread.analyze`).

- **Jump layer** (`spread.analyze`, fixed now): at the query, the increment of layer l is
  inc_l = Q(resid_post_l) − Q(resid_post_{l−1}) (Q(resid_pre_0) = 0 for l = 0), normalisation V (Q divided by
  V_m + V_c at each site). The jump layer is the argmax over l of the full-sample increments; its stability is the
  number of the 32 delete-one-block replicates with the same argmax. V rather than N: under N the increments grow
  with the residual norm through depth. This was seen before this definition on the stage-A CPU test (pythia-70m,
  32 families, step 1000): the jump layer under V is 3 (the 70m copying layer, 32 of 32 replicates), under N it is 5.
  The N version is reported beside it.
- The stage-A gate's site range ("from resid_post_3 on") is not reused here; for 160m the descriptive gate-style
  numbers (Q at the query against step 0 and Qnull at step 1000) are reported at every site.

## Inputs

The committed manifest and the 154 Hub revisions of `EleutherAI/pythia-160m` (about 650 MB each, downloaded per step,
prefetched one ahead, deleted after loading).

## Commands

From the project root on the worker. Step `timing`:

```bash
set -euo pipefail
E=$PWD/$EXP_DIR
cd induction
pip install -q --break-system-packages -r pythia/requirements.txt
pip freeze > $E/pip_freeze.txt; nvidia-smi > $E/nvidia_smi.txt
sha256sum spread/*.py patch/p6.py patch/run.py patch/ckpt.py pythia/*.py > $E/code_sha256.txt
echo "timing: steps 0, 1000, 143000" > $ORCH_PROGRESS
python3 -m spread.run --source EleutherAI/pythia-160m --out runs/spread-160m --steps 0,1000,143000 --bs 64 2>&1 \
    | grep -v --line-buffered Warning | tee $E/timing.log
python3 -m spread.checks --run runs/spread-160m --steps 0,1000,143000 --direct --source EleutherAI/pythia-160m \
    --out $E/checks_worker.json 2>&1 | tee $E/checks_worker.log
```

The driver projects the total cost from `timing.log` and stops if it passes $10 (or if the project's spend on this
plan would pass $18). Step `main`:

```bash
set -euo pipefail
E=$PWD/$EXP_DIR
cd induction
python3 -m spread.run --source EleutherAI/pythia-160m --out runs/spread-160m --steps all --bs 64 2>&1 \
    | grep -v --line-buffered Warning | tee $E/run.log
python3 -m spread.analyze --run runs/spread-160m --out $E/summary --checks $E/checks_worker.json 2>&1 | tee $E/analyze.log
du -sh runs/spread-160m $E/summary > $E/output_size.txt
```

On the coordinator: `python -m spread.plot --summary experiments/spread-160m/summary --out
experiments/spread-160m/figures --model pythia-160m --sites resid_post_3,resid_post_4,resid_post_5,resid_post_6`,
the write-up comparing with 70m.

## Expected outputs

As stage A: logs, `checks_worker.{json,log}`, `summary/` (under 30 MB; `gate.json` and `tables.md` are written by the
same code and read only descriptively here), `figures/`, `README.md`; `induction/runs/spread-160m/step<N>/`, about
45 MB per step, about 7 GB.

## Controls

As stage A: Qnull and step 0 as baselines; exact checks 1-4 on the worker at steps 0, 1000, 143000 (check 5 has no
160m reference); the CPU checks of stage A cover the code path. Q at the source is not read as induction.

## Success and failure criteria

The run succeeds if every exact check passes and the 154 checkpoints and the summary are produced (missing
checkpoints listed). If a check fails, the run stops and the failure is written up.
Prediction: **supported** if, in both primary cells, the jump layer is 4 at step 1000 and 5 at step 143000, each
with at least 30 of 32 replicates agreeing; **not supported** if in either cell the jump layer at step 1000 is not 4,
or the jump layer is the same at both steps (with at least 30 of 32 agreeing); **inconclusive** otherwise (for
example fewer than 30 replicates agreeing). The jump layer at every checkpoint is plotted and reported, so a move at
some other time is visible.

## Time and cost

Timing measured on stage A's A40 worker (while stage A's main run shared the GPU, so only the ratio is used): one
batch of 128 primary-cell families takes 3.5 times as long for 160m as for 70m (forward 2.97 against 0.79 s, float64
sums 0.75 against 0.28 s). Stage A takes 117 s per checkpoint on an A40 alone, so 160m should take about 410 s on an
A40 (17.5 h, about $10.3, over budget) and, with float32 matmul throughput 2.2-2.5 times an A40's, about 170-190 s on
an L40S ($1.09/h) or an RTX 4090 ($0.89/h): about 7.5 h, $7-8. Cap 9 h: $9.81 on an L40S, $8.01 on an RTX 4090; the A40 is not listed because it
would not finish within the cap. The timing step
decides: projected total = setup + 151 × seconds per checkpoint at the GPU's price; the run stops before `main` if
that passes $10, or if it would not finish within the cap. Peak GPU memory: per-cell float64 sums 1.1 GB, a batch of
64 families 2.1 GB float32 plus about 6 GB of float64 temporaries, under 12 GB; one process.

## If something fails

As stage A: a failed check stops the run; a projected cost over $10 stops it after the timing step; out of memory
halves `--bs`; a failed step is retried once; at the cap the finished steps survive (DONE files) and the missing ones
are listed. A second worker for missing steps only if the projected total stays under $10.

## Fixed rules

As stage A, plus the jump-layer rule and the criteria above; pod spend at most $10.

## Questions asked before launch

None needed. The user approved the staged plan in `coordination/prompt-spread.md` on 2026-12-06 with "if A results
are solid, proceed with B and C"; stage A passed its gate (`experiments/spread-70m/summary/gate.json`).

## Review

skipped: the stage-A design rerun on a second model, as fixed by the user in the approved plan; the only new rule is
the jump-layer operationalisation of the plan's prediction, stated above with how it was chosen.

## Amendments

None.

## Outcome

Not run yet.
