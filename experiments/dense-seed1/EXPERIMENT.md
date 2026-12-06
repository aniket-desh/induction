---
name: dense-seed1
title: Dense-checkpoint Pythia-70M variability run — a fresh random initialisation drawn with Pythia's scheme (torch seed 1), the published data order
status: done
gpu: NVIDIA H100 80GB HBM3,NVIDIA H200
count: 4
min_gpu_gb: 80
hours: 7
budget_usd: 160
disk_gb: 200
data:
secrets:
approved_utc: 2026-12-02T01:22:37Z
result: supported
finished_utc: 2026-12-02T06:12:51Z
writeup: induction/experiments/dense-main/README.md
---

# Dense-checkpoint Pythia-70M variability run: a fresh random initialisation drawn with Pythia's scheme (torch seed 1), the published data order

## Question

One of three variability runs for PLAN.md P8, next to the replica `dense-main`. Is the onset and the order of
changes measured on the replica's dense checkpoints (I, Δmatch, Δcontrol, the marginal-spectrum differences and
the source→query edge patch) a property of training in general, or of the particular released run? This run
changes one thing against `dense-main`: a fresh random initialisation drawn with Pythia's scheme (torch seed 1), the published data order.

## Hypothesis

None directional. The onset of I is expected to fall in the same few hundred steps (the released pythia-70m-seed
runs and the replica will show how much it moves); whether the order of changes is the same as in `dense-main` is
the question. Counts against "the order is general": a pair of measurements ordered one way here and the other
way in `dense-main` (both with non-overlapping half-rise intervals).

## Method

Identical to `dense-main` (its definition gives every detail; recipe in `induction/dense/RECIPE.md`), except
the initial weights and data order: Pythia's initialisation scheme (small_init N(0, 2/(5·512)) for the embedding, QKV, MLP-in and unembedding; wang_init N(0, (2/(6·√512))²) for the attention-out and MLP-out projections; biases 0; LayerNorm 1 and 0; `train.pythia_init_`, whose formulas `dense-pilot` matched to the released step0 per-tensor stds within 0.3%), drawn with torch seed 1. Same 4096 iterations, same 168-checkpoint schedule, same P2–P4
measurement of both primary cells at every checkpoint with ind-core's unchanged runner, same analysis. The released
checkpoints are not measured again here (MEASURE_RELEASED=0); agreement with them, the usability criteria (a)–(d)
and the order analysis are computed for all four runs together in the cross-run analysis once every run is
measured (dense-main's "Fixed analysis choices"). Held-out loss and parameter distance at the released steps are
computed here against the released checkpoints right after training: for `dense-perm`, which starts from the
released weights, the parameter distance is the calibration of criterion (d); for the seed runs it is not
meaningful and is not used.

## Fixed analysis choices

As in `dense-main` (all fixed there and evaluated jointly): the usability criteria (a)–(d) evaluated for this run
too, the onset rule with x_max over this run's steps 0–4096 (secondary: x_max from the released full run), the
same measurement list and the same single ℓ*, and the ordering rule with jackknife intervals on crossing-time
differences for the fixed pairs (I against each other measurement, Bonferroni over 8). The order is "the same in
every run" only if no fixed pair is ordered in opposite directions in any two runs; pairs unordered in some runs
are reported as such.

## Inputs

On `/workspace-global/induction-dense/` from `dense-pilot`: the training-row prefix (SHA-256 checked after the
copy), the val rows, the released step0 (initial weights or config). The committed prompt manifest.

## Commands

```bash
set -euo pipefail
E=/workspace/persistence/$EXP_DIR
cd /workspace/persistence/induction
pip install -q --break-system-packages -r dense/requirements.txt
pip freeze > $E/pip_freeze.txt; nvidia-smi > $E/nvidia_smi.txt
(cd results/pythia/manifest && sha256sum -c SHA256SUMS) | tee $E/manifest_check.log
bash dense/run_full.sh $E seed1 seed:1 pythia 0
```

## Expected outputs

`$EXP_DIR/`: training log and per-iteration jsonl, `compare_seed1.json`, `summary_seed1/`, logs. `/workspace-global/induction-dense/runs/seed1/` (168
checkpoints, 47 GB) and `meas/seed1/`.

## Controls

The replica `dense-main` and the other variability runs; within the measurements, the controls of ind-core's
pipeline (control and norepeat prompts, B/C counterbalancing, patch identities).

## Success and failure criteria

The run succeeds if it reaches 4096 iterations with all 168 checkpoints measured and summarised. The reading is
fixed above.

## Time and cost

As `dense-main` without the 15 released checkpoints: about 80 min training and 168 × 200 s / 4 GPUs ≈ 2.3 h
measurement on 4 × H100, about 4 h in all; cap 7 h. Expected $70; worst case 4 × H200 for 7 h = $148, under
$160.

## If something fails

As `dense-main`: training resumes from `resume.pt`; measurement skips finished steps; near the cap the worker
publishes and missing measurements are run on a second pod (an amendment). Nothing waits for the user.

## Fixed rules

As `dense-main`: recipe, checkpoint schedule, manifest, family counts, split, analysis choices and float32
measurement are not changed.

## Questions asked before launch

None: covered by the user's standing go-ahead (PLAN.md ground rule 2) and PLAN.md P8.

## Review

Reviewed together with `dense-main` (2026-12-02, first pass and re-check); see that definition's Review. Changes
that apply here: A100 dropped, agreement and usability (a)–(d) and the order analysis moved to the joint cross-run
analysis, perm's parameter distance used as the calibration of criterion (d), continuous sync of checkpoints and
measurements, non-fatal measurement failures.

## Amendments

## Outcome

Run 2026-12-02 01:22–05:13 UTC on 4 × H100, about $67. Write-up: [dense-main/README.md](../dense-main/README.md).
- 4096 updates, no overflow, 168 checkpoints measured. I crossings 694 / 795 (random), 694 / 832 (natural; half-rise
  bootstrap SE ~14 steps).
- Pre-registered check (a half-rise pair ordered oppositely to dense-main): none. At the natural-filler onset,
  I vs the match−control PR difference at resid_post_3 is ordered oppositely (m first by 65 vs I first in main).
- The match−norepeat PR difference at resid_post_3 on random filler: "no rise detected" under the 5-SE gate,
  because late (≥3800) spectral instability puts the run maximum on a noise spike.
