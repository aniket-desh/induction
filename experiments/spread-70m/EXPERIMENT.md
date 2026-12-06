---
name: spread-70m
title: Key-dependent spread of a source-token swap through pythia-70m activations at all 154 checkpoints
status: done
gpu: NVIDIA H100 80GB HBM3
count: 1
min_gpu_gb: 44
hours: 1.25
budget_usd: 6
disk_gb: 60
data:
secrets:
approved_utc: 2026-12-06T16:07:33Z
result: supported
finished_utc: 2026-12-06T18:26:33Z
writeup: induction/experiments/spread-70m/README.md
---

# Key-dependent spread of a source-token swap through pythia-70m activations at all 154 checkpoints

## Question

Does swapping the token at an earlier source position reach the final query position in a way that depends on
whether the key before the source matches the query, and when in training does that appear? Measured in the
activations with two quantities that do not assume the copy keeps the source's direction. The earlier dot-product
alignment between the source and query perturbations (`patch.p6`, `experiments/srcq-alignment/`) did assume that,
and it stayed below 0.1 while a decoder read the source token from the query at 95% (`experiments/patch70m-main/README.md`),
so a quantity based on squared norms is needed to see where the swap goes at all.

## Hypothesis

If the copying circuit moves the source's identity to the query only when the key matches, then from step 1000 on
(where I, the logit index, rises from 0.02 to 12.7) the key-dependent response Q at the query rises above both its
step-0 value and the null Qnull at sites from resid_post_3 on (the copying heads are in layer 3, patch70m-main), and
D_m exceeds D_c at the query. Q at the query flat against step 0 and Qnull at every site would count against it.
Q at the source position is not a test: delta_m and delta_c differ there as soon as a layer mixes the source value
with the preceding key (A in match, D in control), with or without induction.

## Method

Code: `induction/spread/` (`run.py`, `checks.py`, `analyze.py`, `plot.py`; the module docstrings give every
equation), importing `patch.p6.Moments` (subclassed, its own behaviour unchanged), `patch.run.allpos`, `patch.ckpt`,
`pythia.model.Pythia`, `pythia.prompts` and `pythia.common.jackknife` unchanged.

- **Model and checkpoints:** `EleutherAI/pythia-70m`, all 154 released checkpoints (`pythia.common.checkpoint_steps`),
  commit hash per revision in each step's `info.json`; float32, TF32 off; the project's own forward pass
  (`pythia.model.Pythia`, checked against HF in `pythia/checks.py`).
- **Prompts:** the committed manifest `induction/results/pythia/manifest/` (no redesign). Cells: the seven
  decoy-first q = 128 distance cells d = 2, 4, 8, 16, 32, 64, 120 of each filler (random, natural), first 1024
  families each (group `dist`), and the two primary d = 32 cells at 8192 families (group `prim`; the `dist` d = 32
  cell is its first 1024 families). A family is six prompts in `P.CONDITIONS` order: match `… D E … A S … A`,
  control `… A E … D S … A`, norepeat `… G E … D S … A`, S = B or C; source s = q − d, query q = 128.
- **Observables**, at every site (`resid_pre_0`, `resid_post_0..5`, `ln_final`) and every position r, with
  delta_g = h(g-C) − h(g-B) for g = m, c, n and E over families:
  - D_g(r) = E||delta_g||² / N, the perturbation spread;
  - Q(r) = E||delta_m − delta_c||² / (16 N) = (D_m + D_c − 2 X_mc)/16 with X_mc = E[delta_m · delta_c]/N, the
    key-dependent response;
  - Qnull(r) = E||delta_c − delta_n||² / (16 N), the same contrast between two prompts neither of which retrieves S;
  - V_g(r), the position-centred variance of h over the condition's 2F rows (v_p of `patch.p6`);
  - N = E||e_C − e_B||², i.e. D_g at resid_pre_0, position s, the same for every g;
  - I = Delta_match − Delta_control from the logits per family (Delta_g = m(g-C) − m(g-B), m = logit_C − logit_B).
- **Storage:** per step and cell, raw per-block sums over K = 32 blocks (block = family index · 32 // F, as in
  `patch.p6`): sum ||delta_g||², sum delta_m·delta_c, sum delta_c·delta_n (float64), V_g for the full sample and each
  delete-one-block replicate, the logits of B and C at the query, and per family I_act = (u_C − u_B)·(delta_m − delta_c)
  at ln_final, query. In `induction/runs/spread-70m/step<N>/spread.npz` (a data folder).
- **Analysis** (`spread.analyze`): every ratio for the full sample and the 32 delete-one-block replicates, 95% normal
  jackknife intervals (`pythia.common.jackknife`), under two normalisations: by N, and by 2 V_g (D_g / 2V_g; Q and
  Qnull divided by the sum of the two conditions' V). Differences Q − Q(step 0), Q − Qnull, Qnull − Qnull(step 0),
  D_m − D_c are jackknifed on paired replicates (the same families in the same blocks at every step). The summary
  holds every cell's series at the query and at the source for all steps, and full position × site maps for the d = 32
  primary cells at steps 0, 256, 512, 1000, 2000, 4000, 16000, 143000.
- **Figures** (`spread.plot`, from the summary only): (1) onset: Q at the query over site × checkpoint per lag, I
  underneath, and the d = 32 primary-cell lines of Q and Qnull with bands; (2) position × site maps of D_m, D_c, Q at
  steps 0, 512, 1000, 4000, 143000, d = 32, log colour; (3) D at the query against d for match, control, norepeat per
  site at steps 512, 1000, 143000; (4) the d = 32 lines of (1) under both normalisations.

## Inputs

The committed manifest (in the code tree) and the 154 Hub revisions of `EleutherAI/pythia-70m` (282 MB each,
downloaded to a temp dir per step, prefetched one ahead, deleted after loading). `ref_p6_dnorm.npz` in this folder:
E||delta_g||² of the two primary cells at steps 0, 1000 and 143000 from the patch70m-main P6 run (extracted on the
coordinator from `/workspace-global/results/20261202-015051-patch70m-main-s54l7c4ljh6h5d/pub-001/repo.tar`, key
`prim/<cell>/dnorm`), for check 5. Nothing from the global volume on the worker.

## Commands

From the project root on the worker. Step `timing` (three checkpoints and the exact checks):

```bash
set -euo pipefail
E=$PWD/$EXP_DIR
cd induction
pip install -q --break-system-packages -r pythia/requirements.txt
pip freeze > $E/pip_freeze.txt; nvidia-smi > $E/nvidia_smi.txt
sha256sum spread/*.py patch/p6.py patch/run.py patch/ckpt.py pythia/*.py > $E/code_sha256.txt
echo "timing: steps 0, 1000, 143000" > $ORCH_PROGRESS
python3 -m spread.run --out runs/spread-70m --steps 0,1000,143000 2>&1 | grep -v --line-buffered Warning | tee $E/timing.log
python3 -m spread.checks --run runs/spread-70m --steps 0,1000,143000 --ref $E/ref_p6_dnorm.npz --direct \
    --out $E/checks_worker.json 2>&1 | tee $E/checks_worker.log
```

The driver then projects the total cost from `timing.log` (below) and stops if it passes $5. Step `main`:

```bash
set -euo pipefail
E=$PWD/$EXP_DIR
cd induction
python3 -m spread.run --out runs/spread-70m --steps all 2>&1 | grep -v --line-buffered Warning | tee $E/run.log
python3 -m spread.analyze --run runs/spread-70m --out $E/summary --checks $E/checks_cpu.json $E/checks_worker.json \
    2>&1 | tee $E/analyze.log
du -sh runs/spread-70m $E/summary > $E/output_size.txt
```

Second worker (amendment 1), steps `h100_check` and `h100_main`:

```bash
set -euo pipefail
E=$PWD/$EXP_DIR
cd induction
pip install -q --break-system-packages -r pythia/requirements.txt
nvidia-smi > $E/nvidia_smi_h100.txt
python3 -m spread.run --out runs/spread-70m-h100check --steps 1000 2>&1 | grep -v --line-buffered Warning | tee $E/h100_check_run.log
python3 -m spread.checks --run runs/spread-70m-h100check --steps 1000 --ref $E/ref_p6_dnorm.npz --direct \
    --out $E/checks_worker_h100.json 2>&1 | tee $E/checks_worker_h100.log
```

```bash
E=$PWD/$EXP_DIR; cd induction && bash $E/h100_queue.sh $E 3
```

On the coordinator after `orch finish`, from `induction/`: `python -m spread.plot --summary
experiments/spread-70m/summary --out experiments/spread-70m/figures --model pythia-70m`, then the write-up.

## Expected outputs

- This folder: `timing.log`, `checks_worker.{json,log}`, `checks_cpu.json` (the coordinator run, committed before
  launch), `run.log`, `analyze.log`, `summary/` (`summary.npz`, `gate.json`, `tables.md`; under 30 MB, asserted by
  `output_size.txt`), `figures/` (after plotting), `README.md` (write-up), `STATUS.md`.
- `induction/runs/spread-70m/step<N>/` (`spread.npz`, `info.json`, `DONE`) for all 154 steps, about 25 MB each
  compressed, about 4 GB in total.

## Controls

- **Qnull** (control vs norepeat, neither retrieves S) is the null for Q at the same site, step and position;
  **step 0** (random weights) is the second baseline. Q is a mean of squared norms, so it is positive without any
  induction; only its excess over both baselines is read.
- **Q at the source** is reported but not read as induction (key mixing makes it positive at any step).
- **Exact checks** (`spread/checks.py`; tolerances fixed in its docstring), on the coordinator's CPU at steps 0 and 1000
  with 32 primary and 8 distance families per cell before any GPU spend (`checks_cpu.json`), and again on the worker
  at steps 0, 1000, 143000 at full counts:
  1. delta_g = 0 exactly at every position before the source, every site;
  2. at resid_pre_0, D_g = 1 at the source (identical sums for g = m, c, n) and 0 elsewhere, Q = Qnull = 0 everywhere;
  3. at ln_final, query, (delta_m − delta_c)·(u_C − u_B) equals the family's I from the logits to float tolerance;
  4. on one batch of 16 families, D, Q, Qnull and V computed directly in float64 from the cached activations equal the
     accumulated sums (full sample and every delete-one-block replicate);
  5. the new E||delta_g||² on the primary cells matches the old P6 run's `dnorm` at steps 0, 1000, 143000 (worker only:
     the reference is a mean over all 8192 families).

## Success and failure criteria

The run succeeds if all 154 checkpoints finish (missing ones listed; analysis runs without them, except step 0 and
step 1000, which the gate needs) and the summary is produced. If any exact check fails, the run stops there and the
failure is written up; tolerances are not loosened.

**Gate for stages B (Llama-3.1-8B) and C (pythia-160m)**, "solid", decided now: all of
1. every exact check passes (CPU and worker);
2. in both d = 32 primary cells (8192 families; random and natural filler), at step 1000, at some site from
   resid_post_3 on (resid_post_3, resid_post_4, resid_post_5, ln_final), Q at the query (normalisation N) exceeds
   both its step-0 value and Qnull at the same site and step, with the 95% jackknife intervals of both differences
   excluding 0;
3. the same holds in at least five of the seven distance cells (1024 families) of each filler.
"After layer 3" in the approved plan is read as "from resid_post_3 on", the residual after the layer that holds the
copying heads. If the gate fails, the write-up says so and stages B and C are not run.

Readings beyond the gate are descriptive: where Q at the query first exceeds both baselines (site, step), how D_m,
D_c, D_n at the query depend on d, and whether the V normalisation changes any of this. The answer to the question
is "yes" for a cell if criterion 2 holds there; negative and mixed results are reported as they are.

## Time and cost

Not yet measured on an A40; the patch70m-main P6 run spent 9.7 s per primary cell (8192 families, including a
ridge decoder) on an H100, so the moments alone should take well under a minute per checkpoint on an A40. The timing
step measures three checkpoints: projected total = setup + (154 − 3) × (seconds per checkpoint) at the GPU's price,
and the run stops before `main` if that passes $5. Cap 7 h: $4.13 on an A40 ($0.59/h), $4.83 on an RTX A6000
($0.69/h); the L40S ($1.09/h) and larger cards would pass $5 at the cap and are not listed. Peak GPU memory: the
float64 sums of one cell (`patch.p6.Moments`: about 0.5 GB) plus one batch of 128 families of activations (1.6 GB
float32, about 8 GB of float64 temporaries), under 12 GB, one process. Checkpoints download in a background thread.

## If something fails

- An exact check fails: stop, record the printed numbers under Amendments and in STATUS.md, write it up; no tolerance
  is changed.
- The projected cost passes $5 after the timing step: `orch finish`, write down the numbers, stop.
- Out of GPU memory: halve `--bs` (no amendment needed; the sums do not depend on the batch size).
- A step fails (download error): logged, the loop continues; rerun `spread.run` once (it skips steps with `DONE`).
  A step still missing is listed and the analysis runs without it.
- At the cap the worker publishes what is on disk; every finished step has its `DONE`, so at most one step is lost;
  the missing steps are run on a new worker (an amendment, listing exact steps) only if the projected total stays
  under $5.

## Fixed rules

- The manifest, cells, family counts, the 154 checkpoints, float32 with TF32 off.
- The observables, normalisations, the jackknife (32 blocks) and the gate above.
- The exact-check tolerances in `spread/checks.py`.
- Pod spend at most $5 for this stage; one worker.

## Questions asked before launch

None needed. The user approved the staged plan in `coordination/prompt-spread.md` on 2026-12-06 with "if A results
are solid, proceed with B and C"; that is the go-ahead for this stage and, if the gate passes, for B and C.

## Review

skipped: an inference-only measurement whose design, observables, checks and gate were fixed by the user in the
approved plan (`coordination/prompt-spread.md`), with a worst-case cost of $4.83.

## Amendments

1. **2026-12-06 16:35 UTC, a second, faster worker (user instruction).** The user asked for stage A faster than
   about 5 h on the A40 and raised the stage cap to $10 (C to $20; the whole plan at most $33; the project total must
   stay under $1,750), allowing two workers to overlap during a switch. The A40 is GPU-bound (99-100% utilisation at
   its 300 W cap, 0 s waiting for checkpoints, one CPU core busy feeding it). The patch70m-main P6 run measured an
   H100 at 9.7 s for a primary cell (same forward pass and `Moments`, plus a decoder) against about 31 s on this A40,
   so about 3x per checkpoint; orch places an H100 at $4.39/h. The launch block above now describes the second worker (H100, 1.25 h cap, $6
   budget: $5.49 at the cap; the planning session set the cap and launched it at 16:40 UTC, because this session's
   launch was blocked by the permission classifier);
   the first worker (A40, its 7 h cap) keeps running. Worst case for the stage: A40 at its cap $4.13 plus H100 at its
   cap $5.49 = $9.62, under $10; the A40 is stopped when the two workers meet, so the expected total is about $5.
   On the H100, in order: (a) the worker checks at step 1000 (`spread.checks --direct --ref`, all five checks) on
   a step written to `runs/spread-70m-h100check/` (a separate folder, so the merge cannot collide), and the same step
   compared with the A40's step 1000: D_g, Q, Qnull, V (normalisation N) at every site and every position from s on
   where the A40 value exceeds 1e-6 of its maximum must agree to within 1e-4 relative, and I_act per family to within
   check 3's tolerance; (b) `h100_queue.sh` runs three processes on the GPU over the steps not yet reached by the A40,
   taken from the end of its order (`a40_order.txt`). If the first three checkpoints on the H100 do not come out at
   least 2x faster per checkpoint than the A40's 117 s, the H100 is stopped and the A40 continues alone. When the two
   workers have covered every step between them, both are finished and their step folders merged; a step done by both
   is compared like (a). The A40's `main` step is stopped before its analysis line, so `spread.analyze` runs on the
   coordinator over the merged steps, with `--checks` on the CPU, A40 and H100 check files.
   *Run notes (16:35-16:50 UTC).* (a) passed: 51/51 checks at step 1000 on the H100 (39 s for the step, 5 s of it
   waiting for the download), and the H100 and A40 step 1000 agree to within 5.3e-11 relative, with identical I_act
   (`compare_workers.py`, `compare_a40_h100_step1000.json`). (b) Three processes gave one checkpoint per about 25 s
   (73-78 s each), 4.7x the A40. But `spread.run` reorders any step list (steps <= 10000 first), so the H100 processes
   took steps near the front of the A40's order (512 and 4000 were done on both). They were stopped at 16:48; `spread.run`
   gained `--order given` (keep the listed order; no effect on results), and the queue restarted on the 135 steps neither
   worker had done (`h100_steps.txt`: the A40's order reversed, without the step the A40 was on). Steps done on both
   workers are compared at the merge. On the H100 the GPU was saturated by one process (100% at about 620 W): the
   three processes took 109 s each, 36 s per checkpoint overall, 3.2x the A40, so extra processes did not help.
   *17:36-17:41 UTC.* The H100 was finished before its cap with 91 checkpoints (about $4.0) and deleted. Its step
   folders came back as git-ignored files under `.orch/incoming/` and were copied to `runs/spread-70m-h100/`. The
   A40's run was stopped (`spread.run` fixes its to-do list at start, so DONE markers written for the H100's steps
   would not have been seen) and restarted on the 20 steps neither worker had done (`a40_rest.txt`). Its `main` step
   therefore never reached the analysis line. Nothing in the method, the observables, the checks or the gate changes.

<!-- Each change made during the run, with the time and the reason, recorded and committed before acting on it. -->

## Outcome

- Run: succeeded. 154/154 checkpoints (65 on the A40, 89 on the H100, steps 512 and 4000 on both), summary written
  (19 MB). Analysis run on the coordinator over the merged steps (amendment 1).
- Exact checks: all five pass (CPU at steps 0, 1000; A40 at 0, 1000, 143000; H100 at 1000). The two GPUs agree to
  within 1.1e-10 relative on the three steps computed by both.
- Gate: passed. Both primary cells pass at all four sites from resid_post_3 on (after layer 3 at step 1000:
  Q = 2.28 [2.22, 2.33] random, 2.56 [2.52, 2.61] natural; Q(0) = 1.1e-7; Qnull = 0.003-0.004), and all 7 distance
  cells of each filler pass. Stages B and C go ahead.
- Added baseline (planning-session request, not part of the gate): Q(q)/Q(q-1) after layer 3 is 257 [219, 294]
  (random) and 474 [407, 541] (natural) at step 1000, and 5.3 and 5.4 at step 512, where I is also nonzero; the
  activations don't show the response before the logits.
- Cost: $6.06 (orch estimate; A40 $1.31, H100 $4.75) against the raised $10 cap; 16:07-18:20 UTC.
- Write-up: [README.md](README.md).
