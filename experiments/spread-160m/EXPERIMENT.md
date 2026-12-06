---
name: spread-160m
title: Key-dependent spread of a source-token swap through pythia-160m activations at all 154 checkpoints
status: approved
gpu: NVIDIA L40S
count: 1
min_gpu_gb: 44
hours: 4
budget_usd: 4.5
disk_gb: 100
data:
secrets:
approved_utc: 2026-12-06T18:33:49Z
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

A caveat known before this run (stage A, `experiments/spread-70m/README.md`): in pythia-70m the jump layer is the
copying layer (3) from step 128 on and at step 1000, but on random filler it moves to layers 4-5 late in training
(layer 4 at step 143000) while patch70m-main's value patch still runs through layer-3 heads. So the jump layer
tracks the copying layer at the onset, and late in training it can follow later layers that amplify the difference.
The criterion below is kept as written; a failure at step 143000 alone would be read with this in mind, not as
evidence against the value-pathway result.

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
python3 -m spread.run --source EleutherAI/pythia-160m --out runs/spread-160m --steps 0,1000,143000 2>&1 \
    | grep -v --line-buffered Warning | tee $E/timing.log
python3 -m spread.checks --run runs/spread-160m --steps 0,1000,143000 --direct --source EleutherAI/pythia-160m \
    --out $E/checks_worker.json 2>&1 | tee $E/checks_worker.log
```

The driver projects the total cost from `timing.log` (setup + 151 × seconds per checkpoint at $4.39/h) and goes on
to `main` only if it stays under $20 and inside the 4.4 h cap; otherwise the H100 is finished and the run moves to a
cheaper card (an amendment, below). Step `main`:

```bash
set -euo pipefail
E=$PWD/$EXP_DIR
cd induction
python3 -m spread.run --source EleutherAI/pythia-160m --out runs/spread-160m --steps all 2>&1 \
    | grep -v --line-buffered Warning | tee $E/run.log
python3 -m spread.analyze --run runs/spread-160m --out $E/summary --checks $E/checks_worker.json 2>&1 | tee $E/analyze.log
du -sh runs/spread-160m $E/summary > $E/output_size.txt
```

Second worker (amendment 1), on the L40S:

```bash
set -euo pipefail
E=$PWD/$EXP_DIR
cd induction
pip install -q --break-system-packages -r pythia/requirements.txt
nvidia-smi > $E/nvidia_smi_l40s.txt
python3 -m spread.run --source EleutherAI/pythia-160m --out runs/spread-160m-l40scheck --steps 1000 2>&1 | grep -v --line-buffered Warning | tee $E/l40s_check_run.log
python3 -m spread.checks --run runs/spread-160m-l40scheck --steps 1000 --direct --source EleutherAI/pythia-160m \
    --out $E/checks_worker_l40s.json 2>&1 | tee $E/checks_worker_l40s.log
python3 -m spread.run --source EleutherAI/pythia-160m --out runs/spread-160m --order given --steps $(cat $E/front_order.txt) 2>&1 \
    | grep -v --line-buffered Warning | tee $E/run_l40s.log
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

The user raised this stage's cap to $20 on 2026-12-06 (whole plan at most $33, project total under $1,750) and asked
for the fast setup used at the end of stage A. Measured in stage A: pythia-70m takes 117 s per checkpoint on an A40
and 36 s on an H100 SXM (one process saturates the H100; three processes gave the same 36 s per checkpoint), and a
batch of 160m costs 3.5 times a batch of 70m on the A40 (measured while sharing the GPU, so only the ratio is used).
Estimate for 160m on the H100: about 125 s per checkpoint, 154 checkpoints in about 5.3 h, about $23 at orch's
$4.39/h, over the cap; the larger matrices may use the H100 better than the 70m did, so the timing step decides.
Cap 4.4 h: $19.32. If the timing step projects more than $20 or more than 4.4 h, the H100 is finished after its three
checkpoints (about $0.7) and the run continues on an L40S ($1.09/h, about 2.4 times an A40's float32 matmul
throughput: about 170 s per checkpoint, 7.3 h, about $8) as an amendment, keeping the finished steps. This worker runs
alongside stage B's (user instruction, 18:40 UTC). Peak GPU memory: per-cell float64 sums 1.1 GB, a batch of 128 families 4.3 GB float32 plus about 12 GB of
float64 temporaries, under 20 GB; one process. Project total after this stage at most about $1,712 + B ($3) + $20.

## If something fails

As stage A: a failed check stops the run; a projected cost over $20 moves the run to the L40S (above); out of memory
halves `--bs`; a failed step is retried once; at the cap the finished steps survive (DONE files) and the missing ones
are run on a new worker only if the stage total stays under $20.

## Fixed rules

As stage A, plus the jump-layer rule and the criteria above; pod spend at most $20.

## Questions asked before launch

None needed. The user approved the staged plan in `coordination/prompt-spread.md` on 2026-12-06 with "if A results
are solid, proceed with B and C"; stage A passed its gate (`experiments/spread-70m/summary/gate.json`). On 2026-12-06
16:25 UTC (relayed by the planning session) the user raised this stage's cap to $20 and asked for the fast setup from
the start. At 18:40 UTC (relayed) the user asked for stages B and C to run at the same time; two workers at once are
allowed for this.

## Review

skipped: the stage-A design rerun on a second model, as fixed by the user in the approved plan; the only new rule is
the jump-layer operationalisation of the plan's prediction, stated above with how it was chosen.

## Amendments

1. **2026-12-06 18:50 UTC, two workers from the two ends of the step list.** The timing step on the H100 (worker
   236sivc0ottx5n, 18:34 UTC) gave 121-131 s per checkpoint, and all 49 checks pass at each of steps 0, 1000 and
   143000. The other 151 checkpoints would take 5.1 h on it, about $23 for the stage, over the $20 cap and the 4.4 h
   cap, so by the rule above the run moves to a cheaper card. To keep it fast within $20, the H100 continues on the
   151 steps in reverse order (`h100_steps.txt`, `--order given`, started 18:48), and an L40S (the launch block
   above now describes it: $1.09/h, 4 h cap, $4.36) runs the same steps from the front (`front_order.txt`, the order
   `spread.run` uses for `--steps all`). The two are stopped when they have covered every step between them, and
   their step folders are merged on the coordinator, as in stage A (`experiments/spread-70m`, amendment 1). Spend
   bound: the H100 is finished no later than 22:04 UTC (3.5 h after launch, $15.37), whatever it has done; with the
   L40S at its cap the stage is at most $19.73. Two workers at once is within the user's 18:40 instruction (B and C in
   parallel; B's worker was already finished). On the L40S, before its share: `spread.checks --direct` at step 1000
   (checks 1-4) on a step written to a separate folder, and the same step compared with the H100's with
   `experiments/spread-70m/compare_workers.py` (tolerance as in stage A). `spread.analyze` then runs on the
   coordinator over the merged steps. Nothing in the method, the checks or the criteria changes.

## Outcome

Not run yet.
