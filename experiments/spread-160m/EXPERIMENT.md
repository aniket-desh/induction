---
name: spread-160m
title: Key-dependent spread of a source-token swap through pythia-160m activations at all 154 checkpoints
status: done
gpu: NVIDIA L40S,NVIDIA GeForce RTX 4090
count: 1
min_gpu_gb: 24
hours: 1.3
budget_usd: 1.45
disk_gb: 100
data:
secrets:
approved_utc: 2026-12-06T18:33:49Z
result: supported
finished_utc: 2026-12-06T22:26:30Z
writeup: induction/experiments/spread-160m/README.md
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

Third worker (amendment 2), a second L40S on the middle of the step list:

```bash
set -euo pipefail
E=$PWD/$EXP_DIR
cd induction
pip install -q --break-system-packages -r pythia/requirements.txt
python3 -m spread.run --source EleutherAI/pythia-160m --out runs/spread-160m --order given --steps $(cat $E/l40s2_steps.txt) 2>&1 \
    | grep -v --line-buffered Warning | tee $E/run_l40s2.log
```

Fourth worker (amendment 3), a third L40S on the middle of the remaining list: as the third worker's command, with
`l40s3_steps.txt` and `run_l40s3.log`.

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
   *Run note.* `h100_steps.txt` was built with `tac` from a file without a final newline, so its first entry fused
   138000 and 74000 into one invalid step, which failed after a 3-minute download attempt; the H100 went on with the
   other 149 steps. Both steps are on the L40S's list, and the merge checks that every step is covered.
   *18:55 UTC.* L40S: 49/49 checks pass at step 1000 (281 s per checkpoint, slower than the 170 s estimated); its
   step 1000 agrees with the H100's to within 4.9e-5 relative, inside the 1e-4 tolerance, with I within 0.17 of check
   3's tolerance (`compare_h100_l40s_step1000.json`). At 121 s and 281 s per checkpoint the two cover about one step
   per 84 s, so at the 22:04 H100 stop about 15 steps will remain and the L40S can do about 9 before its cap (22:47);
   the spend bound is kept and any step still missing is listed, as "Success and failure criteria" allows.
2. **2026-12-06 19:15 UTC, a second L40S for the middle of the list (user instruction).** Told that about 6
   mid-training checkpoints would be left undone at the caps and that covering them would cost about $0.50 more on
   an L40S, putting the stage slightly over $20, the user replied (relayed by the planning session at 19:12 UTC):
   "yeah let the L40S run past the cap". The planning session reads this as a stage limit of up to $21; the H100
   stop at 22:04 UTC stays. A running pod's cap can't be extended, so a second L40S (the launch block above now
   describes it: $1.09/h, 1.15 h cap, $1.25) runs the steps around the expected meeting point of the other two,
   from position 52 of `front_order.txt` outward (`l40s2_steps.txt`, 24 steps; it does about 14 in its cap).
   Worst case for the stage: H100 $15.37 + first L40S $4.36 + second L40S $1.25 = $20.98. All workers are finished
   as soon as every step is covered. Nothing in the method, the checks or the criteria changes.
   *Run note, 20:10-20:16 UTC.* The second L40S finished 12 steps (264 s each) and was finished before its cap; its
   folders were copied from `.orch/incoming/` to `runs/spread-160m-l40s2/`. With 71 of 154 steps done, the H100 and
   the first L40S were stopped and restarted on the 83 steps none of the three had done (`h100_steps2.txt`, reversed;
   `l40s_steps2.txt`, forward), since `spread.run` fixes its list at start and would have redone the 12.
3. **2026-12-06 20:50 UTC, a third L40S, and the H100 stops by 21:45 instead of 22:04 (planning session, within the
   user's request for all 154).** Since the restart the H100 does 30 checkpoints an hour (122 s each) and the L40S 13
   (272 s), so the last steps would land about 15 minutes before the first L40S's cap (22:47). A third L40S (the
   launch block now describes it: 1.3 h cap, $1.42) takes 30 steps around position 25 of `l40s_steps2.txt`, where
   the other two would meet (`l40s3_steps.txt`). The L40S costs about $0.08 per checkpoint against the H100's $0.15,
   so the H100 is finished by 21:45 UTC at the latest ($13.95). Worst case for the stage: $13.95 + $4.36 (first
   L40S) + about $1.10 (second L40S, finished at 20:12) + $1.42 = $20.83, inside the $21 limit. The first launch
   attempt placed no pod; the retry also allows an RTX 4090 ($0.89/h, 24 GB, similar float32 throughput; this run
   needs under 20 GB).
   *Run note, 21:44-21:46 UTC.* With 144 of 154 covered, the H100 was finished as planned (87 complete steps) and the
   two L40S were restarted on the last 10: the third L40S on 79000, 61000, 125000 (`l40s3_steps2.txt`, its jobs end
   at about 22:06) and the first on the other 7, then those 3 as a fallback (`l40s_steps3.txt`).

## Outcome

- Run: succeeded. 154/154 checkpoints (H100 87, L40S 44, 12 and 11; none computed twice), summary written (25 MB).
- Checks: 1-4 pass on the H100 (steps 0, 1000, 143000) and the first L40S (step 1000); the H100 and L40S agree on
  step 1000 to within 4.9e-5 relative.
- Prediction: **supported** by the fixed rule. The jump layer is 4 at step 1000 and 5 at step 143000 in both primary
  cells, 32/32 replicates each. Random filler: layer 4 through step 8000, 5 from 9000 on. Natural filler: layer 4
  through 18000, then 5, 8 (78 of 143 checkpoints from 1000 on) and 10, and 5 at step 143000 by a narrow margin over
  layer 8.
- Q at the query after layer 4 at step 1000: 1.84 [1.80, 1.87] random, 2.20 [2.16, 2.23] natural; 273 and 525 times
  Q at q - 1; nothing key-dependent at layer 3.
- Cost: $20.35 (orch estimate) against the user's $21 limit for this stage (amendments 1-3); 18:34-22:19 UTC.
- Write-up: [README.md](README.md).
