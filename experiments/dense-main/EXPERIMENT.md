---
name: dense-main
title: Dense-checkpoint replica of Pythia-70M steps 0–4096 from the released step-0 weights on the published data order, validated against the released checkpoints, with P2–P4 at every checkpoint
status: done
gpu: NVIDIA H100 80GB HBM3,NVIDIA H200
count: 4
min_gpu_gb: 80
hours: 8
budget_usd: 190
disk_gb: 200
data:
secrets:
approved_utc: 2026-12-02T01:19:02Z
result: supported
finished_utc: 2026-12-02T06:12:50Z
writeup: induction/experiments/dense-main/README.md
---

# Dense-checkpoint replica of Pythia-70M steps 0–4096 (released init, published order)

## Question

The released Pythia-70M checkpoints jump from step 512 to step 1000, and key-dependent copying (I, PLAN.md P2)
appears inside that gap, so no released checkpoint can say in which order I, its constituents Δmatch and Δcontrol,
the marginal spectra (P3) and the source→query edge patch (P4) change. This run repeats Pythia-70M's first 4096
iterations from the released step-0 weights on the published data order with a checkpoint every 16 iterations to
2048 and every 64 to 4096 (plus every released step), checks at every released step ≤ 4000 whether the replica
passes through the released checkpoints' values, and measures P2–P4 on the two primary cells at all 168 dense
checkpoints. It answers: (1) is the replica close enough to the released run that its dense checkpoints can be read
as what happened between released steps; (2) if so, at what resolution, and in which order, do the measurements
change.

## Hypothesis

From `dense-pilot` (its definition's Amendments and logs; 4 × H100): released step1 is bit-identical to step0 (the
first update has lr 0, as the recipe implies); the step0 init statistics match Pythia's formulas within 0.3%; the
step-to-rows mapping is confirmed at released steps 2000 and 3000 by a paired last-trained-batch check (z = −9.9,
−11.8; inconclusive at step 1000, z = −2.2). Over 64
iterations in the adopted setting the replica ends 0.0066 (relative to the released update) from released step 64
and 0.001 nats from its held-out loss, against 0.0144 for the data shifted by one update, 0.169 for data shifted by
2000 updates, and 0.0002 for two replicas differing only in summation order. So the replica is expected to track
the released run: held-out loss within a few hundredths of a nat and I within a fraction of its range at every
released step, with chaotic divergence growing over thousands of steps. Inside (512, 1000] I rises; whether
Δmatch and Δcontrol, the spectral differences or the edge patch move before, with or after I is the open
question, and no order is assumed. Counts against usability: criteria (a)–(d) below failing. Counts against "the
order is resolved": a jackknife interval of a crossing-time difference that includes 0.

## Method

Code in `induction/dense/` (recipe and sources in `RECIPE.md`; docstrings give every definition) and ind-core's
unchanged `induction/pythia/` pipeline. `dense/run_full.sh EXP_DIR main released pythia 1` runs everything:

- **Training** (`dense/train.py`, torchrun on all GPUs of the pod, DDP): Pythia-70M recipe as in RECIPE.md and as
  validated in `dense-pilot` (AdamW β = (0.9, 0.95), ε 1e-8, weight decay 0.1 except biases and LayerNorm, lr 0 on
  the first update then linear warmup over 1430 applied updates to 1e-3 and the gpt-neox v1.0 cosine, gradient
  clipping 1.0, global batch 1024 × 2048 tokens, fp16 autocast with DeepSpeed-style dynamic loss scaling;
  micro-batches of 32 sequences, each back-propagated as its own mean loss × loss scale like the original's
  32-sequence micro-batches, `--micro 32 --match_grad_scale 1`, the setting the pilot's recipe investigation
  adopted), from the
  released `step0` weights, update u on rows [(u−1)·1024, u·1024) of the preshuffled data, 4096 iterations.
  Checkpoints in float32 HF format at `common.save_steps(4096)` (168 steps: 0, 1, 2, 4, 8, every 16 to 2048, every
  64 to 4096, and 1000, 3000, 4000). Training loss, lr, gradient norm, loss scale and overflow skips are logged per
  iteration. Checkpoints are copied to `/workspace-global/induction-dense/runs/main/` as they finish.
- **Held-out loss and parameters** at the 15 released steps 0, 1, 2, 4, …, 512, 1000, 2000, 3000, 4000
  (`dense/validate.py compare`): mean next-token loss on 512 rows × 2048 tokens of pile-uncopyrighted validation
  text for replica and released checkpoint, paired difference with a bootstrap interval over rows; relative
  parameter distance ‖θ_rep − θ_rel‖ / ‖θ_rel − θ_0‖ and update cosine (replica rounded through fp16, since the
  released weights are fp16 values).
- **P2–P4** (`python -m pythia.run --ckpt_root`, ind-core's runner, unchanged): the two primary cells
  (`random_decoy-first_q128_d32` primary, `natural_decoy-first_q128_d32` replication), 8192 families each from the
  committed manifest `induction/results/pythia/manifest/` (the same prompts as the released-checkpoint analysis),
  at all 168 replica checkpoints and at the 15 released checkpoints ≤ 4000 (loaded from the same local files the
  comparison uses, so the replica and released numbers come from one pipeline run). One process per GPU, sharded.
  Behaviour, spectra at 8 sites with the 32-block jackknife, light patching (source, query and source→query edge
  at every layer), 256-family audit sample of query activations; no slot saves.
- **Summaries** (`python -m pythia.analyze`) for the replica and for the released steps (the released checkpoints
  are measured first, so the validation reference exists early); **agreement** (`dense/agree.py`) at the 15
  released steps: Δmatch, Δcontrol, I and two-way copy accuracy for replica and
  released on the same families, with paired bootstrap intervals of the difference; PR, entropy rank, total
  variance and the relative PR differences at every site, with paired jackknife intervals of the difference.
- Checkpoints and per-checkpoint measurements are copied to the global volume while the run goes (a checkpoint
  only once it is at or before the last resume point, so a resumed run never leaves two trajectories mixed there);
  a failed measurement step doesn't stop the script.
- **Figure and write-up** on the coordinator from the summaries (`dense/plot.py`, written after the run):
  `induction/figures/fig_dense_replica.{png,pdf}`, validation panel and dense curves with onset and half-rise
  intervals.

## Fixed analysis choices

These are evaluated by the cross-run analysis (`dense/order.py`, `dense/agree.py`, run once all four runs —
this one, `dense-seed1`, `dense-seed2`, `dense-perm` — are measured, on a separate small worker reading the
global volume; defined as its own experiment then, with these rules unchanged).

- **Usability of the replica**, decided before any dense curve is read, from the 15 released steps only. Evaluated
  for all four runs, so that every criterion is calibrated against runs that are known not to be the released
  run:
  (a) |held-out loss difference| ≤ 0.05 nats at every released step ≥ 64;
  (b) on the primary cell, |I_run − I_rel| ≤ 0.2 · max over released steps ≤ 4000 of I_rel at every released step;
  (c) the plan's onset and half-rise brackets of I computed from the run restricted to the released steps equal the
      released checkpoints' brackets;
  (d) calibration: param_rel(main, released) < 0.5 · param_rel(perm, released), overall and for
      `gpt_neox.embed_in.weight`, at steps 512 and 1000 (perm starts from the same released weights, so its distance
      measures how far a run with a different data order drifts); and Σ_{s ∈ {512, 1000}} |I_main(s) − I_rel(s)|
      is smaller than the same sum for each of perm, seed1 and seed2.
  The replica is **usable as a dense view of the released run** if (a)–(d) hold. If (a)–(c) hold and (d) fails, the
  dense curves describe "a Pythia-70M-like run" and only the order of changes is read, not the absolute timing of
  the released run inside (512, 1000]. If (c) fails, the replica does not track: its dense curves are not related
  to the released run, the status file says so, and the recipe is investigated.
- **Onsets** by PLAN.md's rule (pythia.analyze `onset`, brackets of consecutive checkpoints), on the 168 dense
  checkpoints with x_max over steps 0–4096, reported for every measurement; secondary, with x_max from the released
  full-run analysis (pythia70m-main).
- **Measurements whose order is read**, per primary cell (random filler primary, natural filler replication):
  I, Δmatch, Δcontrol, two-way copy accuracy on match, the relative PR differences (PR_match − PR_x)/PR_x for
  x ∈ {control, norepeat} at `ln_final` (primary site, as fixed for panel C) and `resid_post_3`, and the
  source→query edge patch, match − control, eval split, at one layer ℓ* used for all four runs: the ℓ* of the
  released full-run analysis (pythia70m-main, select split, step 143000); if that summary does not exist when the
  analysis runs, the argmax of match − control on the select split at step 4096 of this run (the replica), and the
  write-up says so.
- **Order, with uncertainty** (`dense/order.py`, docstring has the formulas). Each measurement's crossing time at
  level f (0.1 onset, 0.5 half-rise) is the linearly interpolated last upward crossing of f · x_max before the
  peak, computed on the full sample and on each of the 32 delete-one-block jackknife replicates (pythia.run's
  family blocks, shared by behaviour, spectra and patching, so differences pair up). A measurement counts as
  rising only if its rise from step 0 to its peak exceeds 5 jackknife SEs; otherwise "no rise detected" with its
  largest |value| and interval. The pairs read are fixed: I against each of the other 8 measurements, per cell
  and level. For d = t_m − t_I, "I first" if d − 2.734 SE > 0, "m first" if d + 2.734 SE < 0 (95% two-sided,
  Bonferroni over the 8 pairs), and in either case only if |d| is at least the checkpoint spacing at the later
  crossing (16 steps to 2048, 64 after), because interpolation inside a gap has a shape-dependent error that
  resampling doesn't capture; otherwise unordered at this resolution. A measurement that rises but already starts
  at or above its threshold is reported as "raised baseline", not as "no rise".
- The training log keeps the last entry per iteration if a resume duplicated lines.
- **Across runs:** the order is "the same in every run" if no fixed pair is ordered one way in one run and the
  other way in another run by the rule above; pairs unordered in some runs are reported as such.
- Resolution: checkpoints every 16 iterations to 2048 and every 64 after. Nothing finer is claimed.

## Inputs

On `/workspace-global/induction-dense/` from `dense-pilot`: `data/train_rows_u4200.bin` (17.6 GB, SHA-256 in its
`.json`, checked after copying), `data/val_rows_512.npy`, `released/step{0…4000}` (15 released checkpoints with
their Hub commits). The committed prompt manifest in the code copy.

## Commands

```bash
set -euo pipefail
E=/workspace/persistence/$EXP_DIR
cd /workspace/persistence/induction
pip install -q --break-system-packages -r dense/requirements.txt
pip freeze > $E/pip_freeze.txt; nvidia-smi > $E/nvidia_smi.txt
(cd results/pythia/manifest && sha256sum -c SHA256SUMS) | tee $E/manifest_check.log
bash dense/run_full.sh $E main released pythia 1
```

## Expected outputs

`$EXP_DIR/`: `train_main.log`, `train_log_main.jsonl` (4096 lines), `run_main.json`, `compare_main.json`,
`summary_main/` and `summary_released/` (pythia.analyze outputs, a few MB), `agreement_main.json`, measurement logs,
`global_sizes_main.txt`. `/workspace-global/induction-dense/runs/main/step{N}/` (168 checkpoints × 282 MB = 47 GB)
and `meas/{main,released}/step{N}/` (per-checkpoint pythia.run outputs, about 30 MB each).

## Controls

- The released checkpoints themselves, measured by the same pipeline on the same families: the reference the
  replica is validated against.
- Within the measurements: control prompts (lag-matched distractor), norepeat prompts (recency/unigram control and
  non-induction spectral reference), B/C counterbalancing, patch identities (all from ind-core's pipeline).
- The variability runs (`dense-seed1`, `dense-seed2`, `dense-perm`) give the run-to-run scale against which the
  replica-to-released differences are read, and test whether the order of changes holds across runs.

## Success and failure criteria

The run succeeds if training reaches 4096 iterations with all 168 checkpoints, every checkpoint is measured, and
the summaries and agreement are written. The scientific readings are fixed above: usability by (a)–(d); the order
of changes by the crossing-time rule (jackknife interval of the difference excluding 0, Bonferroni over the 8
fixed pairs, and |difference| at least one checkpoint spacing).

## Time and cost

Measured in `dense-pilot` on 4 × H100: 450–490 thousand tokens/s per GPU under DDP, 81 s for 64 iterations
including start-up, so 4096 iterations ≈ 75–85 min on 4 GPUs (checkpoint saving runs in a background thread).
Measurement: ind-core's pilot measured about 100 s per primary cell per checkpoint on one H100 with patching on
8192 families, so about 200 s per checkpoint; 183 checkpoints / 4 GPUs × 200 s ≈ 2.6 h. Copies and analysis
about 20 min. Expected about 4.3 h; cap 8 h (1.9×). 4 × H100 at $4.39/h = $17.6/h: expected $75, worst case 4 ×
H200 ($5.29/h) for 8 h = $169, under the $190 budget.

Timing check: the trainer prints tokens/s every 16 iterations; if the first 256 iterations run below 300 thousand
tokens/s/GPU (1.5× slower than the pilot), the run continues (the cap still covers 2 h of training); if time
then runs short, the replica checkpoints not yet measured are measured on a second pod from the global volume (the
released checkpoints, measured first, are not dropped).

## If something fails

- Training crashes: rerun `run_full.sh`; the trainer resumes from `resume.pt` (written every 256 iterations), and
  copied checkpoints are skipped.
- A measurement shard fails a checkpoint: pythia.run logs it and continues; rerun the measure step for the missing
  steps (finished steps have DONE and are skipped).
- Near the cap: the worker publishes `$EXP_DIR`; checkpoints and measurements already on the global volume are
  complete (DONE last). Missing measurements are run on a second pod (an amendment) from the global volume.
- The pod dies during training: a new pod retrains from step 0 under a new run name (`main-r2`); the partial
  checkpoints of the first attempt stay on the volume, labelled as such, and are not mixed with the new run.
- Out of GPU memory in measurement: lower `--batch_tokens` (an amendment).
- Nothing waits for the user.

## Fixed rules

- The recipe (RECIPE.md as validated by `dense-pilot`), the checkpoint schedule, the manifest, the family counts
  and the select/eval split are not changed.
- The usability criteria, the onset rule, the measurement list, ℓ* and the ordering rule above are not changed
  after the curves are seen; anything chosen afterwards is an amendment and exploratory.
- Float32 with TF32 off in every measurement forward pass (pythia.run's default).

## Questions asked before launch

None: the user's brief gives a standing go-ahead for every experiment in it with no compute cap (PLAN.md ground
rule 2); PLAN.md P8 and the worker prompt specify this run.

## Review

Experiment-reviewer, 2026-12-02 (dense-main and the three variants together). First pass, "needs revision":
- P0 the ordering rule (non-overlapping onset brackets) had no uncertainty and could not fail: replaced by
  `dense/order.py`, interpolated crossing times on the full sample and 32 delete-one-block jackknife replicates
  (blocks shared with the spectra), fixed pairs (I against each other measurement), Bonferroni z = 2.734, a 5-SE
  rise gate; the cross-run reversal rule uses the same intervals.
- P0 the usability criteria could not fail for a run that is not the released run: added (d), calibration
  against dense-perm (same init, other order) on parameter distance and against perm and both seeds on |ΔI|,
  evaluated for all four runs, with the reading when only (d) fails stated in advance.
- P1 forward reference to unfinished pilot results: the Hypothesis now gives the pilot's numbers, including the
  failed-then-amended step-64 rule.
- P1 A100 would exceed the cap: dropped from all four GPU lists.
- P1 measurements lost on a failed step or at the cap: `run_full.sh` copies measurement folders with DONE to the
  global volume every 5 min, and a failed measurement step no longer stops the script.
- P2s: one ℓ* for all runs, recomputed by `order.py` (not analyze's per-run ℓ*); checkpoints copied only once at
  or before the last resume point (`resume_it.json`), `tee -a`, a dead pod retrains under a new run name; stale
  `agree.py` docstring.
Re-check: earlier P0/P1 resolved; one new P1 fixed: `order.py` could call orders finer than the checkpoint spacing,
so an order now also needs |d| ≥ the spacing at the later crossing. P2s fixed: stale text in "Success" and "Time
and cost", "raised baseline" label, edge-patch docstring, last-entry-per-iteration note. Not done (P2): comparing
the jackknife SE of I's crossing with a bootstrap SE on real data; left for the analysis write-up.

## Amendments

- 2026-12-02 02:00 UTC, text only, after launch: the Hypothesis's description of the pilot's step-1000 order check
  ("one update early, consistent with an fp16-overflow skip") was withdrawn after the pilot write-up's fact-check
  (the same shape appears at steps 2000 and 3000); it now reads "inconclusive at step 1000". Nothing in the run
  changes.

## Outcome

Run 2026-12-02 01:19–05:06 UTC on 4 × H100, about $67. Write-up: [README.md](README.md) (covers all four dense runs).
- Training: 4096 updates, no fp16 overflow; 168 checkpoints and the 15 released checkpoints measured, 0 failures.
- Usability (a)–(d): **all hold**, so the replica is usable as a dense view of the released run. (a)–(c) also hold
  for the seed and perm runs; the discriminating evidence is parameter distance (main 0.076/0.161 vs perm
  0.209/0.341 at 512/1000) and I at step 512 (0.019 vs released 0.020; seeds 0.006/0.009).
- I crossing in the replica: onset 634, half-rise 721 (random filler); 632 / 741 (natural).
- Order: I, Δmatch, the layer-3 edge patch and the match−norepeat PR difference at resid_post_3 are unordered at
  onset in every run and cell (within ~10 steps, below the 16-step spacing); Δcontrol's onset precedes I by
  120–340 steps (a slow ramp). The order is the same in every run for 7 of 8 pairs; I vs the match−control PR
  difference at resid_post_3 conflicts across runs.
- Jackknife SE of crossings agrees with bootstrap except the natural-filler half-rise of seed1/seed2 (~14 steps vs
  ~1), caused by I flattening at the threshold.
