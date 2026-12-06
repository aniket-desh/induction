---
name: patch-dense
title: Order of the copying-circuit measurements inside the 512-1000 gap: P5 patching and P6 alignment on the dense replicas (main, seed1, seed2, perm)
status: done
gpu: NVIDIA H100 80GB HBM3
count: 8
min_gpu_gb: 80
hours: 5
budget_usd: 200
disk_gb: 400
data:
secrets:
approved_utc: 2026-12-02T06:07:15Z
result: supported
finished_utc: 2026-12-02T09:39:44Z
writeup: induction/experiments/patch-dense/README.md
---

# Order of the copying-circuit measurements inside the 512–1000 gap: P5 and P6 on the dense replicas

## Question

`patch70m-main` found that in pythia-70m every aggregate causal measurement, the behavioural index I and the
source-token decoder rise between the released checkpoints 512 and 1000, with nothing released in between. Worker
`ind-dense` trained four replicas of the first 4096 steps with the published recipe, each with a checkpoint every 16
steps up to 2048:

- `main`: released step-0 weights, published data order. Validated against the released checkpoints.
- `seed1`, `seed2`: fresh Pythia-scheme initialisations, published order. Head indices are their own.
- `perm`: released step-0 weights, permuted data order.

These runs are called replicas, never "Pythia-70M". The questions are:

1. **Does the key arrive before it is read?** Does the key information arrive at the source position (the key
   transfer K into layer 3, and the layer-2 previous-token head) before the layer-3 heads read the source and
   before the behaviour moves? Or do they rise together even at 16-step resolution?
2. **Is the order the same in all four replicas?**

The measurements are the plan's onset and half-rise, applied to every measurement on the dense axis.

## Hypothesis

No direction is assumed. The induction-head story predicts that the previous-token step (K, the layer-2 head)
precedes the copying step (layer-3 value patch, copying heads) and the behaviour. `patch70m-main` could not order
them, and a shared phase transition would make them co-occur even at 16-step resolution. Both outcomes are
reported as found.

## What was looked at before this definition

No dense P5 or P6 output existed or was looked at. From `ind-dense`'s `pythia.run` outputs (`meas`), I looked at
two things:

- **I per run on the random primary cell.** It first reaches 10% of its maximum at steps 640 (`main`), 704
  (`seed1`), 672 (`seed2`) and 656 (`perm`), and 50% at 736, 800, 752 and 736. The maxima are 15.5 at 1344, 15.1 at
  1424, 15.8 at 1520 and 15.4 at 1200. This set the checkpoint windows.
- **The all-heads value patch and source residual patch per layer at step 4096, `select` split.** ℓ* = 3 in every
  run and both fillers (layer-3 value patch 7.3–15.7 logits). The source residual patch is unchanged through
  resid_pre.3 in every run, so layers 0–2 move nothing out of the source position at step 4096. `seed1` also reads
  3.9–5.8 logits at layer 4. This set the layers of the reduced P5 spec.

The pilot `patch-dense-pilot` ran on released checkpoints and on replica `main` at step 0 only (timing, identity
against `patch70m-main`, checkpoint loading).

## Method

Code: `induction/patch/` with the reduced P5 spec (`run.py` `SPECS`, `p5.run_batch(spec=)`), the reducer
`dense_curves.py` (worker) and the order analysis `dense_order.py` (coordinator), plus the pythia library unchanged
and `dense/order.py` (ind-dense's crossing rule, imported). Manifest `results/pythia/manifest`; float32, TF32 off.
Checkpoints are read in place from `/workspace-global/induction-dense/runs/<run>/step{N}/`. The cells are both
primary cells (`random_decoy-first_q128_d32` is primary, `natural_decoy-first_q128_d32` the replication) and, for
P6, the 14 decoy-first distance cells.

**P5, reduced spec `dense`.** Each item is match − control on `eval` families. All are definitions from
`patch70m-main`:

- per-head source→query value patch HV and edge knockout HK at layers 2–5, plus the all-heads knockout;
- key transfer K per layer (KEY: the source residual at resid_pre.l from the other key condition, l = 1–5);
- per-head output at the source from the other key condition (KZS) at layers 0–3. Layer 3 is included for a layer-4
  read, as in `seed1`;
- the clean run's attention probabilities A_h[q, s] and A_h[s, sk], which P5 always saves. A clean-run-only P5
  pass (spec `clean`: no patch, about one forward pass) also runs at steps 0, 64, 128, 192, 320 (`main`) and
  0, 64, 128, 192, 256, 320 (other runs). It gives the attention measures a baseline from step 0, so a
  previous-token attention that rises before the patching grid starts is seen.

P5 runs on the `eval` families only (`--p5_eval_only 1`), because every P5 measurement on the dense axis is read
on `eval`. K and KZS are read out through the logits, so they measure key information **that a later layer uses**:
a previous-token head with no reader yet gives K ≈ 0. The reader-independent measures of the previous-token step
are the previous-token attention A[s, sk] of the candidate previous-token heads, and the source-side alignment
c(d) at resid_post_2, before layer 3 reads the source (listed below).

The other P5 measures come from the replicas' `meas` outputs at every checkpoint: the all-heads source→query value
patch per layer (pythia.measure's `edge`, identical to P5's all-heads HV, checked in `patch-pilot`), the source
residual patch per layer, behaviour, and spectra. Not computed: per-head HV/HK at layers 0–1, whose all-heads patch
at those layers comes from `meas` as a screen, and the residual position map, HQ (except at step 4096), Rshuf, KEYsk
and KES.

**P5 at step 4096, spec `dense_sel`.** This adds the head output at the query (HQ, all layers) and runs on the
`select` families only, for the candidate-head rule.

**P6.** The same as `patch70m-main`: source-aligned c(d), paired-difference alignment (same layer and cross-layer,
source site resid_post_2, query site resid_post_3), pooled fixed-lag average, decoder (unembedding target,
unseen tokens), in distance bands d ≤ 8, 16–32, ≥ 64 and the primary cells. The distance-cell light patches are
off (`--p6_light 0`): they are not used here, and `meas` holds the primary-cell patches.

**Checkpoints and families.**

| run | P5 `dense` | P5 families | P5 `dense_sel` | P6 |
|---|---|---|---|---|
| main | 256, 384, every 16 from 512 to 1024, 1000, 1280, 1536, 2048 (39) | the 6144 eval families per cell | 4096, select (2048) | 0, every 16 from 256 to 2048, 1000 (115) |
| seed1, seed2, perm | 384, every 16 from 512 to 1024, 1000, 1280, 1536 (37) | every second eval family (3072; blocks kept) | 4096, select (2048) | 0, every 16 from 384 to 1536, 1000 (75) |

Eval-only P5 fills the 24 eval blocks 8–31 (128 or 64 families each). Every second family keeps them all, since
block(i) = floor(32 i / 8192) uses the original index. Replicates for blocks 0–7 repeat the full estimate.

**ℓ\* and candidate heads.** ℓ* = 3 in every run, by the pre-registered rule (the all-heads value patch, match −
control, maximal at step 4096 on `select`; already seen, see above). The candidate-head rule is the existing one,
applied at step 4096 on `select`, per run and cell:

- **Copying heads:** HQ (match − control) at least 0.2 × the largest head's.
- **Previous-token heads:** KZS transfer K, layers < 3, at least 0.2 × the largest. Layer-3 KZS is tracked but is
  not a candidate.
- **Top heads:** the largest of each. These are used for the primary pair 4.

Every head is also tracked, so a head that matters only early is not missed. Any head at layers 2–5 meeting the
copying criterion of `patch70m-main` at any P5 checkpoint up to 2048 joins the measured set. That criterion is a
value patch ≥ 0.5 logits with lo > 0 and a knockout ≤ −0.5 with hi < 0, match − control, eval, 95% jackknife
intervals. Likewise any layer 0–3 head with K ≥ 0.5 (lo > 0) at any P5 checkpoint up to 2048 joins, and any layer 0–2 head
whose previous-token attention A[s, sk] reaches 0.5 at any checkpoint in the window joins. That last rule needs no
reader. Heads are
tracked and timed on the same eval curves, so the tracked set is descriptive. Per-head patches at layers 0–1 are not
computed; the `meas` all-heads value patch at layers 0–2 is the screen for them (Controls).

**Measurements on the dense axis** (`dense_order.measures`), per run and cell:

| measurement | source | grid |
|---|---|---|
| I, Δmatch | `meas` behaviour (all families) | 16 steps |
| VP_all@3, the layer-3 all-heads value patch | `meas` edge (eval) | 16 steps |
| VP_all@3 on the P5 grid (consistency) | P5 | P5 grid |
| K@3, the key transfer into layer 3 | P5 KEY at resid_pre.3 | P5 grid |
| each candidate or tracked copying head's value patch | P5 HV | P5 grid |
| each candidate or tracked previous-token head's K | P5 KZS | P5 grid |
| each candidate or tracked previous-token head's attention A[s, sk], mean over the six prompts | P5 clean run | P5 grid |
| each candidate or tracked copying head's attention A[q, s], match − control | P5 clean run | P5 grid |
| c_src and a_src at resid_post_2, prim, match − control, since step 0 | P6 | P6 grid |
| VP_all@4 and K@4 (descriptive; `seed1`'s layer-4 read) | `meas`, P5 | as above |

c_src at resid_post_2 is a correlation between the source and query residuals, both at resid_post_2. Its match −
control is read as key information at the source because layers 0–2 move nothing from the source to the query:
the layers 0–2 screen (Controls) checks this in every run. a_src at resid_post_2 is then expected to be about 0,
which makes it a null check.

The attention measures are on their own grid: the P5 steps plus the clean-run steps from 0.
| decoder accuracy − 0.5, and match − control | P6 prim, resid_post_3 | P6 grid |
| a_src, dcross, c_src, cross (prim and bands), cpool (bands), match − control, since step 0 | P6 | P6 grid |
| relative PR, match − norepeat and match − control, at ln_final and resid_post_3 | `meas` spectra | 16 steps |

All jackknife replicates use the 32 family blocks. They pair across measurements of a cell (the same families
deleted), and the decoder and eval-only measures repeat the full estimate for blocks 0–7.

**Onset rule and order tests** (`dense_order.py`).

1. **Window.** Every peak search uses steps ≤ W, where W = 2048 for `main` and 1536 for the other runs: the last
   step that every measurement of the run has. Curves whose peak falls on the window's last step are flagged.
2. **Plan onset rule** (PLAN.md P2, `pythia.analyze.onset`) on [estimate, ±1.96 jackknife SE] of the change since
   the measurement's first grid step (Amendment 1), over its own grid inside the window. Onset (0.1) and half-rise (0.5) are reported as intervals of
   checkpoints: 16 steps through the rise on every run's grids.
3. **Interpolated crossing** (`dense.order.crossing`) of the baseline-subtracted curve x − x(first grid step), per
   replicate. The sign comes from the full-sample extreme, the threshold is the fraction times the curve's own
   peak, and the crossing is linearly interpolated in the gap where the curve last rises through it. A curve whose
   rise from the first grid step to its peak is ≤ 5 jackknife SE gets "no rise detected".
4. **Pairs on a common grid.** A pair whose crossing falls in the first common gap enters no order claim
   ("raised at grid start"): its rise may predate the grid. Own-grid plan onsets with no lower bound are flagged
   the same way in the measurement table. A pair (A, B) is computed on the **common grid** of the two measurements inside the
   window, with the baseline at the first common step, so both curves are sampled and peak-searched the same way.
   d = t_B − t_A per replicate, with a jackknife SE and interval d ± z·SE.
   - The spacing s is the larger of the two local grid spacings at the crossings, floored at 16 steps (every run
     has a 16-step grid through the rise, 512–1024 for P5).
   - "A first" requires the interval above 0 **and** |d| ≥ s; "B first" likewise.
   - "Together within s steps" requires the whole interval inside (−s, s). This is an equivalence test, so a wide
     interval does not count as simultaneity.
   - Anything else is "not resolved": the data do not order the pair at this resolution. Nothing finer than s is
     claimed.

**Primary pairs.** These are per run; the random cell is primary and the natural cell a replication. Each is tested
at onset and half-rise. "A first" means A's crossing precedes B's.

1. **Previous-token attention vs read:** the top previous-token head's attention A[s, sk] vs VP_all@3 (`meas`).
   This compares the previous-token step to the read, without needing a reader.
2. **Key at the source vs read:** c(d) match − control at resid_post_2 vs VP_all@3. This compares key information
   present at the source, as a representation, to the read.
3. **Previous-token attention vs behaviour:** previous-token attention vs I.
4. **Used key vs read:** K@3 vs VP_all@3 on the P5 grid. This tests key information that is used against the read.
   Both need the layer-3 reader, so an early K cannot be expected; the pair tests whether the used key information
   saturates first.
5. **Read vs behaviour:** VP_all@3 vs I.
6. **Head level:** the top previous-token head's K vs the top copying head's value patch.

That is 12 tests per run and cell, so z = 2.865 (Bonferroni, 95% familywise per run and cell). Every other
measurement against I is descriptive, at z = 1.96.

**Across runs.** Each primary pair is compared by position, because the heads differ per run. The report gives:

- whether d has the same sign in all four runs;
- whether `main`'s d lies inside each other run's interval;
- each run's classification;
- whether all four are "not resolved".

These are reported separately, because the other runs' P5 uses half the eval families (their grids match `main`'s
through the rise), so an order resolved on `main` can be "not resolved" there for lack of power alone. For this
comparison `main`'s primary pairs are recomputed with the other runs' window (W = 1536), so the peak-relative
thresholds use the same window in every run (`main_w1536` in the output). Pairs where a curve peaks on the window's
last step are flagged, and that caveat is carried into any order statement.

## Inputs

- Replica checkpoints `/workspace-global/induction-dense/runs/{main,seed1,seed2,perm}/step{N}/`, 168 each, `DONE`
  present.
- `meas` outputs `/workspace-global/induction-dense/meas/<run>/step{N}/`.
- Manifest `induction/results/pythia/manifest/`.

## Commands

```
orch exec <pod> --wait --name main -- 'bash $EXP_DIR/job.sh'
```

`job.sh` (in this folder) installs the requirements, records `pip_freeze.txt`, `nvidia_smi.txt` and
`code_sha256.txt`, runs `run_queue.sh` over all GPUs with the 4 h 10 min claiming deadline, then runs
`patch.dense_curves` for each run (window 2048 for `main`, 1536 for the others) into `summary/curves_<run>.npz`.

On the coordinator afterwards: `python3 -m patch.dense_order --curves experiments/patch-dense/summary --out
results/patch/dense_order.json`, the figure with `../.venv/bin/python -m patch.plot --dense_curves ... --dense_order
... --out figures`, and the write-up.

## Expected outputs

- `summary/curves_<run>.npz` (replicate curves, a few MB each).
- `results/patch/dense_order.json` (onset and half-rise intervals, crossings, heads, primary and descriptive
  pairs, cross-run consistency).
- `figures/fig_dense_order.{png,pdf}`.
- Logs, `tasks.txt`, `missing_tasks.txt`.
- Raw outputs in `runs/patch-dense/<run>/{p5,p5sel,p6}/` (not committed).

## Controls

- **Lag-matched control prompts** (match − control) for every measurement; norepeat for the PR differences.
- **Exact checks** from `patch-pilot` and `patch70m-main` hold for the same code. `patch-dense-pilot` checked that
  the reduced spec reproduces `patch70m-main` exactly at the layers it computes. The pilot used KZS at layers 0–2
  and ran all families; layer 3 and `--p5_eval_only` go through the same code path, and the P5-margin-vs-`meas`
  check covers every step of this run. The reducer asserts that select-only
  runs are used only for the head rule.
- **Checkpoint identity:** per P5 step, max |P5 clean margin − `meas` margin| over the same families. It must be
  ≤ 1e-3 logits, and it shows the `meas` outputs and the P5 run read the same checkpoint.
- **Two values of the same quantity.** VP_all@3 from `meas` and from P5 measure the same quantity by two code paths.
  On `main`, at shared checkpoints, max |diff| is reported; it is expected to agree within 1e-3 logits, because the
  families are the same and only the batching differs. On the other runs P5 uses every second eval family, so the difference is reported
  against its SE.
- **Screen for layers 0–2.** The `meas` all-heads value patch at layers 0–2 is reported as its maximum over the
  window. If it exceeds 0.5 logits (match − control), that is reported as a pathway the per-head data cannot
  attribute, and the c_src at resid_post_2 reading of pair 2 is then not made for that run.
- **Since-step-0 reading** of lag measures, with P6 step 0 in every run.
- **Bootstrap check of the jackknife.** For I, the bootstrap SE of the crossing over families
  (`dense.order.boot_crossing_se`, steps ≤ W) is reported next to the jackknife SE.
- Missing inputs (no step-4096 select run, no P6 step 0, a top head without per-head curves) produce an explicit
  status in `dense_order.json` instead of an error or a silent omission.

## Success and failure criteria

The run succeeds if every `main` task finishes and the reductions are produced. Missing tasks of the other runs are
listed, and the analysis runs on what exists, with the cross-run comparison limited accordingly.

Scientific readings, decided now:

1. **Question 1** is answered from the primary pairs on `main`'s random cell.
   - "The key information arrives at the source before the layer-3 heads read it" if pair 1 or pair 2 is "A first"
     at half-rise, and neither is "B first".
   - "Before the behaviour moves" if pair 3 is "A first" at half-rise.
   - "Rise together at 16-step resolution" only for a pair classified "together within 16 steps".
   - "Not resolved" is reported as such and is not read as simultaneity.
   - Pairs 4–6 are reported with their own readings: used key against read, read against behaviour, and head
     level.
   - Onset results are reported beside half-rise. Where they disagree, both are stated and the half-rise reading
     leads, because onsets sit where the curves are small and the relative noise is largest.
   - The natural cell is reported as a replication.
2. **Question 2:** per primary pair and level, with `main` at W = 1536, each run's d, interval and
   classification is reported.
   - "The same order holds in all four runs" requires `main` to be resolved ("A first" or "B first"), d of the same
     sign in all four runs, and `main`'s d inside every other run's interval, at half-rise. The report also counts
     how many other runs resolve in `main`'s direction.
   - "Together in all four runs" requires every run to be "together within s".
   - Four "not resolved" results are reported as "not resolved in any run". The descriptive band pairs
   share families with the primary cell under different block labels (32 blocks over 1024 families versus 8192),
   so their paired SE is approximate.
3. Every measurement's plan onset and half-rise intervals, crossing ± SE, and status are tabulated. Descriptive
   pairs against I are reported without a familywise claim.
4. A measurement whose curve has "no rise detected" or a "raised baseline" is reported as such and enters no order
   claim.

## Time and cost

The estimate uses `patch-dense-pilot`'s timings on one H100, for both primary cells:

- reduced P5 at 8192 families: 761 s;
- the same at every second family: 383 s;
- `dense_sel` on `select`: 292 s;
- P6 without light patches: 57 s, against 195 s with them.

Eval-only P5 takes 0.75 of those times, and KZS at layer 3 adds about 8%. Each task also loads its checkpoints,
about 10 s each.

| part | checkpoints | s each | GPU-s |
|---|---|---|---|
| main P5 | 39 | ≈ 627 | 24 450 |
| other runs' P5 | 3 × 37 | ≈ 320 | 35 520 |
| early clean-run attention | 23 | ≈ 15 | 350 |
| step-4096 head rule | 4 | ≈ 300 | 1 200 |
| P6, all runs | 340 | ≈ 60 | 20 400 |

That totals ≈ 81 900 GPU-s = 23 GPU-h, about 2.9 h on 8 H100s. With setup and the reductions it is about 3.3 h,
inside the target of about 4 h.

The work queue claims no task after 4 h 10 min. The longest task is two `main` P5 checkpoints, about 21 min, and
the reductions take about 15 min, so everything ends inside the 5 h cap. At about $35/h for 8 H100s the cost is
about $115, and at most $175 at the cap. Budget $200.

If the first `main` P5 tasks take more than 1.3 × the estimate (checked on `run_queue.log` at about 30 min),
the other runs' checkpoints are cut to every 32 steps by an amendment before they start; `main` is never cut.

## If something fails

- A failed task is listed in `queue_failed.txt`.
- If `main` cannot finish inside the cap, the other runs' P6 tasks are dropped first (they come last in the queue).
- A failed task is retried once automatically, by the queue's second pass. Claims without a result from an aborted
  launch are cleared at start.
- Nothing is changed in the definitions after results are seen without an amendment.

## Fixed rules

Everything above: checkpoint sets, families, spec, measurements, pairs, z values, spacing rule and reading rules.
PLAN.md ground rules apply. Call the runs replicas, never "Pythia-70M".

## Questions asked before launch

None.

## Review

Round 1, an independent reviewer (general-purpose agent, given the brief, the definition and the code). It found
1 P0, 5 P1 and 12 P2, all fixed before the timing section was filled in:

- **P0: pairs compared curves on different grids and peak windows.** K was on the P5 grid, VP_all and I on the
  16-step `meas` grid up to 4096. The reviewer showed that sampling one quantity on the two grids alone shifts
  half-rise crossings by 13–68 steps. Pairs now use the common grid inside a common window (W = 2048 / 1536), with
  a common baseline.
- **P1: K and KZS need the layer-3 reader,** so "key before read" was nearly untestable with them. Added the
  reader-independent previous-token attention and source-side c(d), as primary pairs 1–3. K is kept as "used key
  information" (pair 4).
- **P1: "unresolved" was read as "together".** Replaced with an equivalence rule.
- **P1: the cross-run comparison was confounded by power.** Replaced with sign agreement plus coverage of `main`'s d,
  with all-not-resolved reported separately.
- **P1: `seed1`'s layer-4 read.** KZS now covers layer 3.
- **P1: thresholds without a baseline.** Crossings now use x − x(first step).
- **P2:**
  - the two controls are now implemented;
  - a bootstrap check for I;
  - spacing floors (step 1000 made 8-step gaps);
  - explicit statuses for missing inputs;
  - a working retry, with stale claims cleared;
  - stdin redirected in the queue;
  - eval-only P5 (25% less compute);
  - deadline overrun checked against the timings;
  - the band-pairing caveat stated;
  - layers 0–1 screened;
  - the head-selection bias stated;
  - a checkpoint-identity check (P5 margin = `meas` margin).

Round 2, a fresh independent reviewer (general-purpose agent, given the fixed code and synthetic tests). No P0; it
verified every round-1 fix and the planted shifts. It found 3 P1 and 15 P2, all fixed:

- **P1: the attention measure had no baseline before 256/384.** Added the clean-run attention pass from step 0,
  and the first-gap rule.
- **P1: different windows across runs.** `main`'s pairs are recomputed at W = 1536 for the comparison, with
  peak-at-edge flags.
- **P1: the Q2 rule could be met by `main` alone.** It now requires `main` resolved, reports the count of runs
  resolving the same way, and gives "together" its own rule.
- **P2:**
  - explicit statuses instead of crashes (missing P6 step 0, missing select run, missing P5; fewer than 4 common
    steps reported per level);
  - pass/fail flags and an SE-scaled difference on the controls;
  - corrected consistency fields;
  - attention-based tracking of previous-token heads;
  - VP_all@4 and K@4 as descriptive measures;
  - the c_src at resid_post_2 reading and its screen stated;
  - corrected counts (75, 3 × 37, 24 eval blocks);
  - job.sh checks each reduction's exit status;
  - the pilot's coverage stated;
  - the claim-tag constraint stated in the queue;
  - the figure label fixed.

## Amendments

1. (2026-12-02, about 06:50 UTC, before any `patch-dense` output was seen; found while testing the table code on
   synthetic curves.) The plan onset rule in the measurement table is applied to the change since each
   measurement's first grid step (replicate-wise), the same baseline the crossings use. Before, it was applied to
   raw values. On raw values, any measurement with a nonzero step-0 level is flagged "raised at grid start" for
   that reason alone: the attention probabilities start near 1/T at initialisation, and the PR differences are
   nonzero at step 0. P6 lag measures are unchanged, since their first grid step is step 0.

## Outcome

Completed 2026-12-02 09:20 UTC: 171/171 tasks (every `main` task), no failures, all four reductions produced (run
succeeds). Write-up: [README.md](README.md); output `results/patch/dense_order.json`; tables [tables.md](tables.md);
figure `figures/fig_dense_order.{png,pdf}`. Readings, by the rules above:
1. Question 1 (`main`, random cell, half-rise). Key arrives at the source before the layer-3 heads read it:
   pair 1 A first (d = +151 [+147, +155]) and pair 2 A first (+222 [+218, +226]), neither B first. Before the
   behaviour moves: pair 3 A first (+150 [+147, +154]). Rise together at 16-step resolution: pair 4 (K@3 vs layer-3
   value patch, +1 [+1, +2]) and pair 5 (layer-3 value patch vs I, −1 [−3, −0]). Pair 6 (KZS L2H1 vs VP L3H6):
   together at onset, B first at half-rise (−31). Onsets agree with half-rise for pairs 1–5. The natural cell
   replicates pairs 1–5; pair 6 is not resolved there.
2. Question 2 (`main` at W = 1536). "The same order holds in all four runs" is not met for any pair: pairs 1–3
   resolve A first at half-rise in all four runs and both cells (3 of 3 other runs in `main`'s direction), but
   `main`'s d lies outside at least one other run's interval. "Together in all four runs" holds for pairs 4, 5 and 6
   at onset (both cells) and for pair 5 at half-rise in the natural cell; at half-rise in the random cell `seed1` is
   the exception for pairs 4 and 5. No pair is "not resolved in any run". Pair 2's onset is "raised at grid start"
   in the other runs (their P6 grid has no step between 0 and 384).
3. All measurements are tabulated. Previous-token attention and c(d) at resid_post_2 reach half-rise about 100–280
   steps before I; the copying heads' query→source attention (51–94) and the decoder (65–116) precede I in every
   run and cell (descriptive, z = 1.96).
4. Relative PR m − n at ln_final, relative PR m − c and the paired-difference alignment rise noisily, with crossings
   ill-determined or set by single-step spikes; they enter no order claim.

Controls: P5 clean margin = `meas` margin (max |diff| 0.0) at every P5 step of every run; layer-3 value patch `meas`
vs P5 0.0 on `main` and 0.8–2.6 SE on the other runs; layers 0–2 screen max 0.0056 logits (< 0.5); bootstrap SE of
I's crossing matches the jackknife except `seed1` natural half-rise (14.5 vs 0.7, a plateau at 0.50).

Cost: 3 h 20 m on 8 x H100 at $35.12/h, about $117 (estimate $115; budget $200). Pod finished.
