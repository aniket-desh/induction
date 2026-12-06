# Dense replicas of Pythia-70M's first 4096 steps: induction appears around step 630–700, and four measurements start within one checkpoint spacing of each other

A replica of Pythia-70M's training, run from the released step-0 weights on the published data order with a
checkpoint every 16 steps, passes every pre-registered check against the 15 released checkpoints up to step 4000.
So its dense checkpoints can be read as a view inside the released 512→1000 gap.

On the random-filler cell, key-dependent copying I starts rising at step 634 in the replica (10% of its maximum)
and is half-way at step 721. Three other measurements start within 4 steps of I, under the 16-step checkpoint
spacing, so their order isn't resolved:

- Δmatch;
- the source→query edge patch at layer 3;
- the relative participation-ratio (PR) difference between match and norepeat prompts at `resid_post_3`.

In the three variability runs (two new initialisations and a permuted data order), and on the natural-filler cell,
the same measurements start within about 10 steps of I and are again unordered. The one exception is seed1's PR
difference on random filler, which fails the rise test for a reason explained below.

Measurements that do separate from I:

- **Δcontrol** starts 120–340 steps before I in every run, but it's a slow ramp that begins around step 128, not
  a separate event.
- **The PR differences at `ln_final`** are ordered after I at onset on random filler (match vs norepeat) and on
  natural filler (match vs control). At half-rise the match-vs-norepeat differences at `ln_final` and
  `resid_post_3` come before or after I's depending on the cell.
- **The match−control PR difference at `resid_post_3`** is ordered in opposite directions in different runs, so
  for that pair the order is not the same in every run.

![](../../figures/fig_dense_replica.png)

*Random-filler primary cell (`random_decoy-first_q128_d32`), 8192 families.*

- *A: held-out loss and I, each run minus released, at the released steps. The shaded bands are the limits of
  criteria (a) and (b). Criterion (a) applies only from step 64. Before that, the two new-initialisation runs sit
  outside its band, by up to 1.8 times the limit (seed1 at steps 0–8, seed2 at steps 0–16), as expected for
  different initial weights.*
- *B–D: one column per run over steps 0–4096. The released gap 512–1000 is shaded, and the black dots in the
  replica's column are the released checkpoints' I.*
- *E: the transition, steps 300–1300, with each curve divided by its own maximum over the run. The dotted lines
  are the onset (0.1) and half-rise (0.5) thresholds, and the dots are the half-rise crossings. Ticks along the
  bottom mark the dense checkpoints.*

## The runs

All four runs are 4096 updates on 4 H100s with the recipe in [`dense/RECIPE.md`](../../dense/RECIPE.md) and the
setting adopted in the pilot (`--micro 32 --match_grad_scale 1`). No update hit an fp16 overflow, so every update
was applied. Each run saved 168 checkpoints (every 16 steps to 2048, every 64 to 4096, and every released step),
and ind-core's P2–P4 pipeline measured all of them on the two primary cells at 8192 families, with no failures.

| Run | Initial weights | Data order | Folder |
|---|---|---|---|
| main (replica) | released step 0 | published | `dense-main` |
| seed1, seed2 | Pythia's init formulas, torch seeds 1 and 2 | published | `dense-seed1`, `dense-seed2` |
| perm | released step 0 | the same 4096 × 1024 rows, randomly permuted | `dense-perm` |

The cross-run analysis (agreement with released, crossing times, usability) is
[`dense-analysis`](../dense-analysis/). Its rules were fixed in this experiment's definition before any dense
curve was read.

## Does the replica track the released run?

Yes, by every pre-registered criterion. But most of the criteria are also met by runs that aren't the released
run, so the evidence that the replica is the released run rests on two of them: parameter distance, and I at step
512.

| Released-step check | main | seed1 | seed2 | perm |
|---|---|---|---|---|
| (a) largest \|loss − released\| at steps ≥ 64 (nats; limit 0.05) | 0.017 (step 256) | 0.028 (512) | 0.040 (1000) | 0.017 (256) |
| (b) largest \|I − I_released\| (logits; limit 2.55) | 0.88 (1000) | 1.24 (4000) | 1.60 (2000) | 1.28 (2000) |
| (c) I's onset and half-rise brackets equal released's | yes | yes | yes | yes |
| I at step 512 (released: 0.020) | 0.019 | 0.006 | 0.009 | 0.021 |
| Parameter distance to released at 512 / 1000 | 0.076 / 0.161 | 2.64 / 1.81 | 2.64 / 1.81 | 0.209 / 0.341 |
| Same, embedding only | 0.113 / 0.222 | 3.49 / 2.05 | 3.49 / 2.06 | 0.320 / 0.471 |
| Σ \|I − I_released\| at 512 and 1000 | 0.88 | 0.94 | 1.47 | 1.10 |

Loss is held-out cross-entropy on 512 rows × 2048 tokens of pile-uncopyrighted validation text. Parameter distance
is ‖θ_run − θ_released‖ / ‖θ_released − θ_0‖, relative to the released run's own update from step 0. I is on the
random-filler cell.

Criterion (d) holds:

- **Parameters.** The replica is under half of perm's parameter distance at both steps, overall (0.076 < 0.105,
  0.161 < 0.171) and on the embedding (0.113 < 0.160, 0.222 < 0.236).
- **I.** Its summed I error is the smallest of the four runs.

The replica therefore counts as *usable as a dense view of the released run* by the definition's rule.

Criteria (a)–(c) hold for every run, including the two with different initial weights. So they show only that
all four runs are Pythia-70M-like runs; they don't show that the replica is the released run. In particular, (c)
can't discriminate here, because I rises inside 512→1000 in every run.

The I part of (d) is weak evidence too. By step 1000 every run is on I's plateau, where I swings by about
±1 logit from one checkpoint to the next (panel B), and the replica's 0.88 at step 1000 is close to seed1's 0.92.

At step 512, where I has barely begun to rise, the two runs from the released initial weights match released
(replica 0.019, perm 0.021, released 0.020). Both new-initialisation runs are at a third to a half of it (0.006,
0.009). So I at 512 identifies the initial weights, not the data order. The replica's paired-bootstrap interval
for the difference is [−0.0014, −0.0006] logits: small, but it excludes 0.

Only the parameter distance separates the replica from perm. It's 2.7 times smaller at step 512 and 2.1 times
smaller at step 1000.

On random filler, the replica's relative PR difference vs norepeat at `resid_post_3` is within 0.004 of released at
every released step from 512 to 4000. On natural filler it's within 0.020. At `ln_final` the same quantity differs
from released by up to 0.04 on random filler, about as much as perm's difference (up to 0.056).

## When does induction appear?

The replica's crossing times, by `dense/order.py`, are 634 for I's onset and 721 for its half-rise. The released
run's brackets were only [512, 1000].

On random filler, the jackknife standard error of these crossing times over prompt families is 0.4–0.7 steps,
and a 2000-replicate bootstrap agrees (0.39 and 0.73). The bootstrap also agrees with the jackknife for every
run's onset on both cells, and for the half-rise of main and perm on natural filler.

It does not agree for the natural-filler half-rise of the two new-initialisation runs: the bootstrap SE is about
14 steps there, against a jackknife SE of 0.7–1.4. In seed1, I sits on a short plateau right at its half-rise
threshold (8.58, 8.61, 8.60 at steps 800–832, threshold 8.61). In seed2, I dips back below the threshold at step
800. The likely cause, inferred from these values (the analysis stores the bootstrap SE, not the individual
replicates), is that small resampling changes move the "last upward crossing before the peak" by tens of steps.
The delete-one-block jackknife, which changes each estimate only slightly, doesn't pick that up. So these two
cases show the jackknife underestimating the sampling error where I flattens near the threshold.

Separately, the order rule claims nothing finer than the 16-step checkpoint spacing, because linear interpolation
inside a gap has an error, set by the curve's shape, that resampling families can't see at all.

| I crossing (steps) | main | seed1 | seed2 | perm |
|---|---|---|---|---|
| random filler, onset / half-rise | 634 / 721 | 694 / 795 | 658 / 747 | 642 / 728 |
| natural filler, onset / half-rise | 632 / 741 | 694 / 832* | 657 / 801* | 640 / 745 |

\* bootstrap SE about 14 steps, as described above.

Run-to-run variation is larger than the sampling error. Permuting the data order moved I's crossings by 4–7
steps, and a different initialisation moved them by 24–91 steps.

How close the replica's 721 is to the released run's own (unobserved) half-rise isn't measured. The replica's small
parameter distance and its match at step 512 make it the best available estimate. The seed runs show that a run
which isn't the released one can be off by up to about 90 steps.

## In which order do the measurements change?

The order rule compares each measurement's crossing with I's. It calls "first" only when the Bonferroni-corrected
jackknife interval of the difference excludes 0 and the difference is at least one checkpoint spacing (16 steps up
to 2048, 64 after). Each entry gives the four runs' calls and the range of d = t_m − t_I in steps. The
natural-filler half-rise calls for seed1 and seed2 rest on jackknife intervals that are too narrow (see above).

| Measurement m | random, onset | random, half-rise | natural, onset | natural, half-rise |
|---|---|---|---|---|
| Δmatch | unordered in 4/4 (d −4 to −3) | unordered 4/4 (−1 to 0) | unordered 4/4 (−4 to −2) | unordered 3/4; I first by 28 in main |
| edge patch m−c, layer 3 | unordered 4/4 (+2 to +10) | unordered 3/4; I first by 39 in seed1 | unordered 4/4 (+2 to +8) | unordered 4/4 (−7 to +5) |
| rel. PR m−n, `resid_post_3` | unordered 3/4 (−3 to −1); seed1 no rise | I first by 16–37 in 3/4; seed1 no rise | unordered 4/4 (−8 to −5) | m first by 29–74 in 4/4 |
| Δcontrol | m first by 252–340 in 4/4 | I first by 389–644 in 4/4 | m first by 124–192 in 4/4 | I first by 716–821 in 4/4 |
| rel. PR m−c, `resid_post_3` | **conflict**: I first in seed1, perm; m first in seed2 (by 53); main unordered | **conflict**: same pattern (m first by 67 in seed2) | **conflict**: I first in main, perm; m first in seed1 (by 65), seed2 (by 20) | **conflict**: I first in 3; m first by 105 in seed2 |
| rel. PR m−c, `ln_final` | I first or unordered (d +10 to +1276) | I first or unordered | I first 4/4 (+898 to +1332) | I first 4/4 |
| rel. PR m−n, `ln_final` | I first 4/4 (+315 to +2370) | I first 4/4 | m first in main by 17, else unordered | m first by 36–66 in 4/4 |
| two-way copy accuracy, match | raised baseline in 4/4 | raised baseline | raised baseline | raised baseline |

"Raised baseline" means copy accuracy rises but already starts above 10% of its maximum at step 0, so it has no
onset crossing. "No rise" is the rule's 5-SE gate (explained below for seed1).

By the definition's cross-run rule, the order is the same in every run if no fixed pair is ordered one way in one
run and the other way in another. That holds for 7 of the 8 pairs on both cells, at both levels. It fails for I
against the match−control PR difference at `resid_post_3`, which rises only slightly. Its crossings fall anywhere
from step 605 (seed2) to 3746 (seed1); seed2, and seed1 at the natural-filler onset, place it before I, while
other runs place it after.

What the consistent pairs show:

1. **I, Δmatch and the layer-3 edge patch start together.** In every run and on both cells, Δmatch's and the edge
   patch's onsets are within 10 steps of I's and unordered. The largest gap between any two of the three is 14
   steps, in seed1 on random filler. At half-rise, Δmatch and the edge patch are within 7 steps of I in 13 of the
   16 run × cell × measurement cases. The exceptions are 13–39 steps; two are ordered "I first" and one is
   unordered.

   That Δmatch tracks I is expected. Per family, I is Δmatch minus Δcontrol, and Δcontrol is about 0.2 logits
   during the transition while Δmatch rises past 10, so the two nearly coincide by construction. The edge patch
   measures the source→query path, and it turns on in the same 16-step window.
2. **The match−norepeat PR difference at `resid_post_3` starts with I as well.** Its onset is within 8 steps of
   I's in every run and cell where it passes the rise gate.

   Its half-rise is ordered, but in opposite directions on the two cells: 16–37 steps after I on random filler,
   and 29–74 steps before I on natural filler (the 45 and 74 for seed1 and seed2 come from the unreliable
   half-rises). A half-rise is measured against the run's maximum, which for this curve comes hundreds to
   thousands of steps later (steps 1904–4096 on random filler). So the half-rise mixes the transition with slow
   later drift. Reading the onset as the cleaner measure is an interpretation made after seeing the curves.
3. **Δcontrol leads I at onset and lags it at half-rise, in every run.** It's about 0 until step 128 and rises
   fastest from step 256 to about 640, reaching 0.2. It then holds near 0.2 while I rises (panel E) and grows
   about three times more slowly after that, to a maximum of 0.6–0.7 around steps 3700–3900 (on natural filler
   it's 1.3–1.5, at steps 3712–4096). Its onset (350–380 on
   random filler) falls in the early rise and its half-rise falls in the slow late growth. So neither crossing
   marks a discrete change comparable to I's.
4. **The match-vs-x PR differences at `ln_final` are ordered after I on random filler and partly before I on
   natural filler.** The calls are consistent across runs by the rule.

   On random filler, though, the curves are non-monotone: a dip during the transition in three of the four runs
   (not seed1), a bump, then a drift below 0 by step 4000 (panel C). Their crossings scatter from step 668 to 3600
   across runs. My reading, after seeing the curves, is that these crossings place the run-wide maximum of a
   non-monotone curve, not a change that happens with the transition.
   On natural filler, the match−norepeat difference reaches half-rise 36–66 steps before I in all four runs.

## How it was done

- **Training:** `dense/train.py` (plain PyTorch DDP over HF `GPTNeoXForCausalLM`), run by `dense/run_full.sh` with
  the arguments in each run's `run*.sh`. The training logs are `train_log_<run>.jsonl`.
- **Validation at released steps:** `dense/validate.py compare` gives `compare_<run>.json` with loss, parameter
  distance and per-tensor numbers.
- **Measurement:** `pythia.run --ckpt_root` on every checkpoint, on the primary cells with 8192 families; the
  per-step outputs are on `/workspace-global/induction-dense/meas/<run>/`. `pythia.analyze` turns them into
  `summary_<run>/` and, for the released checkpoints, `summary_released/`.
- **Agreement:** `dense/agree.py` gives per-step agreement with released (paired bootstrap for behaviour, paired
  jackknife for spectra).
- **Order:** `dense/order.py` computes crossing times on the full sample and on the 32 delete-one-block jackknife
  replicates shared by all measurements, then applies the fixed pairs. It also gives a bootstrap SE of I's
  crossings.
- **Usability:** `dense/usability.py` evaluates criteria (a)–(d).
- **Layer:** the edge-patch layer ℓ* = 3 comes from pythia70m-main's summary (select split, step 143000), the
  primary source this experiment fixed (`dense-analysis/lstar.json`).
- **Figure:** `dense/plot.py`; the summaries and analysis JSONs it reads are copied to `induction/results/dense/`.

## How it was checked

- The usability criteria, the order rule and the cross-run rule were fixed in this experiment's definition and
  reviewed before any dense curve existed. None was changed after the results were seen.
- **Jackknife against bootstrap.** The bootstrap SE of I's crossings agrees with the jackknife SE in 14 of 16
  run × cell × level cases (0.3–1.6 steps). It's about 14 steps against 0.7–1.4 for the natural-filler
  half-rise of seed1 and seed2, for the reason given above.
- **Identity at step 0.** The replica's step 0 is the released step 0, and the comparison gives a loss difference
  of exactly 0 and an I difference of 0.000 there. At steps 1–64, where the runs have barely moved, I is 0.000 in
  both.
- **Completeness.** All 4 × 168 replica checkpoints and the 15 released checkpoints have a DONE marker on the
  global volume, and the measurement logs contain no failures.
- **Fact-check.** Two fact-check passes against the JSON files corrected 15 statements in a first draft and 5 in
  the second. The main ones: a
  closing claim that nothing but Δcontrol leads I (the natural-filler half-rises of two PR differences do), a
  jackknife-bootstrap agreement claimed for every run (it fails in two cases), and an onset spread of 4 steps
  claimed for all runs (it's up to 10).

## Not resolved

- **seed1's PR difference at `resid_post_3`** visibly rises during the transition, to about 0.13 by step 2000.
  Its jackknife SE grows from about 0.001 then to above 0.01 from step 2816 and 0.03–0.06 over steps 3392–3712,
  and after step 3800 it's 0.05–0.16. The run-wide maximum lands on one of those late spikes (0.31 at step 4032),
  which leaves the rise only 2.0 SE above step 0, so the fixed rule reports "no rise detected". The rule's output
  stands. A reading that excluded the late spikes would place the half-rise near step 875 (about 80 steps after
  I), but that is exploratory and wasn't run as a rule.

  What makes seed1's late spectra unstable wasn't investigated. seed1 also has a smaller plateau than the other
  runs, for both the edge patch (about 8 against 11–14 logits) and this PR difference (0.13 against 0.19–0.23).
- **The secondary onsets** (x_max taken from the released full-run analysis instead of from steps 0–4096) weren't
  computed. They would move the half-rises of measurements that keep growing after step 4096.
- **Ordering below 16 steps.** Onset crossing times are precise to under a step against family resampling, so the
  few-step gaps between I, Δmatch and the edge patch are stable under resampling. Whether they mean anything
  depends on the interpolation error inside a checkpoint gap, which isn't measured. The natural-filler half-rises
  above show a related problem: a crossing near a flat stretch of the curve can be uncertain by tens of steps even
  in sampling error, which the jackknife misses. Checkpoints every 2–4
  steps over steps 600–850 would settle it.
- **How far the replica's timing is from the released run's** inside the gap isn't measured; see "When does
  induction appear?".

## Judgement calls

- **4 GPUs instead of 8**, as in the pilot. Only the accumulation count changes, and the matched per-micro-batch
  gradient scale keeps each micro-batch's fp16 gradients at the original's magnitudes.
- **The permuted-order run reuses the same pool of rows.** By any step it has seen a random subset of the same
  4096 batches, so it varies the order, not the data distribution. Its 4–7-step shift in I's crossings measures
  the effect of order within that pool, from one permutation.
- **Leaning on onsets over half-rises** for the curves that keep drifting after the transition. The definition
  reads both levels and both are reported above. The emphasis is an interpretation made after seeing the curves.

## What this means

Inside the released 512→1000 gap, the onset of Pythia-70M's induction transition is resolved to the 16-step
checkpoint spacing. Four measurements begin to rise in the same 16-step window, around step 634 in the replica,
and none is ordered against I at onset in any run or cell:

- I;
- Δmatch, which nearly equals I here;
- the layer-3 source→query edge patch;
- the match-vs-norepeat PR difference at `resid_post_3`.

That window moves by up to about 60 steps between initialisations, and by under 10 with data order. Of the
measurements with a clean rise, only Δcontrol leads I at onset, in every run, and it's a gradual ramp. The
`ln_final` PR differences come hundreds of steps after I at onset (match vs norepeat on random filler, match vs
control on natural filler), but on random filler those curves are non-monotone and their crossings scatter widely
across runs.

At half-rise, the `resid_post_3` and `ln_final` match-vs-norepeat PR differences are ordered against I. They come
after I on random filler and before I on natural filler. This holds in every run where the pair is ordered,
except that seed1's `resid_post_3` curve has no detected rise on random filler, and the seed1 and seed2 calls on
natural filler rest on intervals that are too narrow. These half-rises depend on how the curves drift long after
the transition. The match−control PR difference at `resid_post_3` is ordered differently in different runs.
