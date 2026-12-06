# patch-dense: the order in which the copying-circuit measurements move, on the dense replicas

With checkpoints every 16 steps, the rise that the released checkpoints place between 512 and 1000 splits into three
groups. The groups come in the same order in all four replicas, but the lags between them differ by up to about 80
steps between replicas. In three of the four replicas, sixteen steps can't order the measures inside the last group. In `seed1`'s random cell, K@3 leads the layer-3 value patch by 21 steps and the value patch trails I by 39 (see Caveats for how much of that depends on the grid).

1. **The key signals rise first.** These are the layer-2 previous-token head's attention to the preceding token, and
   the source-aligned key structure at the source position after layer 2 (c(d) at resid_post_2). They reach half
   their rise about 100–280 steps before the behaviour.
2. **Then the copying heads' attention and the decoder.** The top layer-3 copying head's attention from the query to
   the source (match − control) and the held-out source-token decoder follow, about 50–115 steps before the behaviour.
3. **Then the causal measures, with the behaviour.** The key transfer into layer 3 (K@3), the layer-3 value patch
   and the behavioural index I rise together. Sixteen steps can't order them: in nearly every replica and cell their paired crossing times differ by 1–10
   steps, with intervals inside ±16 steps. The exceptions are in `seed1` (see Question 2).

So the key information is present at the source well before the layer-3 heads read it and before the behaviour
moves (Question 1). The causal use of that key, which can only be measured through the layer-3 reader, moves with
the read and the behaviour.

At half-rise, the three primary pairs that put the key signals before the read and the behaviour resolve in the same
direction in all four replicas and both filler cells (Question 2). At onset, pair 2 can be ordered only on `main`. The pre-registered criterion "the same order holds in all
four runs" is still not met for any pair. That criterion also requires `main`'s lag to fall inside every other
replica's interval. Those intervals, which reflect only which evaluation prompts were sampled, are 3–21 steps wide,
while the lag itself varies between replicas by up to about 80 steps. The head-level pair (a single previous-token
head against a single copying head) has no consistent order at half-rise.

*Fact-checked on 2 December after the raw outputs were deleted, against the committed json, tables and curves; 11
statements were corrected (mainly `seed1`'s exception in the last group, the grid-dependence of the crossings, and the
reading of the PR and alignment curves) and three caveats added.*

The definition, fixed rules, reading rules and Amendment 1 are in [EXPERIMENT.md](EXPERIMENT.md). The full output is
[`results/patch/dense_order.json`](../../results/patch/dense_order.json), with every measurement in every run and
cell tabulated in [tables.md](tables.md). The per-run curves (33 replicates each) are in [summary/](summary/). Raw
per-family outputs were written to `induction/runs/patch-dense/` (18 GiB, not committed) and were deleted on 2 December
after the analysis was committed ([data-deleted-001](../../coordination/data-deleted-001.md)), so `patch.dense_curves`
no longer runs as written.

## Setup

**Replicas.** `ind-dense` trained four replicas of the first 4096 steps of pythia-70m with the published recipe,
with checkpoints every 16 steps up to 2048:

- `main`: released step-0 weights and the published data order;
- `seed1` and `seed2`: fresh initialisations, which have their own head indices;
- `perm`: released step-0 weights with a permuted data order.

They are replicas, not the released Pythia-70M.

**Prompts and readout.** These are the same as in [patch70m-main](../patch70m-main/README.md). Each prompt family
holds match, control and norepeat prompts with source token B or C. The readout is the margin
m = logit_C − logit_B at the query. I = Δmatch − Δcontrol, where Δ is the change in m from swapping the source.
Both primary cells are decoy-first with source-to-query distance 32, one with random filler and one with natural
filler. The random cell is primary and the natural cell is a replication.

**What was computed:**

- **P5 on `main`.** P5 ran at every 16 steps from 512 to 1024, plus 256, 384, 1000, 1280, 1536 and 2048, on the
  6144 eval families of each cell. It gives:
  - per-head value patch and edge knockout at layers 2–5;
  - the key transfer K per layer;
  - the per-head key transfer measured at the source (KZS) at layers 0–3;
  - attention at both the source and the query.
- **P6 on `main`.** P6 ran every 16 steps from 256 to 2048, plus steps 0 and 1000. It gives:
  - source-aligned key structure c(d) and paired-difference alignment, per distance band;
  - the decoder;
  - same-layer and cross-layer alignment;
  - the fixed-lag pooled average.
- **The other replicas.** They used every 16 steps from 512 to 1024 plus 384, 1000, 1280 and 1536 for P5, with every
  second eval family (3072). They used every 16 steps from 384 to 1536 plus steps 0 and 1000 for P6.
- **Behaviour and spectra.** I, the layer-3 all-heads value patch and the participation-ratio (PR) differences come
  from `ind-dense`'s `meas` outputs at all 168 checkpoints.

Candidate heads were chosen on the `select` families at step 4096 with the existing rule. The top previous-token
head is L2H1 in `main` and `perm`, L2H6 in `seed1` and L2H2 in `seed2`. The top copying head is L3H6 in `main` and
`perm`, L3H5 in `seed1` and L3H7 in `seed2`.

**Crossing times.** Each curve is baselined at its first grid step and normalised by its own peak inside the window
(≤ 2048 on `main`, ≤ 1536 elsewhere). Two quantities are computed from it:

- the plan's onset (10% of the peak) and half-rise (50%) rules, which give the grid interval that contains the
  crossing. That interval is 16 steps through the rise and wider below 512 and above 1024;
- an interpolated crossing time, per jackknife replicate (full sample plus 32 delete-one-block replicates).

**Pair classification.** Two measurements A and B are compared on their common grid, with d = t_B − t_A and the
interval d ± z·SE (z = 2.865 for the 12 primary tests per run and cell). The pair is classified as:

- "A first" (or "B first") if the interval excludes 0 and |d| ≥ s;
- "together within 16 steps" if the whole interval lies inside (−s, s);
- otherwise "not resolved".

Here s is the larger of 16 and the local grid spacing.

## The order on `main`

![Normalised curves on the dense axis](../../figures/fig_dense_order.png)

The figure shows each curve minus its first value, divided by its own peak, on 384–1536. The large panel is `main`'s
random cell, and the small panels are `main`'s natural cell and the random cell of each other replica. Circles mark
the half-rise crossing ± jackknife SE and triangles the onset crossing.

The steepest curves rise in a clear sequence:

- the key structure at the source (green) peaks at step 624 and then decays to about a quarter of its peak;
- previous-token attention (orange) has nearly saturated by 700;
- the decoder (grey) rises next;
- the top copying head's value patch, K@3, the layer-3 value patch, the previous-token head's K and I (pink, red,
  brown, purple, blue) rise last, close together.

The table gives the half-rise crossing ± SE, with the plan's 16-step interval in brackets, for the random cell. An
"e" marks a curve whose peak inside the window falls on the window's last step, so its true peak, and with it the
half-rise, may be somewhat later.

| measurement | main | seed1 | seed2 | perm |
|---|---|---|---|---|
| key at the source, c(d) m−c at resid_post_2 | 501 ± 1 (496–512) | 560 ± 2 (560–576) | 554 ± 1 (544–560) | 505 ± 3 (496–512) |
| previous-token attention, top head | 565 ± 1 (560–576) | 639 ± 1 (624–640) e | 637 ± 0 (624–640) e | 574 ± 1 (560–576) |
| copying-head attention to the source (m−c) | 647 ± 1 (640–656) e | 722 ± 2 (720–736) | 683 ± 1 (672–688) | 653 ± 1 (640–656) |
| decoder accuracy | 649 ± 1 (640–656) | 730 ± 2 (720–736) | 674 ± 1 (672–688) | 660 ± 1 (656–672) |
| top copying head, value patch | 706 ± 1 (704–720) | 782 ± 2 (768–784) | 801 ± 2 (800–816) e | 712 ± 1 (704–720) |
| key transfer K@3 | 715 ± 1 (704–720) | 774 ± 2 (768–784) | 731 ± 1 (720–736) e | 721 ± 2 (720–736) |
| I | 721 ± 1 (720–736) | 795 ± 1 (784–800) | 747 ± 1 (736–752) | 728 ± 1 (720–736) |
| layer-3 value patch, all heads | 723 ± 1 (720–736) | 834 ± 1 (832–848) | 748 ± 1 (736–752) | 729 ± 1 (720–736) |
| top previous-token head, K at the source (KZS) | 738 ± 2 (736–752) | 785 ± 2 (784–800) | 768 ± 1 (768–784) e | 747 ± 2 (736–752) |

Onsets keep the same grouping:

- I's onset falls at 634, 694, 658 and 642 (plan intervals 624–640, 688–704, 656–672 and 640–656);
- K@3 and the layer-3 value patch have their onsets within 11 steps of I's in every replica;
- previous-token attention has its onset at 267–365, on a 64-step grid below 384;
- the key structure at the source has its onset at 301 on `main`. In the other replicas it has already started
  rising by 384, the first P6 step after 0, so their onset crossings (161–285) are interpolated across that gap.

The natural cell gives the same grouping, with every replica's I half-rise 11–37 steps later
([tables.md](tables.md)). The 37 is `seed1`, whose natural-cell I half-rise isn't well determined (see Caveats).

## Question 1: does the key arrive before it is read?

The pre-registered readings use the primary pairs on `main`'s random cell at half-rise.

| pair (A vs B) | onset | half-rise |
|---|---|---|
| 1. previous-token attention (L2H1) vs layer-3 value patch | A first, d = +369 [+366, +372] | A first, d = +151 [+147, +155] |
| 2. key at the source (resid_post_2) vs layer-3 value patch | A first, d = +337 [+330, +343] | A first, d = +222 [+218, +226] |
| 3. previous-token attention (L2H1) vs I | A first, d = +366 [+363, +369] | A first, d = +150 [+147, +154] |
| 4. K@3 vs layer-3 value patch (P5 grid) | together, d = +5 [+5, +6] | together, d = +1 [+1, +2] |
| 5. layer-3 value patch vs I | together, d = −4 [−4, −3] | together, d = −1 [−3, −0] |
| 6. KZS of L2H1 vs value patch of L3H6 | together, d = −9 [−10, −9] | B first, d = −31 [−35, −28] |

Pairs 1 and 2 are "A first" and neither is "B first", so by the pre-registered rule the key information arrives at
the source before the layer-3 heads read it. Pair 3 is "A first", so it also arrives before the behaviour moves.
The natural cell replicates pairs 1–5 with the same classifications: half-rise d = +174, +245, +174, +1 and +1.

Pairs 4 and 5 are where 16 steps doesn't resolve an order. The key transfer into layer 3, the layer-3 value patch
and I rise together, at onset and at half-rise. This doesn't contradict pairs 1–3, because K@3 and the per-head KZS
are measured by patching the source and reading the effect through layer 3. A key that the layer-3 heads don't yet
use has no effect to measure, so these measures can't move before the reader does. The reader-independent
measures, attention at the source and the key structure in the residual stream, are the ones that can show the key
arriving early, and they do.

Pair 6 compares single heads. The onsets are together, and at half-rise the top copying head's value patch is 31
steps ahead of the previous-token head's KZS. In the natural cell pair 6 is not resolved at half-rise
(d = −44 [−102, +14]).

The copying heads' attention also moves before their value effect, which wasn't a primary pair. In every replica and
cell, the top copying head's attention from the query to the source (match − control) reaches half-rise 51–94 steps
before I. The decoder reaches half-rise 65–116 steps before I. These are descriptive pairs against I at z = 1.96
([tables.md](tables.md), `pairs_vs_I` in the json).

## Question 2: is the order the same in all four replicas?

For this comparison `main`'s pairs were recomputed at the other replicas' window (W = 1536). Half-rise d per replica,
random cell:

| pair | main | seed1 | seed2 | perm |
|---|---|---|---|---|
| 1. previous-token attention vs layer-3 value patch | +151, A first | +158, A first | +98, A first | +152, A first |
| 2. key at the source vs layer-3 value patch | +222, A first | +273, A first | +194, A first | +224, A first |
| 3. previous-token attention vs I | +150, A first | +140, A first | +97, A first | +151, A first |
| 4. K@3 vs layer-3 value patch | +1, together | +21, A first | +2, together | +4, together |
| 5. layer-3 value patch vs I | −1, together | −39, B first | −1, together | −1, together |
| 6. previous-token head KZS vs copying head value patch | −31, B first | −4, together | +33, A first | −35, B first |

The pre-registered readings give the following:

- **Pairs 1–3: same direction, different lags.** All four replicas resolve them "A first" at half-rise, in both
  cells. "The same order holds in all four runs" is still not met, because `main`'s d lies outside at least one
  other replica's interval. For pair 1, `main`'s +151 is outside `seed1`'s [+154, +162] and `seed2`'s [+96, +100].
  The intervals, 3–21 steps wide, carry only the variation from which evaluation prompts were sampled.
  Between replicas the lag varies by tens of steps, which is training variation, and the jackknife doesn't see it.
- **Pair 2's onset can't be ordered outside `main`.** It is "not ordered: raised at grid start" in the other
  replicas, because their P6 grid jumps from step 0 to 384 and the key structure at the source has already started
  rising by 384. Their half-rises are all resolved.
- **Pairs 4 and 5 are together in all four replicas at onset,** in both cells. At half-rise they are together in
  three replicas. The exception is `seed1`, where K@3 reaches half-rise 21 steps before the layer-3 value patch and
  the layer-3 value patch reaches it 39 steps after I. In `seed1`'s natural cell, pair 4 is "not resolved"
  (d = +12 [+8, +16]) and pair 5 is together, so pair 5 meets "together in all four runs" at half-rise in the
  natural cell.
- **Pair 6, at the head level, is together in all four replicas at onset but has no consistent order at
  half-rise.** The single heads differ between replicas. At half-rise the copying head is first in `main`'s random cell
  and both of `perm`'s cells (by 31–67 steps), the previous-token head is first in `seed2`'s random cell (by 33), and the rest are together or
  not resolved. `seed2`'s random cell (+33) and `perm`'s natural cell (−67) are both flagged "peak at edge", as is pair
  4 in `seed2`'s random cell, so their half-rises may be somewhat later.

## Caveats

- **Half-rise depends on each measurement's own scale.** Attention is a probability that saturates near 1, while
  the patching effects and I are unbounded logit differences. A monotone change of scale moves a curve's 50% point,
  so orderings across measurements of different kinds depend on the scale each is read on. The three-group order
  is fairly robust to this, because most gaps between groups are 50–300 steps. The smallest is 30–36 steps, in
  `seed2` between previous-token attention and the decoder. Within the last group, K@3, the layer-3 value patch
  and I are all logit differences on the same prompt cells, though on different family subsets (I on all families,
  the value patch on eval, K@3 on every second eval family outside `main`), and they land together in three of the four replicas. In `seed1`'s random cell they don't: pairs 4 and 5 read +21 and −39.
- **The key structure at the source is transient.** On `main` its curve peaks at 624, as the readout begins to rise, and
  then settles near a quarter of that peak. The other replicas look the same in the figure. Its half-rise is
  measured against that transient peak. Why the key structure at resid_post_2 falls once the circuit forms is not
  tested here.
- **Previous-token attention is still creeping up at 1536 in `seed1` and `seed2`.** So its peak in the window is at
  the edge ("e"). The curves are near saturation by 800, so the bias in its half-rise is small next to its 97–158
  step lead.
- **`seed1`'s natural-cell I half-rise isn't well determined.** The normalised curve sits at 0.498–0.500 from step
  800 to 832, so the crossing can land anywhere in 800–848. The bootstrap SE of I's half-rise is 14.5 steps, against
  0.7 from the jackknife. This matters for pair 5 in `seed1`'s natural cell (layer-3 value patch vs I, on the `meas` grid). There it
  is "together" (d = −5) only because I crosses at 832. The value patch isn't flat at 800–832, so if I crossed at
  800 the pair would read d ≈ −37. The natural cell is replication-only, and pair 3 there is computed on the
  attention grid, where I crosses at 776, away from the plateau.
- **The PR differences and the paired-difference alignment don't give usable crossing times.** These are relative PR
  m − n at ln_final, relative PR m − c, and the paired-difference alignment. Their step-to-step noise is comparable
  to their rise. On `main`'s random cell, relative PR m − n at ln_final first dips (to −0.096 at step 832) and then
  drifts up. The dip is the larger excursion, so its 723 ± 1 crossing is the half-point of that dip. In the other
  replicas' random cells the later upward excursion is the larger one (in `perm` only barely: +0.109 against
  −0.107), so the crossing lands at 1097–1357 and times a different feature of the curve. Relative PR m − c at
  ln_final has no well-defined crossing (SE about 1100–1200 steps on `main`'s random cell, "no rise detected" in four
  of the eight cells); at resid_post_3 its crossings have small SEs but scatter from 680 to 1993 across replicas and
  cells. The paired-difference alignment (match − control) rises to a small positive bump around steps 670–740 in
  `main`, `seed2` and `perm`, then turns negative after about step 1000 in every replica. Its largest excursion is
  negative in `main`, `seed1` and `perm` (in `seed1` it is negative throughout), so its "half-rise" crossings,
  659–1348, time the positive bump in `seed2` and the negative drift elsewhere; the figure plots it sign-flipped where
  the negative excursion is larger. These measures enter no order claim. Relative PR m − n at the residual after
  layer 3 is smoother and does have tight crossings. Its half-rise falls at 752–839 in the random cells, 10–44 steps
  after I, and at 711–787 in the natural cells, 23–46 steps before I ([tables.md](tables.md)).
- **`seed1`'s last-group exception depends on the grid.** The layer-3 all-heads value patch is measured on two grids.
  On the `meas` grid its half-rise is 834 (peak at 1424), and over steps 800–832 it sits at 0.44–0.50 of that peak,
  the same kind of shallow stretch as `seed1`'s natural-cell I; on the P5 grid (peak at 1280, no step at 1424) it is
  795, and value patch vs I reads −16.5 [−20.0, −13.1] instead of −39. Across all runs this value patch shifts 5–50
  steps between the two grids (random cell 723/716, 834/795, 748/733, 729/724; natural 740/721, 837/787, 762/735,
  738/727), so own-grid crossings in the main table aren't comparable at the 16-step level when two curves sit on
  different grids (K@3 and the per-head value patch on the P5 grid; I and the all-heads value patch on `meas`).
- **The per-head measures don't all fit the three groups.** The top copying head's value patch reaches half-rise
  66–75 steps after I in `seed2` (L3H7, "B first" in both cells), and the top previous-token head's KZS lags I by
  22–69 steps ("B first") in `main`'s random cell and both cells of `seed2` and `perm`.
- **The other replicas have less power than `main`.** Their P5 used half of the eval families, which widens their
  intervals.

## Controls

- **Checkpoint identity.** At every P5 step in every replica, the P5 clean margin equals the `meas` margin on the
  same families (max |diff| = 0.0, required ≤ 1e-3).
- **Two values of the same quantity.** On `main` the layer-3 value patch from `meas` and from P5 agree exactly
  (max |diff| = 0.0). On the other replicas, where P5 uses every second family, the largest differences are
  0.04–0.28 logits, or 0.8–2.6 P5 SEs, over 37 checkpoints.
- **The layers 0–2 screen.** The all-heads value patch at layers 0–2 stays below 6e-3 logits in the window in
  every replica and cell, far below the 0.5-logit screen. So the key-at-the-source reading of pair 2 is allowed in every
  replica.
- **Bootstrap against jackknife.** For I's crossing, the bootstrap SE is 0.3–0.4 steps at onset and 0.7–1.6 steps at
  half-rise, comparable to the jackknife's 0.3–0.5 and 0.7–1.3 steps. The one exception is `seed1`'s natural cell (above).
- **Completeness.** All 171 queue tasks finished, every slot log reports 0 failed, no
  `queue_failed.txt` was written, and `missing_tasks.txt` is empty.

## Reproduction and cost

Code: `patch/run.py`, `patch/p5.py` and `patch/dense_curves.py` on the pod, and `patch/dense_order.py`, `patch/plot.py`
(`fig_dense_order`) and `experiments/patch-dense/tables.py` on the coordinator. Hashes of the pod-side code are in
[code_sha256.txt](code_sha256.txt); the coordinator-side `patch/dense_order.py` (after Amendment 1), `patch/plot.py`
and `tables.py` that produced the json, figure and tables are the versions in commit 864051e. The environment is in [pip_freeze.txt](pip_freeze.txt). The job is
[job.sh](job.sh) with [run_queue.sh](run_queue.sh), and the task list is [tasks.txt](tasks.txt). After the job:

```
cd induction
python3 -m patch.dense_order --curves experiments/patch-dense/summary --out results/patch/dense_order.json
python3 experiments/patch-dense/tables.py results/patch/dense_order.json > experiments/patch-dense/tables.md
../.venv/bin/python -m patch.plot --dense_curves experiments/patch-dense/summary \
    --dense_order results/patch/dense_order.json --out figures
```

The job ran on one 8×H100 pod (EUR-IS-3), from 06:07 to 09:27 UTC on 2026-12-02. That was about 5 min of start-up, a
3 h 08 min job (package installation, the queue and the four reductions) and 7 min of collection and teardown. At $35.12/h that comes to about $117. The estimate was about 3.3 h and $115.
