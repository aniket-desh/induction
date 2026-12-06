# Post-jump divergence on other Pythia runs: replicated, inside the pre-registered window

The pre-registered pattern from pythia-70m holds in all five runs that hadn't been looked at: seeds 1, 2 and 3 of
pythia-70m, pythia-70m-deduped and pythia-160m. All 10 decisions read "replicates": 5 models × 2 context lengths, each
for both PR and entropy effective rank. Under the rule fixed in advance (replicated if at least 4 of 5 models
replicate), the overall verdict is **replicated**. In every run, the final-layer activations at repeated-trigram
positions show the same sequence:

- no change relative to the first occurrence of the same trigram from step 0 to the jump;
- a small rise in PR across the jump;
- a drop of 14–25 points in relative PR by steps 5000–20000 at 96 tokens of context (8–16 points at 512);
- a drop that the placebo pair doesn't show.

There are two caveats. First, the test window is steps 5000–20000, and the pattern doesn't last in the 70m-size
models. After about step 50000 their divergence weakens. At 512 tokens of context every 70m-size point estimate is
positive by step 100000, though only two of the five intervals clearly exclude zero there. At 96 tokens the
divergence wanders toward or above zero and partly returns. pythia-160m keeps a large divergence through step 143000
at both context lengths. Second, every model's jump falls in the same
interval between released checkpoints (512 → 1000), so every model gets the same late window. The test confirms that
a late drop exists. It can't tell whether the drop is tied to when the jump happens.

![Small multiples, context 96](../../figures/fig_natural_replicate.png)

*Columns: models. Top row: top-1 accuracy of the repeated trigram, its first occurrence and the identical-target
control, on the 10201 documents where the first occurrence exists. Middle row: relative PR difference at `ln_final`,
repeat − first occurrence (violet, the tested quantity) and repeat − identical target on all documents (green, for
reference). Bottom row: the same for entropy effective rank. Grey: the half-rise interval; light blue: the late
window of the rule. The pythia-70m column uses all 154 checkpoints of `natural-pythia70m`, and the other columns use
44 (every released step to 20000, then every 10000th, and 143000). Context 512:
[fig_natural_replicate_L512.png](../../figures/fig_natural_replicate_L512.png).*

## The pre-registered test

The quantity tested is rel(t) = (θ_repeat − θ_first) / θ_first. Here θ is PR or entropy effective rank of the
final-layer (`ln_final`) activations across documents. "Repeat" is the second occurrence of a trigram in a document,
and "first" is the earlier occurrence of the same trigram. With the model's half-rise interval [t_a, t_b] of the
accuracy difference repeat − identical target, the rule computes four quantities:

- A = rel(t_a) − rel(0);
- the jump J = rel(t_b) − rel(t_a);
- the late change L, the mean of rel over the checkpoints in [5 t_b, 20 t_b] minus rel(0);
- the placebo difference-in-differences P. This is the late change of repeat − first, measured from t_a, minus the
  same change for identical target − first.

A model replicates if three conditions hold:

- A's 95% interval lies inside ±3 points;
- for PR only, J's interval lies above −3;
- both L's and P's intervals lie entirely below −5.

`replicate.py` and [EXPERIMENT.md](EXPERIMENT.md) have the full rule, including the contradiction and not-evaluable
cases. Intervals are 32-block document jackknife intervals.

Every model's half-rise interval was [512, 1000], so the late window is steps 5000–20000 (16 checkpoints on the grid)
for all of them. At context 96, PR (points; 95% intervals):

| model | A | J | L | P | placebo alone | decision |
|---|---|---|---|---|---|---|
| pythia-70m (reference, fixed the hypothesis) | +0.5 [+0.0, +1.0] | +6.9 [+6.0, +7.8] | −15.1 [−16.1, −14.1] | −15.4 [−16.7, −14.1] | −0.2 [−1.4, +1.0] | (reference) |
| seed1 | +0.0 [−0.5, +0.6] | +5.4 [+4.6, +6.3] | −18.2 [−19.3, −17.2] | −19.3 [−20.5, −18.2] | +1.0 [−0.2, +2.3] | replicates |
| seed2 | −0.2 [−0.7, +0.3] | +6.8 [+6.0, +7.7] | −14.9 [−15.8, −14.0] | −16.4 [−17.7, −15.2] | +1.8 [+0.6, +2.9] | replicates |
| seed3 | −0.5 [−1.0, +0.1] | +5.0 [+4.2, +5.9] | −16.8 [−17.9, −15.7] | −19.0 [−20.4, −17.6] | +2.6 [+1.4, +3.9] | replicates |
| deduped | −0.1 [−0.6, +0.4] | +6.1 [+5.3, +6.9] | −13.7 [−14.7, −12.8] | −15.7 [−17.0, −14.5] | +2.1 [+0.7, +3.5] | replicates |
| 160m | +0.0 [−0.5, +0.6] | +5.3 [+4.5, +6.2] | −25.4 [−26.5, −24.3] | −26.0 [−27.6, −24.3] | +0.5 [−1.2, +2.3] | replicates |

Entropy effective rank at context 96 (here J is reported, not tested, because it already fell across the jump in
pythia-70m):

| model | A | J | L | P | decision |
|---|---|---|---|---|---|
| pythia-70m (reference) | −0.1 [−0.4, +0.1] | −4.4 [−4.8, −4.1] | −12.2 [−12.7, −11.8] | −12.9 [−13.5, −12.3] | (reference) |
| seed1 | −0.3 [−0.6, −0.1] | −5.9 [−6.2, −5.6] | −14.2 [−14.6, −13.7] | −14.7 [−15.1, −14.3] | replicates |
| seed2 | −0.5 [−0.7, −0.2] | −3.1 [−3.5, −2.7] | −12.4 [−12.8, −12.0] | −12.8 [−13.3, −12.4] | replicates |
| seed3 | −0.8 [−1.0, −0.5] | −5.1 [−5.4, −4.7] | −13.4 [−13.9, −13.0] | −14.2 [−14.8, −13.6] | replicates |
| deduped | −0.5 [−0.8, −0.3] | −5.1 [−5.4, −4.8] | −11.9 [−12.3, −11.5] | −12.6 [−13.2, −12.0] | replicates |
| 160m | −0.4 [−0.7, −0.1] | −8.5 [−8.9, −8.1] | −19.1 [−19.6, −18.5] | −19.6 [−20.3, −18.9] | replicates |

At context 512 (n = 3594 documents with a first occurrence), all five models also replicate on both statistics. The
PR drops are smaller for the 70m-size models: L runs from −7.7 (deduped) to −9.7 (seed1), against −7.6 for the
reference, and P runs from −8.0 to −10.3. For pythia-160m the PR drop is L = −15.8 [−17.7, −13.9] and
P = −15.7 [−18.0, −13.4]. The closest call is deduped's P interval, [−10.6, −5.4], whose upper end is 0.4 points
inside the −5 margin. The per-model JSONs are in [decisions/](decisions/), including
`reference_pythia-70m_{L96,L512}.json`, which recompute the hypothesis numbers with the same code.

Two smaller regularities are worth knowing when reading the table. The placebo pair drifts slightly upward in three
of the five runs at context 96 (+1.8 to +2.6 points, intervals excluding 0), so P comes out 1.5–2.2 points larger than L
there. And the entropy-rank A is slightly negative in all five runs (−0.3 to −0.8, intervals excluding 0), still well
inside the ±3 margin.

## The divergence after the window

The rule looks at steps 5000–20000 only. Later in training the 70m-size runs move away from the pattern, while
160m doesn't. Relative PR difference repeat − first occurrence at `ln_final` (points, 95% interval):

| model | step 1000 | 20000 | 50000 | 100000 | 143000 |
|---|---|---|---|---|---|
| context 96: pythia-70m | +8.0 | −17.1 [−18, −16] | −13.0 [−14, −12] | −7.4 [−11, −4] | −10.2 [−16, −4] |
| seed1 | +5.8 | −18.0 [−19, −17] | −19.6 [−21, −18] | +4.7 [+1, +9] | +2.8 [−2, +8] |
| seed2 | +6.8 | −13.7 [−15, −13] | −14.0 [−15, −13] | +6.7 [−1, +15] | −7.8 [−17, +1] |
| seed3 | +4.9 | −15.4 [−17, −14] | −12.7 [−14, −11] | −0.8 [−9, +7] | −2.9 [−15, +9] |
| deduped | +6.6 | −13.5 [−14, −13] | −11.0 [−12, −10] | +0.3 [−5, +6] | −7.5 [−14, −2] |
| 160m | +5.7 | −26.7 [−28, −26] | −26.5 [−28, −25] | −21.4 [−24, −19] | −21.7 [−25, −18] |
| context 512: pythia-70m | +8.6 | −8.9 [−11, −6] | −8.1 [−11, −5] | +3.6 [−10, +17] | +11.2 [−11, +33] |
| seed1 | +4.8 | −9.6 [−12, −7] | −13.4 [−15, −12] | +9.5 [−1, +21] | +21.6 [+7, +36] |
| seed2 | +6.7 | −8.6 [−11, −7] | −9.6 [−11, −8] | +25.9 [+12, +40] | +23.9 [+4, +44] |
| seed3 | +5.5 | −6.9 [−9, −5] | −6.7 [−9, −4] | +15.3 [+2, +29] | +37.1 [+10, +64] |
| deduped | +5.3 | −7.1 [−9, −5] | −4.8 [−8, −2] | +15.1 [+0, +30] | +21.5 [−9, +52] |
| 160m | +4.7 | −18.2 [−20, −16] | −18.6 [−21, −16] | −13.0 [−18, −8] | −14.5 [−23, −6] |

In all five 70m-size runs the divergence holds up to about step 50000, and after that it weakens, in a different way
at each context length:

- **At 512 tokens:** every 70m-size point estimate is positive by step 100000. The interval clearly excludes zero
  for seed2 and seed3 at 100000 (deduped's lower end is right at zero), and for seed1, seed2 and seed3 at 143000.
- **At 96 tokens:** the path isn't monotone. seed1 is significantly positive at 100000 (+4.7 [+1, +9]), and seed2
  is significantly positive at 80000 and 90000. pythia-70m itself never crosses zero. pythia-70m, seed2 and deduped
  swing back to between −8 and −16 by steps 130000–143000, and pythia-70m and deduped are still significantly
  negative at 143000.

The intervals widen at the same time, from about ±1 point (±2 at 512 tokens) to ±3–12 points at 96 tokens and
±10–30 at 512. In the figure, entropy rank moves back toward zero in the same late steps. Accuracy barely moves over
this stretch. From step 20000 to 143000 in these runs, at 96 tokens repeat stays at 0.92–0.94 and first occurrence
at 0.58–0.61, and at 512 tokens they stay at 0.93–0.95 and 0.61–0.63. So the late weakening is a change in the
activation geometry that the predictions don't reflect, and it is common to the 70m-size family. At 512 tokens
the original run reverses like the others. At 96 tokens it weakens without reversing, the mildest case. I haven't
checked what drives this. The widening intervals suggest that a small number of documents or directions dominate
the covariance late in training, but that is a guess. pythia-160m doesn't weaken much. Its divergence is also the
largest at every grid step from 2000 on, at both context lengths. At 96 tokens, from step 10000 to 50000, it runs
from −24 to −28 points, against −11 to −21 for the 70m-size runs.

The pythia-70m claim in `natural-pythia70m` needs this qualification. The divergence it found holds across seeds,
data deduplication and one step in size: in the pre-registered window (steps 5000–20000) and, from the exploratory
table above, up to step 50000. In the 70m-size models it isn't a stable end state of training.

## Sample size and reproducibility

The pythia-70m rerun at steps 0, 1000 and 4000 reproduces `natural-pythia70m` exactly up to floating-point noise.
Over every site, group and statistic, the largest relative difference is 1e-7 for the spectral statistics and
6e-6 for the per-position entropies. At steps 1000 and 4000, 0–0.03% of the integer ranks differ, and at step 0, 1.3–1.7%. That is what tied logits
flipping under float noise looks like, and at initialisation the logits are nearly uniform, so ties are common. The details are in [reproducibility.json](reproducibility.json), from
`induction/natural/compare_runs.py`. The pre-registered tolerance was 1e-4.

On 100 random subsets of 768 documents (the collaborator's sample size), the step-4000 PR at `ln_final` for
repeat / random / identical target is 84 ± 3 / 108 ± 3 / 104 ± 3. The full-sample values are 94 / 125 / 119, and his
values read off his figure are about 93 / 97 / 102. Steps 0 and 1000 match the earlier subsample computation to float precision.
The numbers are in [subsample768_pr.json](subsample768_pr.json), and the row is in the comparison table of the
[natural-pythia70m write-up](../natural-pythia70m/README.md#comparison-with-the-collaborators-plot). As at the
earlier steps, the smaller sample lowers every PR, by 10–14% here. It doesn't close the gap between groups: the
repeated trigram stays 19–22% below the controls, while his three values sit within about 10% of each other.

## Checks

- Both manifests were re-mined on the worker and match the pilot's hashes (`576040be…` at context 96 and
  `129b9e00…` at context 512), so all six models see the same documents and events
  ([manifest_hash.log](manifest_hash.log)).
- All 44 requested steps had a Hub branch for every new model (3 for the pythia-70m rerun), and all were computed ([checks.log](checks.log); the
  revisions with commit hashes are in `revisions_*.json`).
- The hook checks at steps 0 and 1000 were exactly 0 for every model, including pythia-160m with its 13 hidden
  states. These checks cover the embedding, the block outputs against `hidden_states`, the `ln_final` input and
  output, and the logits against the unembedding of `ln_final`.
- The job exited 0, with 10 decision files, as the definition required.

## Not checked

- Why the 70m-size models reverse after step 50000, and whether that is a property of these models or of a few
  documents. The per-document contributions to the late covariance would answer it, and the step-143000 activations
  weren't saved for the new models.
- Whether the late drop is tied to the timing of the jump. All six models jump between the same two released
  checkpoints, so the test can't separate them. A model whose jump lands elsewhere (a larger Pythia, or a run with
  dense early checkpoints) would be needed.
- Sizes above 160m. The divergence is larger at 160m, which would make a 410m run informative, but that is outside
  this experiment.
- Sites other than `ln_final` were computed for every model, and the summaries hold them, but the rule and this
  write-up use `ln_final` only.

## Judgement calls

- The pythia-70m reference decisions were recomputed after the fact with the committed `replicate.py`, on the
  44-step grid of the original run. They match the hypothesis numbers in the definition to the reported precision.
- The late-training table and its reading are exploratory. They weren't part of the rule and were found after the
  decisions were in.
- The figure uses all 154 checkpoints for the pythia-70m column, because that is the run the hypothesis came from.
  The rule itself used only the grid steps for every model.

## Cost and provenance

The job ran on 3 × A100-SXM4-80GB from 02:57 to 05:47 UTC on 2 December 2026, for 2 h 50 min and about $18.57
against a $90 budget. Each pythia-70m-size checkpoint took about 84 s per GPU, and each pythia-160m checkpoint about
300 s. Code is at commit `47e0cf283f`, plus the coordinator-side scripts `compare_runs.py` and a `sharey` change to
`plot_replicate.py`. The per-checkpoint files and the pythia-70m activations are in
`induction/runs/natural-replicate/` (git-ignored, 2.3 GB). The summaries are in [summary/](summary/), and the
decisions in [decisions/](decisions/).
