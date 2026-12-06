# Hybrid RHM: the attribute comes first, and supplying one latent never sped up learning the other

**Truncation.** Every run here stops at step **281 838**, not the planned 9e5, because the user capped the project's budget at $2,000 while the packs were running ([budget-cap-001](../../coordination/budget-cap-001.md), amendment of 12:40 UTC in each worker's EXPERIMENT.md). The cutoff keeps symbol stages 1–4 and gives up stage 5. No run of the primary conditions (`indep` and `coupled` κ = 1) crossed stage 5 before the cutoff; only the secondary `coupled` κ = 2 did, in 15 of 16 runs. All 16 packs reached the cutoff, and the analysis cuts every pack at that same step (`report.py --max_step 281838`), so every curve, stage time and verdict below shares one horizon.

On the hybrid RHM, a small transformer starts using the binary attribute well before the symbol hierarchy. The attribute's context benefit starts rising about 7× earlier (0.84 decades), and its loss stages 1–4 are all crossed before symbol stage 2. On decodability, the attribute doesn't come first by being learned first. A linear probe on the untrained network already recovers 85% of the information in the attribute posteriors, against 5% for the symbol posteriors.

Supplying one latent never sped up learning of the other. Where the two latents are independent, three features were tested:

- **True attribute (T):** the symbol stages took 1.15× as long as without it, a small slowdown that the decision table would call no measurable effect. The shuffled control Ts slowed them by an indistinguishable amount, so this cost comes from adding a feature, not from the attribute.
- **Attribute posterior (P):** the symbol stages took 1.6× as long, more than with either of P's controls.
- **True symbol (Y):** the attribute stages took 1.8× as long, more than with its control.

Under the pre-registered table, T and P come out "inconclusive (censored)" only because one or two of their 16 control runs had not crossed symbol stage 4 by the cutoff. T and P themselves crossed every endpoint stage (symbol stages 2–4) in every run. Y comes out "slows". So the answer to the direct question is no, and a full-length run is very unlikely to change it.

Definitions: [rhm-main](EXPERIMENT.md) (draws 0–1), [rhm-main-2](../rhm-main-2/EXPERIMENT.md) (2–3), [rhm-main-b](../rhm-main-b/EXPERIMENT.md) (4–5), [rhm-main-b2](../rhm-main-b2/EXPERIMENT.md) (6–7). Design: [DESIGN.md](../../rhm/DESIGN.md). Pilot: [rhm-pilot](../rhm-pilot/README.md). Numbers: [`results/rhm/summary.json`](../../results/rhm/summary.json), [`results/rhm/report.md`](../../results/rhm/report.md). Data: `induction/runs/rhm-main/g{0..7}_s{0,1}.npz` (git-ignored).

## Setup

One binary tree of depth L = 5 generates each sequence of T = 32 leaves. Down the tree run two latents:

- **symbol:** a Random Hierarchy Model with v = 32 symbols and m = 8 rules per symbol;
- **attribute:** a binary value broadcast down the same tree. Each child copies its parent's attribute with probability p = 0.9 and otherwise draws a fair bit.

Each leaf token is an atomic bijection of (symbol, attribute), so the vocabulary has 64 tokens and nothing in a token's identity separates the two factors. In the primary condition `indep` the attribute is independent of the rule choices. In `coupled` (κ = 1) it also biases them. Exact inside–outside inference gives three things on every evaluation sequence: the Bayes loss, the loss floors H^(h) of a predictor restricted to the height-h subtree, and the posteriors of every ancestor.

The loss splits exactly into a symbol part, −log q(s), and an attribute part, −log q(a | s). A *stage* of a part is crossed when its loss falls halfway from floor H^(h−1) to floor H^(h). Stage h of the symbol part is the model using the height-h subtree to predict the next symbol.

Each pack trains 25 models from one shared initialisation: d = 256, 6 blocks, 4 heads, Adam at 3e-4, batch 128 of fresh sequences. There is one pack per (grammar draw, training seed), with 8 draws × 2 seeds = 16 packs on 16 H100s. Every contrast is paired within a pack and bootstrapped over grammar draws, with 10 000 resamples and 95% percentile intervals. Times are compared on a log10 scale, where one evaluation spacing is 0.05 and one probe spacing 0.1.

![Excess loss curves for every condition](../../figures/fig_rhm_curves_main.png)

*Figure 1. Excess loss over the exact Bayes value, symbol part (top) and attribute part (bottom), for arm A of every condition. Thin lines are the 16 packs and thick lines their mean. Dashed lines mark the stage floors H^(h) − Bayes. The symbol part sits on each floor before dropping to the next. At the cutoff it is past the midpoint of stage 4 but still above the H^(4) floor (indep: median excess 0.054 nats, against 0.040 for H^(4) and 0.12 for H^(3)). The attribute part runs through all of its stages in the first few thousand steps. In `plain` the attribute is an i.i.d. bit, so the plotted attribute part is the excess over its irreducible log 2.*

## Q1: which latent becomes decodable first?

Linear probes read the exact prefix posteriors of leaf i's ancestors at every height from each layer's residual stream. The probe score F is the fraction of the posterior's information the probe recovers, so F = 0 is the per-position prior and F = 1 the exact posterior.

The pre-registered rule (DESIGN §11.6) decides this question before any learning-order contrast does. At step 0 the **attribute** already has F = 0.85 [0.84, 0.85], while the **symbol** has F = 0.046. The untrained network's averaging over the prefix already carries most of the attribute posterior, because the attribute is shared across neighbouring leaves. The answer is therefore "the attribute is decodable from initialisation", not "the attribute is learned first".

The symbol becomes decodable during training:

- its F passes 0.25 at a median of 1.2e4 steps in all 16 runs;
- it passes 0.5 at a median of 2.2e5 steps in 12 of 16 runs;
- the other 4 runs had not reached 0.5 by the last probe before the cutoff, at step 251 189.

The relative-onset contrast, the nominal primary statistic, is D1 = log10 t_sym − log10 t_attr = **+2.94 [+2.92, +2.96]** decades, which the table calls "attribute first". But the attribute's ΔF = F − F(0) can rise by at most 0.15 and in fact rises by at most 0.08, so its onset (median step 1) tracks a small early gain. The other levels either agree or give no order:

- absolute ΔF = 0.05 and absolute F = 0.25 also say attribute first;
- ΔF = 0.25 is censored because the attribute never rises that far;
- F = 0.5 is censored because 4 symbol runs had not reached it by the cutoff.

No rule puts the symbol first, so the answer is not "depends on the rule".

## Q2: which latent first improves prediction?

The context benefit G of a part is the fraction of the gap between its no-context floor H^(0) and the Bayes value that the model has closed. The attribute's G starts rising at a median of 2 steps and the symbol's at 14, giving **D2 = +0.84 [+0.74, +0.96]** decades, so the attribute is first. The half-rise contrast (+1.90), absolute G = 0.1 (+0.85) and absolute G = 0.5 (+2.11) all agree.

![G and ΔF curves for indep A](../../figures/fig_rhm_order_main.png)

*Figure 2. `indep`, arm A. Left: context benefit G of each part. Right: probe information gain ΔF = F − F(0), pooled over heights. The attribute ΔF is small because the attribute starts at F = 0.85. Its dip near step 1e3 coincides with symbol stage 2.*

The stage times show how far apart the two latents are. In `indep` A (medians over 16 runs):

| stage h | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| attribute | 4 | 9 | 28 | 124 | 5 941 |
| symbol | 33 | 1 363 | 16 794 | 137 918 | not reached |

Stage by stage, the symbol is 8×, 150×, 600× and 1100× later than the attribute over stages 1–4. Attribute stages 1–4 are all crossed before symbol stage 2, and attribute stage 5 falls between symbol stages 2 and 3. Every rule that resolves an order gives the same order in `coupled` (D1 = +2.60, D2 = +0.49). The ΔF = 0.25 and F = 0.5 levels are censored there too.

## Q3: does access to one latent speed up learning the other?

Each intervention arm adds a fixed feature to the residual stream before block 1, at RMS τ = 0.1 per coordinate:

- **T:** the input token's true attribute;
- **P:** the exact prefix posterior of the attribute ancestors;
- **Y:** the input token's one-hot symbol.

Each arm has controls matched in dimension and frequency:

- **Ts:** attribute labels shuffled across symbols;
- **Ps:** another sequence's posterior;
- **Pσ:** the same inference run on a pseudo-attribute;
- **Ys:** a pseudo-symbol partition.

T and P are scored on symbol stages 2 to h* = 4, and Y on attribute stages 1 to 5. The speedup S is the paired ratio of stage times, t_A / t_X, averaged geometrically over those stages, so S > 1 means X learned faster and S = 0.5 means X took twice as long. The table counts "accelerates, specific to the supplied latent" only if S and every X-versus-control ratio have intervals above 1.25.

![Q3 speedups](../../figures/fig_rhm_q3_main.png)

*Figure 3. Filled markers: speedup of arm X over A. Open markers: X against each control (t_control / t_X), where a value below 1 means X was slower than its control. Dotted lines mark the 0.8 and 1.25 thresholds of the decision table. "cens." marks a control, and "[arm censored]" an arm, in which more than 5% of runs (so any 1 of 16) had not crossed an endpoint stage by the cutoff. Those estimates come from the uncensored pairs only.*

| arm (indep, τ = 0.1) | S vs A | X vs control | verdict (DESIGN §6) |
|---|---|---|---|
| T | 0.87 [0.84, 0.90] | Ts 1.02 [0.96, 1.08] | inconclusive (censored) |
| P | 0.62 [0.60, 0.64] | Ps 0.83 [0.75, 0.93], Pσ 0.73 [0.67, 0.81] | inconclusive (censored) |
| Y | 0.55 [0.53, 0.58] | Ys 0.85 [0.83, 0.87] | slows |

For T and P the censoring is entirely on the control side. One Ts run, two Ps runs and one Pσ run (of 16 each) had not crossed symbol stage 4 by step 281 838. T and P crossed stages 2–4 in every run, so their intervals against A are uncensored. Without the control censoring, those intervals would read "no measurable effect" for T, a small slowdown that stays above 0.8, and "slows" for P. They are not the pre-registered verdicts, but no reading of them comes near an acceleration. Setting each censored control time to the cutoff, which is a lower bound, keeps P slower than its controls (Ps 0.86 [0.78, 0.96], Pσ 0.75 [0.68, 0.83]) and T level with Ts (1.04 [0.98, 1.10]).

The three arms differ in a way the controls make clear:

- **T slows the symbol part by the same amount as Ts.** Adding a stable one-dimensional token partition to the residual stream costs the same time whether or not it is the real attribute, so T's slowdown is generic to injecting a feature. By stage it is concentrated early (stage 1: 0.42, stage 2: 0.62) and gone by stages 3 and 4 (1.00 and 1.06).
- **P and Y slow the other latent more than their controls do.** P is slower than Ps and Pσ, and Y is slower than Ys. The real latent costs more than a feature of the same form that carries no information. P's slowdown shrinks with depth (stages 2–4: 0.47, 0.61, 0.84).
- **Manipulation checks.** T speeds up the attribute part 1.94× [1.82, 2.06] and P speeds it up 5.5× [5.2, 5.9], so both features change how fast their own latent is learned. Y gives no measurable speedup of the symbol part (1.01 [0.97, 1.05]), possibly because the input token already identifies its symbol. Y's "slows" therefore comes from an arm that did not measurably help its own latent.

The secondary readings point the same way, with one exception at the larger gain:

- **`coupled` κ = 1:** all three arms slow the other latent (T 0.76, P 0.76, Y 0.68, all with intervals below 0.8). Each is also slower than its controls, except P against Ps (1.11).
- **τ = 0.5 sensitivity arms:** these are censored in the arms themselves. T@0.5 had not crossed symbol stage 4 by the cutoff in 9 of 16 runs, P@0.5 in 7 of 16, and their controls in 13 of 16. Their estimates (T 0.61, P 0.64 against A) come from the remaining pairs and can't be compared with the τ = 0.1 numbers. In those pairs, X is not slower than its control (T@0.5 vs Ts 1.10 [0.94, 1.27], P@0.5 vs Ps 1.05 [0.96, 1.26]). So the finding that the real latent costs more than its control holds at τ = 0.1 but is not seen at τ = 0.5.
- **Y on attribute stage 5:** Y speeds up that stage alone (1.26 [1.10, 1.50]), but this single-stage number has no control comparison.

**Without intervention** (secondary, the uninstructed version of the question):

- **Same tree, attribute added:** `indep` against `plain`, which share symbol trees, initialisation and seed, shows no measurable difference in the symbol stages (S = 1.02 [0.98, 1.06]).
- **Symbols' effect on the attribute:** against `attr` the reading is inconclusive (0.87 [0.77, 0.99]).
- **Coupling:** coupling the attribute to the rule choices goes with faster symbol stages (κ = 1: 2.06×, κ = 2: 4.05×). Those conditions change the generator and its floors, so this comparison is descriptive.

## Which measurement marks each stage

DESIGN §11.3 asks which measurement's onset tracks each stage in `indep` A. Following the layer-selection split, the onset intervals below are on grammar draws 4–7, with layers selected on draws 0–3. Loss stage progress and the per-height probe ΔF both track the symbol stages, and the probe tends to lead the loss at greater heights:

| symbol stage | loss onset (steps) | probe ΔF onset (steps) |
|---|---|---|
| 1 | 14–16 | 32–40 |
| 2 | 1.0e3–1.1e3 | 1.0e3–1.3e3 |
| 3 | 1.3e4–1.4e4 | 1.0e4–1.3e4 |
| 4 | 8.9e4–1.0e5 | 5.0e4–6.3e4 |

For the attribute, the probe ΔF onsets fall at steps 0–4 at every height, at or before the loss-stage onsets (3–4 steps for stage 1 up to 450–500 for stage 5).

The geometry measures cannot be placed by the pre-registered rule, which looks for the onset of a change from step 0. Those measures are participation ratio, entropy rank, the autocorrelation over each stage's lags, and the correlation at each tree distance. In the first 6–13 Adam steps the participation ratio of layers 1–6 falls from about 50 to about 1.2–2.8, so every one of them registers an onset at steps 0–2. The ratio rises again from symbol stage 2 onward (from about 3 at step 800 to 12–21 at step 2000) and keeps rising through stages 3–4 (Figure 4), but under this rule that rise has no onset of its own.

![Geometry](../../figures/fig_rhm_geometry_main.png)

*Figure 4. `indep` A. Left: participation ratio of the residual stream by layer. Middle: lag-anchored autocorrelation at the last layer, step 0 against the last probe. Right: held-out-symbol attribute decoding and offset-analogy accuracy at the embedding and the last layer, which both saturate within about 1e3 steps.*

## Checks, cost and limits

- **Checks:** every pack's start-up checks passed in all 16 logs:
  - torch and numpy posteriors agree to ≤ 2e-15;
  - the P feature equals the float64 joint posterior to ≤ 4.4e-7 and does not change when future leaves change;
  - sampled attribute correlations match p^d (largest |z| over the 496 leaf pairs 4.02, below the check's limit of 5.5);
  - the compiled probe fit agrees with the eager one to 2.9e-7 nats of cross-entropy.

  No leakage alarm fired, and no run's loss fell below Bayes.
- **Throughput:** `rhm-main-2` ran on a CPU-contended host and took about 1.2× as long as the other workers to reach the cutoff, which is recorded in its amendment. All four workers reached the cutoff, after 7.6–9.6 h of training per pack.
- **Cost:** $599 billed for the four workers (154.59 + 158.72 + 146.27 + 139.36), plus $14 for the pilot.
- **Scope:** one grammar size (v = 32, m = 8, L = 5), one architecture, 8 grammar draws × 2 seeds. Symbol stage 5 lies beyond the cutoff in the primary conditions, so nothing here says whether access to either latent changes the deepest stage. The Q3 effects are measured at τ = 0.1, with τ = 0.5 largely censored, and may depend on how the feature enters the network.

## Answers

**Q1, which latent becomes decodable first?** The attribute, but because it is decodable from initialisation, not because it is learned first. At step 0 a linear probe recovers F = 0.85 of its information, against 0.05 for the symbol. The symbol posterior passes F = 0.25 at about 1.2e4 steps, and F = 0.5 at about 2.2e5 steps in 12 of 16 runs; the other 4 had not reached it by the cutoff. The relative-onset contrast D1 = +2.94 [+2.92, +2.96] decades reads "attribute first" with this caveat.

**Q2, which latent first improves prediction?** The attribute: D2 = +0.84 [+0.74, +0.96] decades, with every absolute and half-rise variant agreeing. Attribute stages 1–4 are crossed at 4–124 steps, before symbol stage 2 at about 1.4e3.

**Q3, does access to one latent speed up learning the other?** No arm sped up learning of the other latent. In `indep` at τ = 0.1, the pre-registered verdicts are T inconclusive (censored), P inconclusive (censored) and Y slows. The censoring comes from 1–2 of 16 control runs that had not crossed symbol stage 4 by the cutoff. Against A, the intervals are:

- T 0.87 [0.84, 0.90], level with its shuffled control, so generic to adding a feature;
- P 0.62 [0.60, 0.64], slower than both its controls;
- Y 0.55 [0.53, 0.58], slower than its control.

In `coupled` all three slow.

**Did learning one latent measurably speed up learning the other?** No. A "yes" needed T, P or Y in `indep` to speed the other latent by more than 1.25× and beat every control. The tested arms and their verdicts:

- T inconclusive (censored), S = 0.87 [0.84, 0.90];
- P inconclusive (censored), S = 0.62 [0.60, 0.64];
- Y slows, S = 0.55 [0.53, 0.58].

The largest upper bound of the three against A is 0.90. Their censoring sits in the controls, not in T and P, and a full-length run would add symbol stage 5 to their endpoint. For T to reach 1.25 across stages 2–5, its stage-5 speedup would have to be about 3.7×, against at most 1.06 on any earlier stage, so a different answer is very unlikely.

The uninstructed version of the question, which is secondary, agrees: a learnable attribute in the same tree makes no measurable difference to symbol learning (indep vs plain 1.02 [0.98, 1.06]).
