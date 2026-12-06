# Pythia scaling: copying emerges in the same checkpoint gap in all 15 runs, and the rank readout separates match from control only in the two deduplicated runs

Key-dependent copying appears between steps 512 and 1000 in every run measured: pythia-70m and its nine other training seeds, pythia-70m-deduped, pythia-160m, pythia-160m-deduped, pythia-410m and pythia-1b. I (how much more swapping the source token moves the prediction when its key matches the query) has its onset in (512, 1000] on both primary cells in all 15 runs, and its half-rise there in 14 of them. A value patch at one layer carries a pathway that meets the pre-registered criterion in every run.

The pre-registered rank readout gives a split answer. Across I's onset interval, the participation ratio at `ln_final` doesn't separate the matching-key prompts from the swapped-key controls in 13 of 15 runs on the random-filler cell, and in any of the 15 on the natural-filler cell. The two exceptions are the two deduplicated-data runs, where match's PR falls below control's (−4.90% in 70m-deduped, −2.51% in 160m-deduped). Both values fall outside the range of the ten 70M runs, but neither pass recurs in its non-deduplicated twin, so under the pre-registered replication rule this is not a replicated effect of deduplication; it rests on two runs. Against the prompts where the query token is new (norepeat), the readout passes in every run and on both cells, but on the random-filler cell its sign is positive in 10 runs and negative in 5, including two of the ten 70M runs. So the match − norepeat readout passes everywhere, while its direction on random filler doesn't replicate even across seeds of one model.

The user's $2,000 budget cap for the project cut three runs short: pythia-410m has 59 of 154 checkpoints, pythia-1b has 16 (every step up to 4000, and 143000), and seeds 5 to 9 of pythia-70m have 30 checkpoints each. pythia-410m-deduped was cancelled before it measured anything, and pythia-1b-deduped was never run, so neither of the two largest models has a deduplicated twin. Every fixed readout below is defined on the checkpoints that exist; [What was run](#what-was-run) gives the scope of each run.

![Across runs](../../figures/fig_runs.png)

*Figure 1.* Random-filler primary cell, all 15 runs. Left: I. Middle and right: the relative PR differences at `ln_final`, (PR_match − PR_x)/PR_x with x = control and x = norepeat, full-sample estimates (each run's intervals are in its own figure and in the tables). Shaded: (512, 1000], the onset interval of I in every run. Solid lines are standard Pile runs, dashed lines their deduplicated twins (one hue per size), thin grey lines the nine extra 70M seeds. Lines break where consecutive measured checkpoints are more than 10 000 steps apart; pythia-1b's step 143000 is the isolated dot.

## The readouts, run by run

Each row is one run, never pooled with another. The columns are the fixed readouts of the [pythia70m-main write-up](../pythia70m-main/README.md), where they are defined in full:
- **I onset, I half-rise:** the onset rule fixed in the definitions, on I's 95% paired-bootstrap interval over families.
- **ℓ*:** the value-patch layer with the largest match − control on the select split at step 143000.
- **Value patch:** whether the source→query value patch at ℓ* meets the panel-D criterion (match − control ≥ 0.5 logits with the eval interval excluding 0, at every patched checkpoint from I's half-rise on), with its minimum over those checkpoints.
- **Rank readouts:** the change in (PR_match − PR_x)/PR_x across I's onset interval, with the Bonferroni interval over the two references. A readout passes when that interval excludes 0 and the change is at least 2% in size. `ln_final` is the primary site; `resid_post_ℓ*`, the residual after each run's own ℓ*, is the secondary one.

**Random-filler cell** (`random_decoy-first_q128_d32`, the primary endpoint). I in logits with 95% intervals; rank readouts as change [Bonferroni interval], and the sign of a pass.

| run | I onset | I half-rise | I at 1000 | I at 143000 | ℓ* | value patch at ℓ* (min from half-rise) | ln_final m−c | ln_final m−n | resid_post_ℓ* m−c | resid_post_ℓ* m−n |
|---|---|---|---|---|---|---|---|---|---|---|
| pythia-70m | (512, 1000] | (512, 1000] | 12.68 [12.53, 12.83] | 9.70 [9.56, 9.84] | 3 | passes (5.10) | +0.09% [-0.45, +0.64] no | +3.25% [+2.31, +4.20] **passes** (+) | +0.02% [-0.31, +0.35] no | +17.09% [+16.64, +17.54] **passes** (+) |
| pythia-70m-seed1 | (512, 1000] | (512, 1000] | 14.88 [14.73, 15.04] | 10.63 [10.50, 10.76] | 3 | passes (8.23) | -0.09% [-0.80, +0.61] no | -2.87% [-3.96, -1.78] **passes** (−) | +0.62% [+0.21, +1.02] no | +18.91% [+18.21, +19.61] **passes** (+) |
| pythia-70m-seed2 | (512, 1000] | (512, 1000] | 12.64 [12.49, 12.79] | 7.51 [7.37, 7.65] | 3 | passes (1.26) | +0.73% [+0.08, +1.37] no | +2.81% [+2.04, +3.59] **passes** (+) | -0.74% [-1.01, -0.46] no | +12.13% [+11.73, +12.54] **passes** (+) |
| pythia-70m-seed3 | (512, 1000] | (512, 1000] | 11.17 [11.02, 11.31] | 9.84 [9.71, 9.97] | 3 | passes (7.43) | +1.12% [+0.54, +1.70] no | +6.62% [+5.98, +7.27] **passes** (+) | -0.97% [-1.28, -0.66] no | +18.42% [+17.87, +18.97] **passes** (+) |
| pythia-70m-seed4 | (512, 1000] | (512, 1000] | 12.07 [11.91, 12.22] | 10.36 [10.23, 10.49] | 3 | passes (8.14) | +0.88% [+0.32, +1.43] no | +6.22% [+5.45, +7.00] **passes** (+) | +0.08% [-0.24, +0.39] no | +19.38% [+18.87, +19.89] **passes** (+) |
| pythia-70m-seed5 | (512, 1000] | (512, 1000] | 12.90 [12.74, 13.06] | 11.72 [11.59, 11.85] | 4 | passes (9.88) | +0.04% [-0.41, +0.49] no | -2.41% [-3.37, -1.46] **passes** (−) | +0.48% [+0.14, +0.82] no | +13.01% [+12.33, +13.68] **passes** (+) |
| pythia-70m-seed6 | (512, 1000] | (512, 1000] | 13.05 [12.90, 13.20] | 12.21 [12.04, 12.37] | 3 | passes (8.86) | -0.65% [-1.26, -0.05] no | +7.09% [+6.22, +7.96] **passes** (+) | +1.80% [+1.50, +2.10] no | +20.61% [+20.06, +21.15] **passes** (+) |
| pythia-70m-seed7 | (512, 1000] | (512, 1000] | 10.78 [10.63, 10.93] | 8.64 [8.48, 8.79] | 3 | passes (1.00) | +0.57% [+0.04, +1.09] no | +5.80% [+5.05, +6.56] **passes** (+) | -1.76% [-1.98, -1.53] no | +9.98% [+9.69, +10.27] **passes** (+) |
| pythia-70m-seed8 | (512, 1000] | (512, 1000] | 11.56 [11.40, 11.71] | 11.66 [11.54, 11.79] | 4 | passes (6.77) | -1.36% [-2.04, -0.69] no | +2.65% [+2.12, +3.18] **passes** (+) | +0.98% [+0.65, +1.31] no | +14.69% [+14.14, +15.23] **passes** (+) |
| pythia-70m-seed9 | (512, 1000] | (512, 1000] | 12.33 [12.17, 12.48] | 11.44 [11.31, 11.57] | 3 | passes (9.39) | +0.12% [-0.41, +0.65] no | +2.99% [+2.24, +3.73] **passes** (+) | +0.28% [+0.02, +0.54] no | +17.98% [+17.66, +18.31] **passes** (+) |
| pythia-70m-deduped | (512, 1000] | (512, 1000] | 16.54 [16.39, 16.69] | 11.18 [11.04, 11.32] | 3 | passes (6.49) | -4.90% [-5.65, -4.15] **passes** (−) | -18.70% [-19.42, -17.98] **passes** (−) | +0.57% [+0.32, +0.81] no | +11.06% [+10.69, +11.43] **passes** (+) |
| pythia-160m | (512, 1000] | (512, 1000] | 12.92 [12.76, 13.07] | 11.57 [11.13, 12.04] | 5 | passes (0.82) | -0.09% [-0.92, +0.75] no | +3.63% [+2.55, +4.72] **passes** (+) | +0.79% [+0.41, +1.16] no | +14.28% [+13.89, +14.67] **passes** (+) |
| pythia-160m-deduped | (512, 1000] | (119000, 120000] | 15.33 [15.17, 15.48] | 14.85 [13.79, 15.94] | 4 | passes (4.93) | -2.51% [-3.30, -1.72] **passes** (−) | -15.62% [-16.43, -14.81] **passes** (−) | +0.57% [+0.36, +0.78] no | +10.74% [+10.52, +10.95] **passes** (+) |
| pythia-410m | (512, 1000] | (512, 1000] | 11.00 [10.85, 11.15] | 7.34 [7.25, 7.42] | 11 | passes (2.26) | +0.28% [-0.53, +1.09] no | -3.61% [-4.41, -2.81] **passes** (−) | +0.04% [-0.22, +0.30] no | +13.29% [+12.98, +13.60] **passes** (+) |
| pythia-1b | (512, 1000] | (512, 1000] | 11.93 [11.83, 12.03] | 7.47 [7.41, 7.53] | 7 | passes (2.77) | -1.12% [-1.63, -0.62] no | +6.27% [+5.61, +6.93] **passes** (+) | +1.02% [+0.84, +1.20] no | +14.96% [+14.71, +15.20] **passes** (+) |

**Natural-filler cell** (`natural_decoy-first_q128_d32`).

| run | I onset | I half-rise | I at 1000 | I at 143000 | ℓ* | value patch at ℓ* (min from half-rise) | ln_final m−c | ln_final m−n | resid_post_ℓ* m−c | resid_post_ℓ* m−n |
|---|---|---|---|---|---|---|---|---|---|---|
| pythia-70m | (512, 1000] | (512, 1000] | 12.99 [12.84, 13.14] | 17.92 [17.76, 18.09] | 3 | passes (11.34) | -0.45% [-0.98, +0.08] no | +21.96% [+20.73, +23.18] **passes** (+) | +0.60% [+0.31, +0.88] no | +22.25% [+21.86, +22.64] **passes** (+) |
| pythia-70m-seed1 | (512, 1000] | (512, 1000] | 15.48 [15.33, 15.63] | 18.55 [18.39, 18.71] | 3 | passes (14.96) | -0.24% [-0.85, +0.36] no | +18.31% [+16.98, +19.65] **passes** (+) | +0.47% [+0.07, +0.86] no | +28.69% [+28.05, +29.33] **passes** (+) |
| pythia-70m-seed2 | (512, 1000] | (512, 1000] | 11.70 [11.55, 11.85] | 18.11 [17.95, 18.28] | 3 | passes (4.89) | -0.15% [-0.71, +0.41] no | +22.44% [+21.45, +23.44] **passes** (+) | -0.31% [-0.61, -0.00] no | +13.74% [+13.40, +14.09] **passes** (+) |
| pythia-70m-seed3 | (512, 1000] | (512, 1000] | 12.79 [12.64, 12.94] | 18.39 [18.22, 18.55] | 3 | passes (12.49) | -0.20% [-0.73, +0.33] no | +23.36% [+22.30, +24.43] **passes** (+) | -0.30% [-0.76, +0.15] no | +27.64% [+27.10, +28.18] **passes** (+) |
| pythia-70m-seed4 | (512, 1000] | (512, 1000] | 13.46 [13.31, 13.62] | 17.46 [17.30, 17.62] | 3 | passes (12.96) | -0.04% [-0.70, +0.62] no | +20.66% [+19.42, +21.90] **passes** (+) | +0.66% [+0.36, +0.96] no | +27.24% [+26.70, +27.78] **passes** (+) |
| pythia-70m-seed5 | (512, 1000] | (512, 1000] | 13.53 [13.37, 13.68] | 18.88 [18.72, 19.05] | 4 | passes (13.34) | -0.75% [-1.37, -0.12] no | +15.60% [+14.44, +16.76] **passes** (+) | +0.24% [-0.20, +0.68] no | +22.88% [+22.19, +23.58] **passes** (+) |
| pythia-70m-seed6 | (512, 1000] | (512, 1000] | 13.05 [12.90, 13.20] | 18.29 [18.10, 18.50] | 3 | passes (12.65) | +0.32% [-0.32, +0.96] no | +25.21% [+24.06, +26.35] **passes** (+) | +1.74% [+1.37, +2.11] no | +26.96% [+26.53, +27.39] **passes** (+) |
| pythia-70m-seed7 | (512, 1000] | (512, 1000] | 11.94 [11.79, 12.09] | 18.36 [18.18, 18.53] | 3 | passes (4.32) | -0.07% [-0.69, +0.55] no | +21.23% [+20.21, +22.25] **passes** (+) | -0.21% [-0.52, +0.10] no | +14.54% [+14.20, +14.87] **passes** (+) |
| pythia-70m-seed8 | (512, 1000] | (512, 1000] | 11.97 [11.82, 12.11] | 19.69 [19.52, 19.85] | 4 | passes (11.53) | +0.04% [-0.48, +0.56] no | +18.48% [+17.59, +19.38] **passes** (+) | +1.33% [+0.95, +1.71] no | +22.01% [+21.48, +22.53] **passes** (+) |
| pythia-70m-seed9 | (512, 1000] | (512, 1000] | 12.74 [12.59, 12.89] | 18.04 [17.88, 18.21] | 3 | passes (12.26) | +0.01% [-0.54, +0.57] no | +18.56% [+17.58, +19.54] **passes** (+) | +0.30% [-0.02, +0.61] no | +23.77% [+23.32, +24.23] **passes** (+) |
| pythia-70m-deduped | (512, 1000] | (512, 1000] | 13.45 [13.30, 13.60] | 18.18 [18.02, 18.34] | 3 | passes (11.15) | -0.59% [-1.28, +0.09] no | +17.91% [+16.78, +19.05] **passes** (+) | +1.63% [+1.22, +2.04] no | +21.29% [+20.89, +21.69] **passes** (+) |
| pythia-160m | (512, 1000] | (512, 1000] | 13.20 [13.04, 13.36] | 21.98 [21.32, 22.66] | 5 | passes (0.91) | +0.33% [-0.33, +0.99] no | +17.64% [+16.58, +18.70] **passes** (+) | +0.55% [+0.17, +0.92] no | +22.16% [+21.72, +22.61] **passes** (+) |
| pythia-160m-deduped | (512, 1000] | (1000, 2000] | 12.21 [12.06, 12.37] | 26.87 [25.60, 28.17] | 4 | passes (4.86) | -0.16% [-0.73, +0.41] no | +17.63% [+16.66, +18.60] **passes** (+) | +0.66% [+0.42, +0.89] no | +14.65% [+14.44, +14.87] **passes** (+) |
| pythia-410m | (512, 1000] | (512, 1000] | 12.12 [11.96, 12.27] | 18.13 [17.96, 18.29] | 11 | passes (4.40) | +0.36% [-0.41, +1.14] no | +15.11% [+13.91, +16.31] **passes** (+) | +0.59% [+0.37, +0.80] no | +19.73% [+19.35, +20.11] **passes** (+) |
| pythia-1b | (512, 1000] | (512, 1000] | 14.09 [13.99, 14.19] | 17.88 [17.77, 17.98] | 7 | passes (4.63) | -0.44% [-0.91, +0.04] no | +15.14% [+14.51, +15.76] **passes** (+) | +0.52% [+0.30, +0.75] no | +23.57% [+23.28, +23.85] **passes** (+) |

## What is the same in every run and what differs

**Behaviour.** I's onset is (512, 1000] in all 15 runs on both cells, so no two runs differ in onset under the fixed rule (intervals must be disjoint to differ). The half-rise is (512, 1000] in 14 runs and later in pythia-160m-deduped on both cells, where its onset is still (512, 1000] and the half-rise moves because of how I behaves afterwards. On the random cell its I falls from 15.33 at step 1000 to 6.49 at step 108000 and then climbs to its peak, 16.78 at step 140000; the last checkpoint below half that peak is late in training, so the half-rise is (119000, 120000]. On the natural cell its I keeps growing, to 26.87 at step 143000, so 12.21 at step 1000 is below half the peak and the half-rise is (1000, 2000].

The size of I is where the deduplicated runs stand out. At step 1000 on the random cell, the ten 70M runs span 10.78 to 14.88 logits; pythia-70m-deduped (16.54) and pythia-160m-deduped (15.33) are both above that range, and the other three models are inside it. On the natural cell every run is inside the 70M range (11.70 to 15.48).

**Value pathway.** Panel D passes in all 15 runs on both cells. ℓ* is 3 in eight of the ten 70M runs and 4 in seeds 5 and 8, where at step 1000 the value patch is 12.72 and 11.27 logits through layer 4 and at most 0.10 through layer 3. In the larger models the patch at step 1000 is spread over several layers, so the single layer in panel D carries a smaller share of I: in pythia-410m 6.29 logits go through layer 11 and 0.73 to 1.23 through each of layers 7 to 10 (I = 11.00), and in pythia-1b 3.79, 1.98, 1.57 and 3.69 logits go through layers 4 to 7 (I = 11.93). In pythia-160m-deduped's random cell, panel D is checked only from step 120000 on, because of its late half-rise; its layer-4 patch is 13.49 logits at step 1000. [The 160M value pathway](#the-160m-value-pathway-moves-from-layer-4-to-layer-5) has its own section below.

**Rank readouts.** The definitions fix how passes are counted across runs: a count against the number of tests made, and a pass counts as replicated only if it also passes in the run's deduplicated or non-deduplicated twin. The definitions count tests as runs × sites × references, which gives 60 per cell: 32 pass on the random cell and 30 on the natural cell. Counting both cells, 62 of 120 pass:

| readout | random cell | natural cell |
|---|---|---|
| `ln_final`, match − control | 2 of 15 pass, both negative (70m-deduped, 160m-deduped) | 0 of 15 |
| `ln_final`, match − norepeat | 15 of 15 pass: 10 positive, 5 negative (seeds 1 and 5, 70m-deduped, 160m-deduped, 410m) | 15 of 15, all positive |
| `resid_post_ℓ*`, match − control | 0 of 15 | 0 of 15 |
| `resid_post_ℓ*`, match − norepeat | 15 of 15, all positive | 15 of 15, all positive |

Applying the fixed rules to the two primary random-cell numbers:
- **Match − control at `ln_final`.** Neither deduplicated run's pass recurs in its non-deduplicated twin (pythia-70m +0.09%, pythia-160m −0.09%), so by the replication rule neither pass is replicated. Both deduplicated values do fall outside the range of the ten 70M runs (−1.36% to +1.12%), which is what the rules require for a difference with deduplication to count, and the difference has the same sign at both sizes. The ranges here compare point estimates. Seed 8's −1.36% (−2.04% to −0.69%) and pythia-1b's −1.12% have intervals that exclude 0 but are inside the 2% margin, and seed 8's interval overlaps 160m-deduped's (−3.30% to −1.72%).
- **Match − norepeat at `ln_final`.** It passes in both members of both twin pairs, so the rule as written counts it as replicated, but the sign flips within each pair (pythia-70m +3.25% against 70m-deduped −18.7%, pythia-160m +3.63% against 160m-deduped −15.6%). The ten 70M runs alone give both signs, from −2.87% (seed 1) to +7.09% (seed 6). pythia-410m's −3.61% is just outside that range, but it has no twin, and pythia-1b's +6.27% is inside it, so the two larger models, neither with a twin, give no sign of a trend with size. Match and norepeat prompts also differ in the context around the query, not only in whether the query token occurred earlier (see the pythia70m-main definition), so this readout doesn't isolate the repeat. I report the sign split as it is, without adding a rule for it.

The natural-filler cell and the secondary site agree with each other in every run: match − control never passes, and match − norepeat always passes with a positive sign.

## What the relative differences are made of

PR at `ln_final` roughly doubles or more across (512, 1000] in every run (match, random cell: 1.94× in 70m-deduped to 4.7× in 410m), and the readout compares the three conditions on that rise. At step 512 the three conditions agree within 0.71% in every run; by step 1000 they have moved apart by a few percent in most runs and by about 20% in the deduplicated ones (random cell, full-sample estimates; the natural cell is in [tables.md](tables.md)):

| run | PR at step 512, match / control / norepeat | PR at step 1000, match / control / norepeat |
|---|---|---|
| pythia-70m | 64.4 / 64.3 / 64.1 | 156.0 / 155.6 / 150.4 |
| pythia-70m seeds 1–9 | match 62.7–69.3, conditions within 0.60% | match 141.1–168.6; norepeat between 7.2% below and 2.5% above match |
| pythia-70m-deduped | 67.5 / 67.3 / 67.1 | 130.9 / 137.2 / 159.9 |
| pythia-160m | 65.4 / 65.3 / 65.2 | 141.5 / 141.4 / 136.2 |
| pythia-160m-deduped | 65.4 / 65.4 / 65.3 | 134.6 / 137.9 / 159.3 |
| pythia-410m | 30.4 / 30.3 / 30.3 | 142.6 / 141.7 / 147.4 |
| pythia-1b | 68.0 / 67.7 / 67.5 | 200.2 / 201.5 / 187.1 |

Within each deduplicated run, norepeat's PR at step 1000 is about 160, about 20% above match's (131 to 135) and 16% above control's (137 to 138); in the standard runs norepeat is within about 7% of match, above it in some runs and below it in others. Across runs, though, the unusual values in the deduplicated runs are match and control, which are below every standard run's (match 141.1 to 200.2, control 141.0 to 201.5), while their norepeat is inside the standard runs' range. Absolute PR is only loosely comparable across sizes (pythia-410m's is 30 at step 512), but against the ten 70M runs alone the deduplicated match is 7% below their lowest value and norepeat 1% above their highest. The match − control pass comes from a gap of 2% to 5% between match and control at step 1000.

## The 160M value pathway moves from layer 4 to layer 5

In pythia-160m the layer that carries the source token's value to the query at the onset isn't the one that carries it at the end of training. ℓ* is chosen at step 143000, and there it's layer 5, but at step 1000 almost all of the value patch goes through layer 4 (match − control, random cell, eval split, logits):

| step | layer 4 | layer 5 | layer 6 | layer 8 | layer 9 |
|---|---|---|---|---|---|
| 1000 | 12.00 | 0.82 | 0.10 | 0.00 | 0.00 |
| 2000 | 7.83 | 1.52 | 0.21 | 0.06 | 0.03 |
| 10000 | 4.96 | 3.39 | 0.29 | 0.42 | 0.27 |
| 50000 | 1.96 | 3.31 | 0.12 | 2.31 | 0.54 |
| 143000 | 2.16 | 6.73 | 0.54 | 1.90 | 1.04 |

So panel D for pythia-160m, drawn at layer 5, passes its criterion only narrowly (minimum 0.82 logits, at step 1000), and its value patch has its half-rise at (85000, 86000] on the random cell, long after I's. The secondary rank readout at `resid_post_5` is taken after the layer that carries the pathway at step 143000, not the one that carries it at the onset. The fixed rule picks ℓ* at the last patched checkpoint, so both stay as defined, and this table shows which layer carries the onset.

pythia-160m-deduped has the same depth but doesn't show the move. Its ℓ* is 4, and the layer-4 patch is 13.49 logits at step 1000 and 6.56 at step 143000, while layers 6 and 8 grow to 1.93 and 2.52. Among the 70M runs, the pathway stays mostly at one layer from step 1000 to 143000 in eight of ten (layer 3, or layer 4 in seeds 5 and 8), with at most 2.93 logits through any other layer. Seeds 2 and 7 split it between layers 3 and 4 throughout: 8.45 and 4.47 logits at step 1000 in seed 2, and 7.39 and 3.46 in seed 7, where layer 4 carries more than layer 3 at steps 10000 and 50000. Both have ℓ* = 3, chosen at step 143000. The per-layer patch of every run is in [tables.md](tables.md).

## Exploratory: the relative PR differences through the rise

This section is not a pre-registered readout. I looked at it to understand why the random-cell match − norepeat readout changes sign between runs.

The readout compares step 1000 with step 512, which is one moment on a steep rise. Through the following checkpoints the relative differences keep moving, and in most runs they turn negative (random cell, `ln_final`, full-sample estimate; jackknife standard errors are 0.2 to 1.1 points):

| run | match − control at 1000 / 2000 / 4000 | match − norepeat at 1000 / 2000 / 4000 |
|---|---|---|
| pythia-70m | +0.2% / −1.3% / −0.7% | +3.7% / +4.8% / −3.2% |
| pythia-70m seeds 1–9 | −1.1% to +1.4% / −2.3% to +0.9% / −3.1% to −0.3% | −2.4% to +7.7% / −0.9% to +9.9% / −7.1% to +2.1% |
| pythia-70m-deduped | −4.6% / −2.5% / −3.6% | −18.1% / −7.2% / −15.6% |
| pythia-160m | +0.1% / −1.6% / −4.9% | +3.9% / +2.2% / −13.5% |
| pythia-160m-deduped | −2.4% / −3.4% / −2.0% | −15.5% / −5.5% / −3.4% |
| pythia-410m | +0.6% / −5.4% / −5.4% | −3.3% / −9.1% / −9.6% |
| pythia-1b | −0.6% / −1.7% / −3.9% | +7.0% / −6.3% / −18.9% |

By step 4000, match's PR is below control's in all 15 runs (by less than two standard errors in pythia-70m and seeds 1, 2 and 7), and below norepeat's in 13. One reading, which these runs don't test, is that the runs differ mainly in how soon after the onset match's PR starts falling relative to the references: the deduplicated runs are already there at step 1000, while most standard runs get there between steps 2000 and 4000. The full table, with steps 512 to 10000 and their standard errors, is the last section of [tables.md](tables.md).

## Per-run figures

Each run has a four-panel figure in the layout of `fig1_pythia70m.png`: copy accuracy, Δ and I, PR at `ln_final` and `resid_post_ℓ*` with the relative differences, and the value patch at ℓ*. In the runs measured on a subset (pythia-410m, pythia-1b, seeds 5 to 9) the lines join measured checkpoints, so a straight segment spans checkpoints that weren't measured, most visibly between steps 4000 and 143000 for pythia-1b.

- pythia-70m: [fig1_pythia70m.png](../../figures/fig1_pythia70m.png)
- seeds 1 to 9: [1](../../figures/fig1_pythia70m-seed1.png), [2](../../figures/fig1_pythia70m-seed2.png), [3](../../figures/fig1_pythia70m-seed3.png), [4](../../figures/fig1_pythia70m-seed4.png), [5](../../figures/fig1_pythia70m-seed5.png), [6](../../figures/fig1_pythia70m-seed6.png), [7](../../figures/fig1_pythia70m-seed7.png), [8](../../figures/fig1_pythia70m-seed8.png), [9](../../figures/fig1_pythia70m-seed9.png)
- pythia-70m-deduped: [fig1_pythia70m-deduped.png](../../figures/fig1_pythia70m-deduped.png)
- pythia-160m: [fig1_pythia160m.png](../../figures/fig1_pythia160m.png)
- pythia-160m-deduped: [fig1_pythia160m-deduped.png](../../figures/fig1_pythia160m-deduped.png)
- pythia-410m: [fig1_pythia410m.png](../../figures/fig1_pythia410m.png)
- pythia-1b: [fig1_pythia1b.png](../../figures/fig1_pythia1b.png)

The P7 figure, one row per model (pythia-70m, 70m-deduped, the 160M pair, 410m, 1b) with Δ and I, the relative PR differences at `ln_final` and `resid_post_ℓ*`, and the value patch at ℓ*, is [fig_scale.png](../../figures/fig_scale.png). Its `resid_post_ℓ*` column has its y range set by steps up to 4000, because late in training norepeat's PR at that pre-norm site can be small and the ratio runs to +15 or more; the onset table behind it is [onsets_by_model.md](../../results/pythia/onsets_by_model.md). The per-seed onset table (I, the value patch at ℓ*, and the match − norepeat PR difference, with pythia-70m first) is [seed_onsets.md](seed_onsets.md). All the across-run tables, including the natural cell's raw PR and every run's per-layer value patch, are in [tables.md](tables.md), produced by `python -m pythia.scaling_table`.

## What was run

| run | data | checkpoints measured | families per cell (patched; eval) | patched checkpoints | jackknife | cost |
|---|---|---|---|---|---|---|
| pythia-70m (`pythia70m-main`) | Pile | 154 | 8192 (8192; 6144) | 154 | full | about $78 |
| seeds 1–4 (`pythia70m-seeds-main`) | Pile | 154 | 8192 (8192; 6144) | 154 | full | $79 for all nine |
| seeds 5–9 | Pile | 30 | 8192 (8192; 6144) | 30 | full | (above) |
| pythia-70m-deduped | deduplicated | 154 | 8192 (8192; 6144) | 154 | full | $60 |
| pythia-160m | Pile | 154 | 8192 (8192; 6144) | 154 | trace-based | $102 |
| pythia-160m-deduped | deduplicated | 154 | 8192 (8192; 6144) | 154 | trace-based | $84 |
| pythia-410m | Pile | 59 | 8192 (4096; 2048) | 26 | trace-based | $50 |
| pythia-410m-deduped | deduplicated | 0 (cancelled) | | | | $6 |
| pythia-1b | Pile | 16 | 16 384 (6144; 2048) | 16 | trace-based | $62 |
| pythia-1b-deduped | deduplicated | not run | | | | |

All runs use the prompt design, onset rule, readouts and analysis code of [pythia70m-main](../pythia70m-main/README.md), on the two primary cells (`random_decoy-first_q128_d32` and `natural_decoy-first_q128_d32`). Each run has its own definition and outcome under `induction/experiments/<name>/EXPERIMENT.md`, and its summary arrays are in `induction/results/pythia/<model>/`. Select is the first quarter of each run's families and picks ℓ*; eval is the rest of the patched families and reports the value patch.

**Checkpoint subsets.** Under the budget cap, the subsets were chosen to keep every step up to 4000 (which contains I's onset interval and the rank readout's two checkpoints) and step 143000 (where ℓ* is chosen):
- Seeds 5 to 9: every step ≤ 4000, every 10 000th, and 143000.
- pythia-410m: every step ≤ 4000, 6000, 8000, 10000, a grid with 2000- to 4000-step spacing up to 142000, and 143000. Measurement was stopped at 12:37 UTC on 2 December; the grid is whatever the claim order had reached by then.
- pythia-1b: every step ≤ 4000 and 143000, with nothing in between.

So every readout in the tables is defined for every run. What the subsets lose is the trajectory between steps 4000 and 143000: the onset rule's half-rise for a run whose I peaks late would be on a coarser grid, and panel D's minimum is taken over fewer patched checkpoints.

**Precision.** Every P7 run uses float32 with TF32 off. `pythia-scale-pilot` compared TF32 against float32 at step 143000 on the primary cells. Mean I agreed within one standard error (160m random cell 11.571 in float32 against 11.490 in TF32, SE 0.232; 410m random cell 7.335 against 7.354, SE 0.045), but individual families did not: the largest per-family difference in Δ was 75.2 logits in 160m (random cell, where the mean |Δ| is 4.54) and 1.38 logits in 410m (natural cell, mean |Δ| 8.88), and the largest patch-effect difference in 160m was 100 logits against a largest effect of 312 on the random cell (116 against 345 on the natural cell). That fails the per-family acceptance rule fixed in the pilot, so P7 pays 2.1× (160m, 376 against 179 s per checkpoint) to 2.3× (410m, 2053 against 879 s) in GPU time for float32.

**Jackknife.** The 70M runs (pythia-70m, 70m-deduped and the seeds) use the full 32-block delete-one jackknife, with an eigendecomposition per replicate. 160M and larger use a trace-based jackknife: PR = (tr C)² / tr C² and total variance are jackknifed from per-block traces, without an eigendecomposition per replicate, while entropy rank and top-k fractions are full-sample estimates with no interval. The rank readouts use PR only, so they carry jackknife intervals in every run.

**Other scope trims.** 160M and larger run the primary cells only, without the distance and query-position sweeps. pythia-410m patches on the first 4096 families (ind-core's trim for cost) and pythia-1b on the first 6144 of its 16 384 (coordinator note 004). pythia-1b-deduped was dropped before launch by coordinator note 004, because the deduplicated comparison was to be covered at 70M, 160M and 410M, the brief ranks model size below precision, checkpoint coverage and controls, and the project held most of a shared GPU quota (the 1b definition estimated about 63 to 79 GPU-hours per 1B run). With 410m-deduped cancelled, the first of those reasons no longer holds at 410M, and pythia-410m-deduped was cancelled under the budget cap after the account's spending limit had refused its relaunch for two hours.

**Rules for comparing runs**, fixed in the definitions before any P7 result was seen:
- Two onset (or half-rise) intervals count as different only if they are disjoint.
- A difference with size or with deduplication counts only if it falls outside the range of the ten 70M runs (pythia-70m and seeds 1 to 9).
- Rank-readout passes are reported as a count against the number of tests made (runs × sites × references).
- A pass counts as replicated only if it also passes in the run's deduplicated or non-deduplicated twin.

**Infrastructure.** In pythia160m-main, GPU 3 throttled thermally (87 °C, 645 of 1980 MHz); its remaining checkpoints were moved onto GPUs 0 to 2, and every later run takes checkpoints from a shared list by claim files (`run.py --claim`), so a slow GPU just finishes fewer of them. The account-wide $200/h spending limit refused the 160m-deduped launch from 06:10 until it was placed at about 09:10 UTC. pythia410m-deduped was first placed on A100s, slower than its definition allows, and was stopped before any checkpoint finished; its relaunch was refused by the spending limit from 10:37 until it was cancelled. Under the budget cap, pythia-1b was stopped by creating claim files for every step outside its 16, so each process finished its current checkpoint and the job's own analysis ran on what existed, and seeds 5 to 9 took their step list from a `STEPS` file read by `run_shards.sh`.

## Not checked

- Neither pythia-410m nor pythia-1b has a deduplicated twin, so none of their passes can meet the replication rule, and a size effect at those sizes can't be separated from a data effect.
- The 70M seed range that the rules use is built from ten runs, five of them on the 30-checkpoint subset. All five have every step up to 4000, so their onset intervals and rank readouts are as resolved as the full runs'.
- pythia-1b has no checkpoint between steps 4000 and 143000, so nothing here describes its later training.
