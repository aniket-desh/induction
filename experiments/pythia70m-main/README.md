# Pythia-70M: copying emerges inside one checkpoint gap, and the marginal spectrum doesn't distinguish it

Key-dependent copying appears in Pythia-70M between steps 512 and 1000. On 8192 matched random-filler families, I (how much more swapping the source token moves the prediction when its key matches the query) goes from 0.02 logits at step 512 to 12.68 logits at step 1000 (95% interval 12.53 to 12.83). Both its onset and its half-rise fall in (512, 1000], which the released checkpoints can't split.

Across that interval the participation ratio of the query-site activations doesn't separate the matching-key prompts from the swapped-key controls. The change in their relative difference at `ln_final` is +0.09% (Bonferroni interval −0.45% to +0.64%), against a pre-set margin of 2%. It does separate them from prompts where the query token is new in context, by +3.3% (+2.3% to +4.2%).

A value patch of the source token's value vector into layer 3, read at the query, moves the prediction by 12.05 logits in the matching-key condition and 0.07 in the lag-matched control at step 1000. At step 143000 the same patch moves it by 9.12 logits in match and 0.30 in control; the difference, 8.83 logits, is 85% of Δmatch.

![Figure 1](../../figures/fig1_pythia70m.png)

*Figure 1.* Pythia-70M, primary cell: random filler, source–query distance 32, query at position 128, 8192 families. All 154 checkpoints are shown, with step 0 drawn at the left edge. Shaded band: onset interval of I.
- **A.** Copy accuracy at the query, as top-1 over the vocabulary (solid) and as the two-way B-versus-C choice (dashed, chance 0.5).
- **B.** Δ for each condition and I, with 95% paired-bootstrap intervals over families.
- **C.** Participation ratio at the query for match, control and norepeat, at `ln_final` (after the final LayerNorm, primary) and `resid_post_3` (the residual after block 3), with the relative differences below and 32-block jackknife intervals. Control is itself an induction event, since its query token occurs earlier followed by E; norepeat is not.
- **D.** Source→query value patch at layer 3, eval split (6144 families). Layer 3 was chosen on the select split at step 143000.

The layer-by-checkpoint heatmaps of all three patches are in [fig1_pythia70m_heatmaps.png](../../figures/fig1_pythia70m_heatmaps.png). PR and the top-1 eigenvalue fraction at every site are in [fig1_pythia70m_sites.png](../../figures/fig1_pythia70m_sites.png).

## The measurement, with one family

Each family is six prompts of 129 tokens that share their filler and positions. The first family of the natural-filler primary cell reads (`[X: token]` marks a designed token):

```
match-B    … metabolically active[D: Ten][E:asing] and … CD63 and Rab[A:AA][B: Systems]7. The NTHi-CV … epithelial[A:AA]
control-B  … metabolically active[A:AA][E:asing] and … CD63 and Rab[D: Ten][B: Systems]7. The NTHi-CV … epithelial[A:AA]
norepeat-B … metabolically active[G:ples][E:asing] and … CD63 and Rab[D: Ten][B: Systems]7. The NTHi-CV … epithelial[A:AA]
```

The C prompts replace ` Systems` with ` sources`. At the final `AA`, m = logit_C − logit_B. Each condition's Δ is m(C prompt) − m(B prompt), and I = Δmatch − Δcontrol. Match and control use the same tokens in the same positions with the two keys swapped. Norepeat replaces the earlier A with G, so the query token is new in context and Δnorepeat measures recency and unigram preference alone. All 40 cells of the design, the token pool and the checks on every family are described in [`induction/pythia/prompts.py`](../../pythia/prompts.py) and the [pilot write-up](../pythia70m-pilot/README.md).

## Results

**Behaviour.** In the primary cell, Δmatch, I and both copy accuracies all have their onset and half-rise in (512, 1000]. The onset rule is fixed in the definition: a run of checkpoints from the last one below 10% (or 50%) of the peak with an interval excluding 0, up to the peak.

| step | Δmatch | Δcontrol | Δnorepeat | I | two-way accuracy, match |
|---|---|---|---|---|---|
| 0 | 0.000 | 0.000 | 0.000 | −0.000 [−0.000, 0.000] | 0.500 |
| 256 | 0.017 | 0.017 | 0.017 | 0.000 | 0.502 |
| 512 | 0.154 | 0.134 | 0.134 | 0.020 [0.018, 0.022] | 0.513 |
| 1000 | 12.95 | 0.27 | 0.35 | 12.68 [12.53, 12.83] | 0.919 |
| 2000 | 13.23 | 0.47 | 0.55 | 12.76 [12.63, 12.89] | 0.949 |
| 143000 | 10.32 | 0.62 | 0.64 | 9.70 [9.56, 9.84] | 0.885 |

- **Control and norepeat.** Δcontrol and Δnorepeat start rising earlier, with onsets in (256, 512], and stay below 1 logit throughout. Δcontrol and Δnorepeat are equal through step 512 (0.134), so this early rise doesn't need the query token to occur earlier; they separate slightly afterwards (0.27 against 0.35 at step 1000).
- **Late decline.** I falls to a minimum of 6.1 logits around step 35000 before recovering to 9.7.
- **Natural-text replication.** The natural-filler cell gives the same onset and half-rise interval, with I = 12.99 at step 1000 and 17.92 at step 143000.
- **Token frequency.** I is the same whether B or C is the more frequent token: 12.67 against 12.69 at step 1000.
- **Copy accuracy.** Top-1 copy accuracy stays low (0.23 at step 1000, at most 0.36 at step 5000), so the logit readouts are the endpoints.

**Marginal spectra.** All three conditions follow one large shared trajectory. PR at `ln_final` (random-filler cell, match) is 157 at step 0, falls to 38 at step 64 and to its minimum of 11.9 at step 128, then recovers to 64 at step 512 and 156 at step 1000. Through step 1000, match and control stay within 0.30% of each other at every site in the random-filler cell, and within 0.61% in the natural-filler cell.

The pre-registered primary readout is the change in (PR_match − PR_x)/PR_x across I's onset interval (512, 1000], at `ln_final`, Bonferroni-corrected over the two references, with a 2% margin:

| reference x | site | change across (512, 1000] | Bonferroni interval | passes |
|---|---|---|---|---|
| control | `ln_final` | +0.09% | −0.45% to +0.64% | no |
| norepeat | `ln_final` | +3.25% | +2.31% to +4.20% | yes |
| control | `resid_post_3` (secondary) | +0.02% | −0.31% to +0.35% | no |
| norepeat | `resid_post_3` (secondary) | +17.1% | +16.6% to +17.5% | yes |

The readout is defined on the plug-in PR over all 16 384 rows per condition. Its finite-sample bias doesn't cancel exactly between conditions: at step 1000 the unbiased moment estimator puts match − control at −1.6% instead of +0.2%. That shift is about as large as the readout's interval, though still under the 2% margin (see How it was checked).

So at the onset, rank separates prompts whose query token occurred earlier from prompts where it is new. It does not separate a matching key from a swapped one, which is the contrast I measures. The natural-filler cell agrees. At `ln_final` the change against control is −0.45% (−0.98% to +0.08%) and against norepeat +22.0%. At `resid_post_3` the change against control is +0.60% (+0.31% to +0.88%): its interval excludes 0, but it is far below the 2% margin.

**"Flat" is true across the onset, not over all of training.** Later in training, match's PR falls below control's by up to 10.7% at `ln_final` (step 69000, interval −13.6% to −7.7%). Over all 154 checkpoints the jackknife intervals of the relative difference span −13.9% to +0.75%. Match − norepeat reaches −13.4% at step 60000. These later differences start at the checkpoints just after I's rise (match − control −1.3% at step 2000 and −2.6% at step 3000; match − norepeat −11% at step 5000) and peak tens of thousands of steps later, outside I's onset interval. At step 143000 several pre-norm sites are dominated by a few very large directions: PR is 2.4, 2.3 and 4.1 at `resid_post_2`, `resid_post_3` and `resid_post_5`, with the top eigenvalue holding 64%, 66% and 49% of the variance, against PR 153 and 3.5% at `ln_final`. PR at those sites late in training mostly measures those directions.

**Patching** (eval split, 6144 families, mean of both directions, positive means toward the donor's source token):

| step | source residual, layers 0–3 | source residual, layer 4 | query residual, layer 4 | value patch, layer 3 | value patch, layer 4 |
|---|---|---|---|---|---|
| 512 | 0.06–0.15 | 0.03 | 0.11 | 0.02 | 0.02 |
| 1000, match | 12.9–13.0 | 0.74 | 12.24 | 12.05 | 0.93 |
| 1000, control | 0.16–0.27 | 0.09 | 0.15 | 0.07 | 0.06 |
| 143000, match | 10.2–10.4 | 0.87 | 9.35 | 9.12 | 1.05 |
| 143000, control | 0.46–0.62 | 0.13 | 0.37 | 0.30 | 0.09 |

In match, the source token's information stays at the source position through layer 3, and by layer 4 it is at the query. Replacing only the value vector that layer 3's heads read from the source position, keeping each recipient's own attention pattern, transfers most of it. This patch is source-specific and pathway-specific, and it affects match far more than control, so it meets the definition's criterion for "a pathway through layer 3": at least 0.5 logits with an interval excluding 0, at every patched checkpoint from step 1000 on. The minimum was 5.10 logits, with lower bound 4.99.

The query residual patch at layer 6 equals Δ by construction and is the positive control; at layer 5 it already transfers 12.98 of 13.02 logits at step 1000. The value patch at layer 3 has the same onset and half-rise interval as I, (512, 1000]. It is one layer's attention edge summed over its 8 heads, not the whole pathway: layer 4 carries about another logit. Which heads carry it is reported by the full patching study (`patch70m-main`): {L3H1, L3H6, L4H6} at step 1000 and {L3H1, L3H3, L3H5, L3H6} at step 143000, carrying 88–97% of the layer-3 value patch.

## How it was done

- **Model and checkpoints.** All 154 checkpoints of `EleutherAI/pythia-70m`, from step 0 to step 143000; each revision's Hub commit is in [summary/revisions.json](summary/revisions.json). The model was run in float32 with TF32 off, through our own forward pass, which matches plain HF to within 2e-7 relative per block, with end-to-end logits within 2e-4 relative (0.015 logits at the query at step 143000) ([pilot](../pythia70m-pilot/README.md)).
- **Prompts.** 40 cells of matched families, built once and reused at every checkpoint (manifest at [`results/pythia/manifest/`](../../results/pythia/manifest/)). The primary cells have 8192 families each and every other cell 1024. Each family has 6 prompts, about 51 M tokens per checkpoint before patching.
- **Behaviour.** Logits at the query. Intervals are paired bootstraps over families (10 000 resamples, with the same resamples at every checkpoint).
- **Spectra.** Computed on exactly the prompts the behaviour is measured on: the query activations at 8 sites, pooling each condition's B and C prompts (16 384 rows per condition), as a float64 covariance with a delete-one-block jackknife over 32 blocks of families. The pilot write-up defines the sites; `ln_final` is after the final LayerNorm.
- **Patching.** On every family of the primary cells, in both directions, for every condition: source and query residual patches at every layer, and the source→query value patch at every layer.
- **Reproducing.** All analysis choices were fixed in [EXPERIMENT.md](EXPERIMENT.md) before the run, except the zero of two-way accuracy, corrected during the run after the 44-checkpoint look and recorded as an amendment. Its commands and `induction/pythia/` reproduce everything here; `plot_fig1.py` makes the figures from `summary/`.
- **Compute.** 4 × H100 for 4.4 h, about 370 s per checkpoint per GPU, about $78.

## How it was checked

- **Exact checks** at steps 0, 1000 and 143000, all passing (pilot, 74 of 74):
  - the model against HF, block by block;
  - the patch identities: source patch at layer 0 = Δ, query patch at layer 6 = Δ, and the null patches = 0;
  - swapping the B and C labels;
  - PR on synthetic spectra;
  - the structure of every family.
- **I at step 0** is −0.000 with an interval including 0.
- **Frequency split.** I computed separately for families where B or where C is the more frequent token agrees to 0.03 logits at step 1000.
- **Natural-filler cell.** The replication gives the same onset and half-rise intervals for I, Δmatch and both copy accuracies, and the same pass/fail outcome on every rank readout; its Δcontrol and Δnorepeat onsets are (512, 1000] rather than (256, 512].
- **Early look.** A partial analysis of the first 44 checkpoints to finish (all steps up to 4000 plus a spread of later ones) matched the final numbers at those checkpoints. It also turned up one analysis bug, fixed before the final analysis: two-way accuracy was run through the onset rule from 0 rather than from its chance level 0.5. This is recorded as an amendment.
- **Copying criterion** (I's interval excludes 0 from some checkpoint onward, with a final mean above 1 logit): computed from the summary file. The pod ran a version of `analyze.py` from before this key existed. On the random cell, I excludes 0 from step 256 to the end, with means of 0.000 and 0.020 at steps 256 and 512, and its final mean is 9.70.
- **Finite-sample bias of PR.** At step 143000, PR of match at `ln_final` is 124, 142, 150 and 153 at 1/8, 1/4, 1/2 and all families, and 160 from the unbiased moment estimator. Comparing conditions cancels only part of this bias: at step 1000 the relative match − control difference at `ln_final` is +3.8%, +1.9%, +0.8% and +0.2% at 1/8, 1/4, 1/2 and all families, and −1.6% from the unbiased estimator. The readouts use the all-family plug-in PR.

## Not checked

- **When I rises inside (512, 1000].** The dense-checkpoint replica (`ind-dense`) is training Pythia-70M's first 4000 steps with dense checkpoints to answer this. Until it reports, the rise of I, of the layer-3 value patch and of the match − norepeat PR difference can't be ordered against each other.
- **Lag-aligned against source-aligned measures** (brief §4). This is not part of this run.
- **Other sizes, deduplicated data and seeds.** These are defined as P7 (`pythia70m-deduped-main`, `pythia160m-main` and others); when this was written the definitions were drafts and hadn't been launched.

- **Fact check.** A fact-checker pass over about 110 claims found 14 that didn't fully hold, all corrected here. The corrections cover: the step-143000 value-patch number (9.12 in match; 8.83 is match − control); which query layers equal Δ by construction; the finite-sample bias of PR differences; the timing of the late spectral differences; the scope of the natural-filler agreement; the HF-agreement figures; the token count; an untested reason for low top-1 accuracy; the head attribution, which `patch70m-main` had already reported; and the run status of P7.

## Judgement calls

- **Panel C site.** The coordinator fixed it as `ln_final`, with `resid_post_3` beside it, after seeing the three-checkpoint pilot spectra and before the full curves existed. Those pilot spectra already showed match − norepeat at +17% at `resid_post_3` (step 1000) and +44% at `resid_post_5` (step 143000). The reason given, that pre-norm PR is dominated by a few huge directions late in training, doesn't depend on that comparison. Every site is in the supplementary figure and in `summary/spectra.npz`.
- **The norepeat condition.** It was added to the brief's match/control design. Without it the reader would see only that rank doesn't separate match from control, and not that it does separate repeated from novel query tokens.
- **Saved activations.** Bulk activations were not kept; only a 256-family audit sample of query activations per primary cell was saved (coordinator note 002). Later analyses recompute activations on a GPU from the loader and the manifest.
