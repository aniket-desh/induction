# Natural-text replication: repeated-trigram events on Pythia-70M, all 154 checkpoints

On held-out Pile text, Pythia-70M's accuracy on repeated trigrams jumps between steps 512 and 1000 (0.42 to 0.91,
n = 16384 documents, 96 tokens of context), as in the collaborator's plot. Over that same interval the
participation ratio (PR) of the final-layer activations at those positions moves close to the primary control. The
paired relative PR difference against the identical-target control changes by +4.6 points (95% interval +3.6 to
+5.6), which is the pre-registered reading "small detectable change": it excludes zero but isn't clearly beyond the
±5-point margin fixed before the run. Three things qualify the "curves stay together" reading. First, the groups'
PRs already differ by 23% at step 0, an input effect that the collaborator's plot doesn't show. Second, against the
first occurrence of the same trigram, a secondary control with almost no step-0 difference, the PR difference rises
by 6.9 points [6.0, 7.8] during the jump, which meets the secondary "distinguish" reading. Third, and found after
looking at the figures, a larger difference of the opposite sign opens up after the jump: the repeated-trigram PR
falls about 15 points behind both controls between steps 1000 and 2000, and against the first occurrence it goes
from +8% at step 1000 to −14% at step 10000 before partly shrinking late in training.

![Main figure, context 96](../../figures/fig_natural_pythia70m.png)

*Accuracy (a), target log-probability (b), PR (c) and entropy effective rank (d) at the final-norm output for the
three groups, and the paired relative differences (e, f), over all 154 checkpoints. The x axis is linear below 1
and logarithmic above it, so step 0 can be shown. Bands are 95% intervals: document bootstrap (10 000 resamples)
for behaviour and a 32-block document jackknife for spectra. The grey bands mark the onset interval [128, 256]
and the half-rise interval [512, 1000] of the accuracy difference repeat − identical target; the half-rise
interval is the primary window. Context 512: [fig_natural_pythia70m_L512.png](../../figures/fig_natural_pythia70m_L512.png).*

## The pre-registered readings

The definition ([EXPERIMENT.md](EXPERIMENT.md)) fixed one primary quantity before the run. That quantity is D, the
change of the relative PR difference (repeat − x)/x between the two ends of the behavioural half-rise interval,
at the final LayerNorm output (`ln_final`), at context 96, with x the identical-target control. D is read together
with its excess E over the two adjacent windows of the same width, E = D − mean(D over adjacent windows). E is a
placebo for drift that has nothing to do with the behavioural change. The margin is ±5 points of relative PR.

| Reading | Rule | Result | Verdict |
|---|---|---|---|
| Behaviour replicates | half-rise interval of the accuracy difference repeat − identical target inside steps 256–2000 | [512, 1000] | **met** |
| Spectra distinguish the events | D and E intervals both entirely outside ±5, same side | D = +4.6 [+3.6, +5.6]; E = +13.6 [+12.4, +14.9] | not met (D straddles +5) |
| Spectra track the controls | D interval inside ±5 | upper end +5.6 | not met |
| Small detectable change | D excludes 0, neither of the above | | **this one** |

The secondary readings use the same rules (context 96 and `ln_final` unless stated otherwise):

| Contrast | D across [512, 1000] | E | Reading |
|---|---|---|---|
| PR, repeat − first occurrence (n = 10201) | +6.9 [+6.0, +7.8] | +12.5 [+11.4, +13.6] | distinguish |
| PR, repeat − random non-repeat | +5.2 [+3.8, +6.5] | +16.4 [+14.9, +17.9] | small detectable change |
| Entropy effective rank, repeat − identical target | −4.7 [−5.1, −4.2] | −1.9 [−2.5, −1.3] | small detectable change |
| PR, repeat − identical target, context 512 (n = 8191) | +1.1 [−0.3, +2.4] | +7.3 [+5.7, +8.9] | track the controls |
| PR, repeat − first occurrence, context 512 (n = 3594) | +8.1 [+6.9, +9.3] | +12.4 [+10.7, +14.1] | distinguish |
| PR, repeat − identical target, `resid_post_5` (before the final norm) | +14.4 [+13.2, +15.5] | +21.5 [+20.1, +22.8] | distinguish |

The other pre-registered windows for the primary contrast: across the onset interval [128, 256], D = −3.3 [−4.5,
−2.0]; from the onset start to the half-rise end, [128, 1000], D = −2.0 [−3.7, −0.2] with E = −5.6 [−8.3, −2.8].
In the pre-registered behaviour subset without token runs (a ≠ b and b ≠ c, n = 14790), the half-rise interval of
the accuracy difference is still [512, 1000].

E is large and positive in almost every row, but that isn't because the half-rise window stands out. In the next
window, [1000, 2000], the contrast falls sharply (by −14.7 [−15.3, −14.1] points for repeat − identical target),
and that drop pulls the adjacent-window mean down. So E here mostly reflects what happens after the jump, which the
next section describes.

## What the spectra do around the jump

The relative PR difference repeat − identical target at `ln_final`, context 96, at selected checkpoints:

| step | 0 | 64 | 128 | 256 | 512 | 1000 | 2000 | 4000 | 16000 | 143000 |
|---|---|---|---|---|---|---|---|---|---|---|
| accuracy, repeat | 0.000 | | 0.252 | 0.313 | 0.418 | 0.906 | 0.927 | 0.925 | | 0.938 |
| relative PR difference (%) | −23.3 | −19.4 | −1.6 | −4.8 | −8.1 | −3.5 | −18.2 | −21.3 | −19.4 | −11.8 |
| 95% interval | [−25.3, −21.4] | [−20.8, −18.0] | [−3.0, −0.1] | [−5.8, −3.9] | [−9.2, −7.1] | [−5.0, −2.0] | [−19.5, −17.0] | [−22.4, −20.2] | [−20.8, −18.0] | [−15.3, −8.2] |

The story has three parts.

1. **Step 0.** The untrained network already gives repeated-trigram contexts a 23% lower PR than the identical-target
   control, and 41% lower than the random non-repeat. Its weights know nothing yet, so this comes from the inputs:
   a context that contains a repeated trigram is more repetitive text, and even random weights map it to
   lower-dimensional activations. A raw difference after training therefore says nothing on its own about what the
   model learned, which is why the readings use the change D.
2. **Steps 64–1000.** PR collapses to between 3 and 6 at step 64 in every group. By step 128 the difference
   from the identical-target control nearly vanishes (−1.6%), while the difference from the random non-repeat flips
   to +14%. Through the behavioural jump the three PR curves stay within 10% of each other (at step 1000: 70.3,
   73.4 and 72.8). This matches the collaborator's qualitative picture, now with intervals.
3. **After step 1000.** Accuracy on repeated trigrams has saturated by step 1000, but the PR of those positions then
   grows more slowly than the controls'. By step 2000 the difference is −18%, and it stays between −18% and −26% to step 16000.
   The entropy effective rank shows the same thing more clearly (panel f): −3% at step 512, −8% at step 1000,
   −15% to −18% from step 3000 to 20000, a peak of −20.5% at step 27000, and between −9% and −17% after that.

The first-occurrence control isolates the in-context part. It is the earlier position in the same document where the
same trigram first appeared. That position has the event's final two tokens and the same target, but no earlier
copy in its context, so it matches how predictable the target is from its bigram. Its last input token is identical
to the event's, so at the embedding site the two groups' covariances are identical (the difference is exactly 0 at
every checkpoint). At `ln_final` the step-0 difference is +0.6%, with no input effect to speak of.

![First-occurrence control, context 96](../../figures/fig_natural_pythia70m_firstocc.png)

*Documents where the first occurrence is a valid site (n = 10201 of 16384, context 96). (a) Accuracy. (b, c) Paired
relative PR and entropy-rank differences at `ln_final`, with jackknife bands.*

Against this control, the relative PR difference stays within about 1% of zero up to step 512, apart from −2.5% at step 64. It rises to +8.0%
[+7.1, +8.9] at step 1000, then falls to −9.6% at step 3000, −14.2% at step 10000 and −17.1% at step 20000. The
entropy rank difference goes from 0 to about −10% to −12% between steps 3000 and 12000 and reaches −15% to −17% at
some later checkpoints, with a dip back to about −5% to −7% near step 80000. The PR difference also shrinks late in
training (−6.3% at step 80000, −10.2% [−16.1, −4.3] at step 143000). So the
trained model does map repeated-trigram positions to lower-dimensional final-layer activations than positions that
predict the same token from the same bigram without a copy in context. That difference is learned. During the jump
the contrast moves the other way (+1.1% at step 512 to +8.0% at step 1000), and the negative difference develops
after accuracy has saturated. The released checkpoints jump from step 512 to 1000 and then
from 1000 to 2000, so the jump and the start of the divergence can't be ordered more finely than that.

The description of the post-1000 divergence comes from looking at the figures after the run. The pre-registered
analysis computes the [1000, 2000] window only as a placebo for D, not as a hypothesis, so treat the divergence as
an observation to test in a follow-up.

At context 512 the same pattern appears, smaller: repeat − identical target is −1.4% at step 1000 and −11.5% at
step 2000. Against the first occurrence (n = 3594) it goes from +8.6% at step 1000 to between −5% and −12% from step 4000 to about 70000, then
back to zero or above, with wide intervals (+11.2% [−10.6, +33.0] at step 143000).

That follow-up is [natural-replicate](../natural-replicate/README.md). It ran a pre-registered test of the divergence
against the first occurrence on pythia-70m seeds 1–3, pythia-70m-deduped and pythia-160m, and the pattern replicated
in all five runs over steps 5000–20000. Later in training the divergence weakens in every 70m-size run, and at 512
tokens their point estimates turn positive. pythia-160m keeps a large divergence through step 143000.

## Comparison with the collaborator's plot

![Collaborator's plot](../../motivation/3_pythia70m_rank_vs_induction.png)

| | collaborator | this run (context 96) |
|---|---|---|
| documents and positions | 768 documents, 768 positions per group | 16384 documents, one position per group per document |
| checkpoints | 8 (0, 128, 256, 512, 1k, 2k, 4k, 8k) | all 154 |
| uncertainty | none shown | bootstrap and jackknife intervals |
| accuracy, repeat, step 512 → 1000 | ~22% → ~89% | 42% → 91% |
| accuracy at 8k: random / identical target | ~32% / ~46% | 39% / 56% |
| PR at step 0: repeat / random / identical target | ~83 / ~77 / ~83 | 56 / 96 / 73 |
| PR at 1k: repeat / random / identical target | ~73 / ~59 / ~66 | 70 / 73 / 73 |
| PR at 4k: repeat / random / identical target | ~93 / ~97 / ~102 | 94 / 125 / 119 |
| same, on 768-document subsets of this run: step 0 | | 53 ± 4 / 87 ± 4 / 68 ± 5 |
| 768-document subsets: step 1k | | 65 ± 3 / 68 ± 2 / 67 ± 2 |
| 768-document subsets: step 2k (his: ~82 / ~78 / ~85) | | 72 ± 4 / 89 ± 3 / 86 ± 3 |
| 768-document subsets: step 4k | | 84 ± 3 / 108 ± 3 / 104 ± 3 |

The collaborator's values are read off his figure. The subset rows recompute my PR at `ln_final` on 100 random
subsets of 768 documents (the same subsets for all three groups; mean ± standard deviation over subsets;
[subsample768_pr.json](subsample768_pr.json), from `induction/natural/subsample_pr.py` on the saved activations;
the step-4k row uses activations saved by the rerun in
[natural-replicate](../natural-replicate/subsample768_pr.json), which reproduces this run's statistics to a relative
difference below 1e-5). Fewer documents lower every PR by 6–14% (plug-in PR is biased down at small samples), and the
subset-to-subset spread is about 2–5. So sample size accounts for part of the level difference between the two plots,
but not for the difference between groups: at step 0 my 768-document subsets still put the repeated trigram 22–39%
below the controls, where his three values agree to within about 8%, and at step 4k the subsets put it 19–22% below
the controls, where his values sit within about 10% of each other. The location of the jump agrees, and so do the repeated-trigram
PR and the early-training PRs. My control PRs at 1k–4k are 20–30% higher than his, and the accuracy levels and his
step-0 PRs don't match. His three step-0 PRs sit within about 8% of each other, while
mine differ by up to 41%. His post doesn't fully specify the event definition, the hook site or how documents were
chosen, so I can't tell which of these explains the gap. The known differences on my side are:

- **Definition.** I require an unambiguous continuation: every earlier occurrence of the final bigram inside the
  context is followed by the target. I also require that the earlier trigram doesn't overlap the final bigram.
  Non-repeat sites have no earlier occurrence of the final bigram at all.
- **Fixed model position.** Every position is the last of exactly 96 context tokens after an `<|endoftext|>` token,
  so all groups sit at model position 96.
- **Documents.** Documents are truncated to their first 1024 tokens (2048 at context 512).
- **Identical-target controls.** 11.5% of them come from another document, when the event's document has no
  eligible site (21.7% at context 512). This is flagged in the manifest. Restricting to same-document controls
  leaves D at +2.6 [+1.5, +3.6].
- **First occurrence.** I added the first-occurrence control.

## Differences from the full Pile

The text is `monology/pile-uncopyrighted`, which drops Books3, BookCorpus2, OpenSubtitles, YTSubtitles and
OpenWebText2 from the Pile. I use only its validation and test splits, which Pythia was not trained on. Documents
are taken in file order, and a document qualifies only if it is long enough and contains both a qualifying repeat
and a non-repeat site. That favours longer, more repetitive text. At context 96, 19104 documents were scanned to keep
16384. Pile-CC kept 80% of its documents (5700 → 4586), Github 85%, StackExchange 95%, and DM Mathematics and ArXiv
all or nearly all. Full counts are in [L96.json](L96.json) and [L512.json](L512.json).

## How it was done

**Groups.** A site is a target index i in a tokenized document t. The model reads `<|endoftext|>` followed by the L
tokens t[i−L:i] and predicts t[i]. With (a, b) = (t[i−2], t[i−1]), a site is a *repeated trigram* when (a, b)
occurs earlier in the context, not overlapping the final pair, and every earlier occurrence is followed by t[i]. It
is a *non-repeat* when (a, b) doesn't occur earlier in the context. Each document contributes:

- one random repeated-trigram event;
- one random non-repeat site;
- one non-repeat site whose target equals the event's target;
- where it exists, the first-occurrence site, which is a fourth group used only as a secondary control.

Real examples from the first validation document (PubMed Abstracts), last tokens of each context and the target:

    repeated trigram   ...Shorter total sleep time, poorer sleep efficiency          -> ','
                       (' sleep' ' efficiency' -> ',' appears earlier, at document offset 215)
    random non-repeat  ...Language, memory, and executive function assessments were  -> ' done'
    identical target   ...History pertaining to epilepsy and sleep were recorded     -> ','

and one where the identical-target control is itself the first occurrence of the trigram (StackExchange):

    repeated trigram   ...people there are going in circles thinking it's possible or thinking it -> "'s"
    identical target   ...people there are going in circles thinking it                           -> "'s"

**Model and sites.** `EleutherAI/pythia-70m` at all 154 `step*` branches (commits in
[revisions.json](revisions.json)), float32 with TF32 off. Activations at the last position, by forward hooks:

- the embedding output;
- the output of each of the 6 blocks (`resid_post_0` to `resid_post_5`);
- the final LayerNorm output (`ln_final`).

`ln_final` is the primary site because it matches Li et al.'s "final token at the last layer" read through the
usual HF route (`hidden_states[-1]`, which is after the final norm in GPT-NeoX). The paper doesn't say whether its
site is before or after the norm, so `resid_post_5` is reported beside it.

**Statistics.** PR is (Σλ)²/Σλ² and the entropy effective rank is exp(−Σ p ln p) with p = λ/Σλ, where λ are the
eigenvalues of the across-document covariance (float64, population normalisation). Intervals come from a
delete-one-block jackknife over 32 fixed blocks of documents. Paired contrasts are computed inside each jackknife
replicate. Behavioural intervals come from a document bootstrap with 10 000 resamples shared across checkpoints.
The onset interval is the pair of checkpoints after which the mean stays at or above 0.1 of its maximum with an
interval excluding 0, and the half-rise interval is the same at 0.5 of the maximum (the plan's rule P2).

Cost: one H100 for about 2.5 hours at $4.39/h, about $11.

## How it was checked

- **Mining.** The manifests were re-mined on the worker, and their hashes equal the pilot's (`576040be…`, `129b9e00…`).
  An independent brute-force classifier agreed with the miner on all 28456 sites of random synthetic sequences and
  on all 153737 (context 96) and 261821 (context 512) sites of the first 300 selected documents. Every sampled
  manifest row was re-derived from the raw document, including 100 other-document identical-target rows and 300
  first-occurrence rows per context length ([check_L96.log](check_L96.log), [check_L512.log](check_L512.log)).
- **Hooks.** These were checked at steps 0, 512, 1000 and 143000, and every check was exact (maximum difference
  0.0): the hooks match HF `output_hidden_states`, `hidden_states[-1]` equals the final-norm output, and the logits
  equal the unembedding of `ln_final`. `hidden_states[-1]` differs from the last block's output by up to 69 at step
  143000, which is why `resid_post_5` needs its own hook.
- **Spectral code.** It has exact tests (`induction/natural/test_spectra.py`): known spectra, and jackknife
  covariances against direct recomputation with blocks 0, 5 and 31 left out.
- **Embedding site.** Repeat − first occurrence is exactly 0 at the embedding at every checkpoint, as it must be,
  because the two positions share their last token.
- **Sample size.** PR against the number of documents (2048 to 16384) is flat within about 4 at steps 0 and 1000,
  and within about 1 at step 512 ([fig_natural_pythia70m_pr_vs_n.png](../../figures/fig_natural_pythia70m_pr_vs_n.png)), so finite-sample bias
  doesn't drive the paired contrasts there. At step 143000 the plug-in PR jumps around (69, 82, 53, 58), and the
  unbiased estimate is unstable. This matches the wide late-training jackknife intervals: relative PR repeat −
  random non-repeat at step 143000 is −29.5% [−58.4, −0.5]. A few documents with large activations probably
  dominate the covariance there, so late-training spectral values deserve less weight than early ones.
- **Fact-check.** An independent pass compared every number in this write-up with the summary files, logs and code.
  It corrected four ranges read off the figures, a wrong statement about what a 3.5-point margin would give, and the
  opening and closing summaries, which had left out that the first-occurrence contrast meets the secondary
  "distinguish" reading during the jump. It also added the two pre-registered results that were missing.
- **Operations.** There were three out-of-memory failures while four processes shared one GPU at context 512:
  process 0 in pass 1, its batch-128 restart, and process 1 (amendments in the definition). The resumable passes
  finished their checkpoints, and all 154 checkpoint files were present before the analysis ran. Batch size should
  not change per-sequence outputs beyond floating-point rounding; this wasn't tested separately.

## Not yet checked

- **Other model sizes and seeds.** pythia-70m-deduped, 160m and the seed variants would show whether the post-1000
  divergence and the small D are general. The runner takes the model name as an argument; 70M took about 2.5
  GPU-hours at this design, and larger models will take longer. Every claim here is about one model and one training run.
- **Finer checkpoints.** Whether the divergence starts during the 512–1000 jump or after it. Only the dense
  early-training replica in the plan (P8) can resolve that.
- **A heavy-tail-robust spectral estimate** (for example after per-document norm clipping) for late checkpoints. It
  would change the reading of steps above about 50000, not of the primary window.
- **Which directions carry the post-1000 difference.** The saved activations at steps 1000 and 2000 allow this
  without new GPU time.

## Judgement calls

- **The ±5-point margin.** This was fixed before the run. The primary D's interval, [+3.6, +5.6], sits across the
  boundary, so a margin of 6 would have read "track the controls" and a margin of 3.5 would have read "distinguish".
  The verdict is close to the line and should be read as "a few points".
- **The half-rise window, not the onset window, as primary.** The reviewer showed that a trigram model fit on other
  documents already produces an accuracy gap above the 0.1 onset threshold, so the onset window could measure
  n-gram learning. Across the onset window [128, 256], D is −3.3 [−4.5, −2.0].
- **`ln_final` as primary.** At `resid_post_5` the same contrast moves three times as much (+14.4), but late in
  training a few very large residual directions dominate that site's PR, which falls to about 3 by step 143000.
  The final norm removes this. The every-site figure is
  [fig_natural_pythia70m_sites_pr.png](../../figures/fig_natural_pythia70m_sites_pr.png).
- **One event per document.** This keeps positions independent, so the document-level intervals are honest. Taking
  many events per document would give more positions but correlated ones.

## What this means

Against the primary control, the collaborator's observation holds up with intervals: through the 512–1000 jump in
copying accuracy, the final-layer PR of repeated-trigram positions moves within about 5 points of the
identical-target control. "The curves stay together" still isn't the whole picture. The raw difference at step 0 is
an input effect of 23%. Against the first occurrence, which has no input effect, the PR difference rises by about 7
points during the jump, and then a larger difference of the opposite sign (10% to 17% lower PR for repeated
trigrams) develops between steps 1000 and 20000, after accuracy has saturated, and partly shrinks later. That
later divergence was found after looking at the figures. If the project's hypothesis is that a large
dimensionality change accompanies the emergence of the induction mechanism, the primary contrast doesn't support
it at checkpoint resolution. The secondary contrasts show a few-point change during the jump and a larger one after
it. Both can be tested directly with the dense replica (P8) and with other model sizes.
