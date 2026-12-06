# In-context bindings in Llama-3.1-8B: one source is read cleanly, and frequency beats recency when demonstrations conflict

**Status (2026-12-04, 16:45 UTC).** Both runs finished on one A40, which existed for about 44 minutes and cost about $0.43 (orch estimate). All checks
in the code pass, after one amendment to a mis-specified check. bfloat16 moves the logit differences by 0.03–0.06 on
average against float32. No worker is running. Nothing is pushed. Left for you: the reading of the `none` baseline
below is a guess I didn't test.

With a single earlier source, Llama-3.1-8B prefers the value that followed the matching key and ignores which other
key a value followed. Swapping the two keys while keeping every token in place moves z_S − z_E by
**K = 18.98 logits [18.78, 19.19]** on natural-text filler and **8.72 [8.55, 8.90]** on random-token filler (2048
families each). With several conflicting demonstrations, frequency wins over recency. After three `A B` and a final
`A E`, the model still prefers B by **2.39 ± 0.12 logits** and makes it the top prediction in 95% of 200 prompts.
Putting `A B` last instead adds **1.79 ± 0.20** logits. One contradicting demonstration costs much more than its
share: B's lead after three `A B` falls from 12.24 to 4.18 or 2.39 when one `A E` is added.

This is one model, one seed of prompts and one prompt layout per question. The logits say which value the model
prefers, not how it computes the preference.

## Single source

Each family draws six distinct tokens from a middle band of Llama's unigram frequencies on held-out Pile text (ranks
1000–11000). It renders them as six prompts of 129 tokens with the same filler and positions. The source pair is 32
tokens before the query and the decoy pair is earlier:

```
match-S     … D E … A S … A        induction says S
control-S   … A E … D S … A        the keys swapped: induction says E
norepeat-S  … G E … D S … A        A is new: induction says neither
S ∈ {B, C}, counterbalanced
```

At the final A, L_SE = z_S − z_E is the raw logit of the source token minus that of the decoy value. Each number below
averages a family's S = B and S = C prompts. Brackets are 95% bootstrap intervals over the 2048 families.

| | natural filler | random filler |
|---|---|---|
| L_SE, match | 10.02 [9.87, 10.16] | 4.32 [4.21, 4.43] |
| L_SE, control | −8.97 [−9.12, −8.81] | −4.40 [−4.53, −4.28] |
| L_SE, norepeat | 0.53 [0.39, 0.68] | 0.07 [−0.01, 0.14] |
| K = L_SE(match) − L_SE(control) | 18.98 [18.78, 19.19] | 8.72 [8.55, 8.90] |
| log p(S), match | −1.75 [−1.82, −1.67] | −6.17 [−6.26, −6.09] |
| log p(E), control | −2.00 [−2.11, −1.90] | −6.02 [−6.13, −5.91] |
| top-1 is S in match / E in control | 0.71 / 0.67 | 0.20 / 0.24 |
| I = Δmatch − Δcontrol (the Pythia endpoint) | 18.58 [18.36, 18.81] | 8.45 [8.26, 8.64] |

Match and control are close to mirror images: the preference flips sign with the keys and has about the same size.
In norepeat it is near zero (0.53 natural, 0.07 random), so neither token is favoured much for its own sake. On random filler the model copies much
less confidently. The source token is the top prediction in only 20% of match prompts against 71% on natural filler,
though the preference still points the right way in both. For comparison, pythia-70m at its final checkpoint gives
I = 17.92 (natural) and 9.70 (random) on the same design with its own tokenizer and families
([pythia70m-main](../pythia70m-main/README.md)), so the 8B model's key-dependent effect on this task is about the same
size. Llama moves more in the conditions where the key doesn't match. Swapping the source token shifts its logit
difference by Δcontrol = 6.87 and Δnorepeat = 5.58 on natural filler, against 1.28 and 1.21 for pythia-70m, so part of
Llama's preference for an in-context token doesn't depend on the key.

![Single source](figures/fig1_single_source.png)

*Figure 1. Llama-3.1-8B, one earlier source, 2048 families per filler type. (a, b) Distribution over families of
z_S − z_E at the final A, averaged over each family's S = B and S = C prompts. Dashed lines are the means and K is the
match − control difference (± 1 SE). In match the source token wins, in control the decoy value E wins by about the
same margin, and in norepeat neither wins. (c) log p of S and of E in each condition; filled for natural filler,
open for random filler. The ±1 SE bars are smaller than the markers. On random filler both copies are about 4
nats less probable, though the preference points the same way.*

## Repeated and conflicting demonstrations

Each prompt has 161 tokens with the query A last. Before it come n_B demonstrations `A B` and n_E demonstrations
`A E` (B always has at least as many). A mirror key D carries `D E` wherever A carries `A B` and vice versa, so B and E
occur equally often. The pairs are interleaved at random with at least two filler tokens between them. A's own order
is random given its last value, which is counterbalanced. Each of the 24 cells has 200 prompts. LD = z_B − z_E at the
query, and ± is one standard error over prompts. Two references bracket the outcome: in-context counting with a
uniform prior, LD = log((n_B + 1)/(n_E + 1)), which ignores order, and "latest wins", where the sign follows the last
demonstration.

**LD by counts and by which demonstration came last:**

| n_B, n_E | last = B | last = E | recency effect | counting |
|---|---|---|---|---|
| 1, 0 | 4.07 ± 0.23 | | | 0.69 |
| 3, 0 | 12.24 ± 0.15 | | | 1.39 |
| 1, 1 | 0.78 ± 0.17 | −0.32 ± 0.18 | 1.10 ± 0.25 | 0 |
| 2, 1 | 3.39 ± 0.16 | 1.60 ± 0.13 | 1.79 ± 0.20 | 0.41 |
| 3, 1 | 4.18 ± 0.17 | 2.39 ± 0.12 | 1.79 ± 0.20 | 0.69 |
| 4, 1 | 4.30 ± 0.17 | 2.73 ± 0.11 | 1.56 ± 0.20 | 0.92 |
| 3, 2 | 1.23 ± 0.12 | 0.55 ± 0.09 | 0.69 ± 0.15 | 0.29 |
| 4, 2 | 1.69 ± 0.11 | 0.88 ± 0.10 | 0.81 ± 0.15 | 0.51 |
| 2, 2 | 0.35 ± 0.10 | −0.29 ± 0.13 | 0.63 ± 0.16 | 0 |
| 3, 3 | 0.13 ± 0.09 | −0.08 ± 0.11 | 0.21 ± 0.14 | 0 |
| 4, 4 | 0.20 ± 0.09 | −0.23 ± 0.10 | 0.43 ± 0.14 | 0 |

The more frequent value wins in every unbalanced cell, in both orders. When the counts are equal, the value that
came last is ahead in every cell, by 0.08 to 0.78 logits (the smallest, (3, 3) with E last, is within one
standard error). Recency is a correction of 1.1–1.8 logits when there is one `A E`
and under 1 logit when there are two or more. It decides the outcome only when the counts are equal, and
even then the order effect is at most 1.10 ± 0.25 logits. Neither reference fits. The model is far more decisive than counting with
unbalanced counts (12.24 against 1.39 after three `A B`). Yet a single `A E` takes most of that lead away, which counting
would not do either. This matches the rebind experiment, where one contradicting example closed most of Llama's lead
whatever the number of earlier examples ([rebind-logits](../rebind-logits/README.md)).

**Three `A B` and one `A E`.** With E last, B keeps log p(B) = −0.87 ± 0.04 and is top-1 in 95% of prompts; E has
log p(E) = −3.26 ± 0.10. With B last, the margin is larger: log p(B) = −0.61, log p(E) = −4.79, top-1 B in 99%.

**How much each demonstration matters.** I removed one demonstration's binding by replacing its key A with a fresh
token. Its influence is how far z_v − z_v̄ (v its value) falls when that happens.

| n_B = 3, n_E = 1 | last = B | last = E |
|---|---|---|
| influence of the `A E` | 6.08 ± 0.17 | 7.63 ± 0.15 |
| sum of the three `A B` influences | 3.76 ± 0.16 | 2.79 ± 0.11 |
| each `A B`, from the last to the first | 1.55 ± 0.07, 1.40 ± 0.09, 1.02 ± 0.10, 0.92 ± 0.10 | 1.05 ± 0.05, 0.84 ± 0.05, 0.90 ± 0.05 |

The lone `A E` is the most influential demonstration in both orders, because nothing else supports E. Removing it
lets B's lead jump by 6–8 logits, while removing one of three `A B` costs only about 1, since the other two still
support B. These are leave-one-out effects, and they don't add up to LD: the three `A B` together beat the `A E`
although each is individually weaker. The `A E`'s influence falls with its distance from the end, from 7.30 ± 0.26
(second to last) to 5.20 ± 0.30 (first). The same redundancy shows when every demonstration is `A B`: one or two
demonstrations each carry about 4 logits, three carry 1.2–1.7 each, and four carry 0.6–0.7 each. The last
demonstration counts a little more than the earlier ones.

![LD by counts](figures/fig2_conflict.png)

*Figure 2. LD = z_B − z_E at the query after n_B `A B` and n_E `A E` demonstrations, with B last (filled blue) or E
last (open orange), one column per n_E. Top: the prompts as built. Bottom: the same prompts with every demonstration
key A replaced by a fresh token, which removes every binding to the query key. Dotted: in-context counting,
log((n_B + 1)/(n_E + 1)). The n_E = 0 column has its own y scale. Bars are ±1 SE over 200 prompts per point. The more
frequent value is ahead in every unbalanced cell, and putting B last raises LD in every cell. The bottom row is not flat: part of the
order effect is present without any binding.*

![Influence by rank](figures/fig3_influence.png)

*Figure 3. Leave-one-out influence: how far z_v − z_v̄ (v the demonstration's value) falls when only that
demonstration's key A is replaced, by rank from the end (1 = last). (a) Cells where every demonstration is `A B`:
with more of them, each matters less. (b, c) Three `A B` and one `A E`, with E last or B last. In (c) the `A E`
sits at a random earlier rank, so each orange point averages only the prompts with the `A E` at that rank. Bars are
±1 SE over prompts.*

**The baseline with every key replaced is not neutral.** LD(none) replaces every demonstration key A with its own
fresh token and keeps all values in place. It still prefers B by up to 3.02 ± 0.17 (four `A B` pairs, no `A E`), and
it also depends on which value came last. My guess is that the model generalises from the pattern "a token seen once
is followed by B" to the new query token, but I didn't test that. Because of this, the order effect largely
disappears from LD(orig) − LD(none) at balanced counts: the `none` version carries the same order dependence. The
tables in `conflict/tables.md` give both, and the conclusions above use LD itself.

## Checks

- **Prompts.** The manifest builder now takes any tokenizer. It reproduces the original Pythia families and pool
  exactly. The structural checks pass on every family of both Llama cells. The conflict generator recounts every
  bigram, count, gap and variant, passes on all 24 cells, and catches three planted corruptions.
- **Readout.** On the original pythia70m-main families, the new single-source pipeline matches the stored step-143000
  logits to within 0.02 (logits near 1000), with the same top-1 token on every prompt. On GPT-2, the stored conflict
  logits equal a plain forward pass (difference 0.0). On the worker, the gathered unembedding matches the model's own
  logits: 0.060 in bfloat16 against a tolerance of 0.29, and 5e-5 and 4e-5 in float32 against 1e-3.
- **Analysis.** The single-source K and I, and the conflict LD and influence, equal plain numpy recomputations (on the
  pythia-70m and GPT-2 smoke tests). There, the bootstrap interval for K matched mean ± 1.96 SE to within 0.05.
- **Precision.** The first 32 families or prompts of every cell were rerun in float32 (`fp32_compare.txt`). Mean
  absolute change of z_S − z_E: 0.059 (natural) and 0.031 (random), at most 0.35. Change of LD over 5056 matched
  rows: mean 0.034, at most 0.25. No bias in either (mean signed change ≤ 0.003). K on the matched families moves by
  0.01, and top-1 agrees on 96–100% of prompts.
- **Amendment 1.** The first run stopped at a single-source check that compared a 96-prompt batch with the same six
  prompts run alone. In bfloat16 those round differently through every layer (0.46 logits), which the check then
  read as an error. A diagnostic on the worker (`diag_logit_check.json`) showed that identical inputs agree to 0.06.
  The check now compares identical inputs with the same tolerance ([EXPERIMENT.md](EXPERIMENT.md)).

## Limits

- One model, one tokenizer band and one seed of prompts. The conflict layout places the pairs at random. Recency
  therefore comes with distance in tokens, and the two are not separated.
- The influence measure is leave-one-out. It is clear about redundancy but cannot give an additive share for each
  demonstration.
- Random-token filler is far from text, and Llama copies much less confidently there than in natural filler. The
  conflict prompts use random filler, so their absolute logits may be smaller than in text.

## Files

`singlesrc/` and `conflict/` hold the raw readouts (`readouts*.npz`), `config.json`, `summary.json`, `tables.md` and
per-run figures. `figures/` holds Figures 1–3 as PDF and PNG, made from the raw readouts by `plot_figures.py`.
`fp32/` holds the float32 reruns. `manifest/` holds the Llama prompt families and token pool. Code:
`induction/singlesrc/`, `induction/conflict/` and `induction/pythia/prompts.py`. To reproduce the analysis from
`induction/`: `python -m singlesrc.analyze --run experiments/llama-demos/singlesrc` and `python -m conflict.plot
--run experiments/llama-demos/conflict`.
