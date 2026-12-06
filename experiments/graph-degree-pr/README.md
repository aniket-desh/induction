# Words with more graph neighbours have a higher participation ratio in-context, in the late layers of Llama-3.1-8B

In the in-context graph-tracing task of Park et al. (ICLR 2025), the activations at a word with 8 neighbours have a
participation ratio (PR) 32% higher than at a word with 2 neighbours: ratio 1.32, 95% interval 1.26 to 1.39 over 20
random graphs, and higher in every one of the 20. That is at the output of block 26 of Llama-3.1-8B, late in a
context of 1200 word pairs, where the model follows the graph with probability 0.96 or more in every degree class.
The pre-registered reading is "supported". In that late window the effect is confined to late layers: at blocks 8
and 16 the ratio is 0.99 (both intervals inside 0.96 to 1.03), and at block 31 it is 1.70 (1.60 to 1.80). It is modest next to the spread
between words: PR ranges from 4.9 to 21.2 across the 480 nodes, and the per-doubling change is about 15%.

This is one pretrained model, inference only, no training. It cost about $0.42 of GPU time (the toolkit's
estimate: one A100 at $2.19/h for about 11 minutes) against a cap of $10.

![Figure](../../figures/fig_graph_degree_pr.png)

*20 graphs of 24 words, 8 words each with 2, 4 and 8 neighbours. (a) Probability that the next token is a neighbour
of the current word, at the first word of a pair, by degree and context window; dotted lines are the share of the
word's neighbours already shown after it. (b) The primary readout: PR of each node's 384 activations in the last
window at block 26; one dot per node, thin lines per graph, thick line the mean. (c) Degree-8 to degree-2 PR ratio
against context at 32 rows per node, for the three kinds of position. (d) The same ratio by layer in the last
window. (e) PR against the number of rows. (f) Total variance and top-eigenvalue share against degree. Intervals are
95% bootstrap over the 20 graphs.*

## What was measured

Each graph has 24 unrelated words as nodes, 8 each with 2, 4 and 8 neighbours, wired at random. The model reads 1200
pairs "word neighbour", one pair per line, where the first word is uniform over the 24 and the second is a uniform
random neighbour of it. The start of one real sequence (graph 0):

```
 shoe horse
 bird shoe
 horse pencil
 turtle bird
 tiger iron
 salmon leaf
```

In that graph "paper" has 2 neighbours (carpet, leaf) and "clock" has 8 (pencil, salmon, shoe, door, river, leaf,
tiger, flag). Near the end of the sequence the model's next-token probabilities are

- after "paper" (pair 1189): leaf 0.53, carpet 0.46; total on its neighbours 0.99;
- after "clock" (pair 1196): salmon 0.37, flag 0.14, river 0.12, leaf 0.11, pencil 0.09, tiger 0.06, door 0.06,
  shoe 0.03; total on its neighbours 0.98.

A node's rows are the residual-stream activations at every position where that word is the first word of a pair,
late in the context (pairs 600 to 1199, pooled over 24 sequences of the same graph; about 600 rows per node, of
which a random 384 are used so that every node has the same count). PR = (Σλ)² / Σλ² over the eigenvalues of
their covariance. Per graph, the slope of ln PR on log2(degree) over the 24 nodes gives the ratio; the interval is a
bootstrap over graphs.

The first word of a pair is the clean position. Every word is a first word equally often, and the token before it
is always a newline, so neither the row count nor the preceding token depends on degree. Two other kinds of
position were measured as secondary arms because they lack that property: the second word of a pair, and steps of
a plain random walk (the paper's own protocol), where the preceding token is one of the word's neighbours and a
word is visited in proportion to its degree.

## Results

Behaviour first. On the paper's own 4×4 grid, rule-following rises with context as in the paper's Fig. 4: the
probability of a valid next node goes from 0.33 in the first 50 steps to 0.92 over the last 200 of 1400 (16 walks).
The curve was not compared with the paper's numerically. On the 20 graphs
here, the probability of a neighbour at the first word of a pair in the last window is 0.993, 0.984 and 0.964 for
degree 2, 4 and 8, against floors of 0.08, 0.17 and 0.33 for mass spread evenly over the 24 words. The precondition
(each class at least 0.5) is met.

PR in the last window at the first word of a pair, n = 384 rows per node, 20 graphs:

| block | PR, degree 2 | degree 4 | degree 8 | ratio 8/2 [95%] | graphs with a positive slope | ratio with readout directions removed |
|---|---|---|---|---|---|---|
| 8 | 28.7 | 29.1 | 28.5 | 0.99 [0.97, 1.01] | 9 of 20 | 0.99 [0.97, 1.01] |
| 16 | 17.9 | 17.7 | 17.8 | 0.99 [0.96, 1.03] | 8 of 20 | 0.99 [0.96, 1.03] |
| **26 (primary)** | 10.8 | 12.1 | 14.2 | **1.32 [1.26, 1.39]** | 20 of 20 | 1.30 [1.24, 1.37] |
| 31 | 7.0 | 7.9 | 11.9 | 1.70 [1.60, 1.80] | 20 of 20 | 1.71 [1.61, 1.82] |

The label-permutation p-value at blocks 26 and 31 is 0.0001, the smallest the 10 000 shuffles can give. Across
graphs the block-26 ratio ranges from 1.09 to 1.77 (median 1.28).

The controls fixed in advance, at the primary readout:

- **Sample count.** PR is 11 to 14 with 384 rows, far from the cap of 383, and the uncapped moment estimate gives
  the same ratio, 1.34 [1.25, 1.43]. PR against n flattens by n = 256 (panel e).
- **How often the word has occurred.** A degree-8 word has appeared about twice as often as a degree-2 word (2.82
  against 1.37 occurrences per 24 pairs), because it is a second word more often. Fitting degree and occurrence rate
  together, the degree coefficient is +0.197 per doubling [0.120, 0.276] and the rate coefficient is −0.113
  [−0.254, +0.026]. So occurrence rate doesn't account for the effect; the unadjusted degree slope is +0.139.
- **The prediction itself.** A word with 8 neighbours predicts a distribution over 8 tokens, and changes in that
  distribution from row to row could raise PR by themselves. With the readout directions of the 24 node tokens
  projected out of every row, the ratio is 1.30 [1.24, 1.37] at block 26 and 1.71 [1.61, 1.82] at block 31, where
  the projection is exact. The projection removes 2% of the variance for degree-2 words and 7% for degree-8 words
  at block 26. So the extra dimensions are not the node tokens' logit directions.
- **Scale.** Total variance at block 26 is the same at degree 2 and degree 8 (ratio 1.00 [0.98, 1.02]);
  degree-4 words are 9% lower. The top eigenvalue's share falls from 0.24 to 0.18.
- **Context.** The pre-registered qualifier is met: at 32 rows per node the slope in the last window exceeds the
  slope in the first by +0.044 [0.011, 0.074] (ratio 1.09 in pairs 0 to 74, 1.19 in pairs 600 to 1199). This is
  the weakest part of the result, for four reasons. The ratio isn't monotonic in context (1.09, 1.27, 1.08, 1.09,
  1.19 over the five windows). The first window is not a clean "before": the model already puts 0.22 to 0.39 on
  neighbours there. The first-window ratio of 1.09 is not specific to block 26: at the same 32 rows, blocks 8 and
  16 show 1.12 and 1.10 in that window. And the same comparison with the moment estimate is uninformative
  (+0.006 [−0.095, +0.109]). At block 31 the change is clear, +0.165 [0.129, 0.203].

The other two kinds of position show a degree effect at every layer in the last window, including block 8 (ratio
1.27 [1.24, 1.31] at the second word of a pair, 1.47 [1.42, 1.52] in walks). There the preceding token is one of
the word's k neighbours, so more neighbours means more distinct preceding tokens, and an early layer that only
attends to the previous token would produce this without any in-context learning. The model follows walks less
well than pairs: 0.90 in the last window (0.94, 0.91, 0.88 for degree 2, 4, 8).

At the first word of a pair, where the preceding token is fixed, blocks 8 and 16 show no PR difference in the last
window (0.99 at both; the moment estimate at block 8 is 0.95 [0.91, 0.99]). They aren't blind to degree, though.
Total variance falls with degree there (ratio 0.87 at block 8 and 0.78 at block 16), and at 32 rows per node the
first window shows a ratio of 1.12 at block 8 and 1.10 at block 16, which is gone by the last window. So a degree
effect measured on plain random walks, as in the paper's protocol, mixes two things, and only the late-layer part
survives in the last window when the preceding token is held fixed. Full
tables: [tables.md](tables.md); every number: [summary.json](summary.json).

## How it was checked

- **Planted effect, end to end, before the run.** Synthetic per-graph files (6 graphs) with true dimensions 12, 18
  and 24 by degree went through the same spectra, analysis and plotting code and came back as PR 12.0, 17.5 and
  22.9 at n = 384 (ratio 1.91 against a true 2.0; the moment estimate gave 12.5, 18.2, 25.4). Separately, the
  analysis functions' own checks on synthetic log-PR values return "no effect within the margin" with no planted
  slope, and assign an effect planted on occurrence rate to rate, not degree.
- **Exact checks** (rerun on the worker): graph degrees, connectivity, every pair an edge, uniform first words,
  walk visit frequency proportional to degree; covariance eigenvalues against `numpy.cov` to 1e-10; rank-3 data
  gives PR ≤ 3; the projection removes exactly the planted directions.
- **Independent recomputation after the run.** From the saved block-26 activations of graph 0, a separate numpy
  computation (d × d covariance, its own random 384-row subsamples) gives 10.85, 12.87 and 14.29 by degree against
  the worker's 10.82, 12.68 and 13.72, with per-node correlation 0.98. The fact-checker then regenerated graph 0's
  sequences and row order from the seed, which reproduces the worker's exact subsamples, and matched the worker's
  PR to 4e-8 relative at n = 384 and at n = 32 in all five windows. So the 0.57 gap at degree 8 is the random draw
  of rows, and an unusually large one (about three times the noise of an 8-node class mean).
- **Pipeline against the paper.** The 4×4 grid curve above rises as the paper's does. A 7-token probe in the fed
  format (the start token and two pairs with their newlines) was asserted to round-trip through the tokenizer; the
  full sequences were not. All 114 pool words are single tokens.
- **Review.** An independent reviewer read the definition and code before launch. It found one command bug that
  would have stopped the run before the pilot, and four ways a "supported" verdict could be over-read; all were
  fixed before launch (the occurrence-rate adjustment, the context qualifier, the per-class precondition and the
  readout projection come from that review). Its re-check found nothing open.
- **Fact check.** An independent agent checked this write-up against the result files and raw per-graph files and
  recomputed the headline from them. It corrected seven last-digit rounding slips and six overstatements, the main
  one being an earlier claim that blocks 8 and 16 "show nothing" at the first word of a pair; the text above now
  gives their early-window ratios and their fall in total variance.

## Not yet checked

- **Other models.** One model, one precision (bfloat16). The paper's other models are smaller, so each should cost
  no more than this run did. When checked from the coordinator before the run, the Hugging Face token had access
  to Gemma-2-2B but not to Llama-3.2-1B.
- **Steady state or still learning.** Degree-8 words are followed slightly less well (0.964 against 0.993) and have
  had 98.7% of their neighbours shown by the last window against 100%. A longer context, or a comparison of the
  two halves of the last window, would say whether the extra dimensions persist once every neighbour is known.
  Minutes of GPU.
- **What the extra dimensions carry.** They are not the node tokens' logit directions. Whether they encode which
  neighbours were seen recently, or the neighbours' identities, was not tested; the saved activations of two
  graphs allow a first look without a GPU.
- **Float32.** Not compared. Nothing here measures or bounds the effect of bfloat16 rounding on these spectra.
- **Other degree mixes and graph sizes.** One design: 24 nodes, degrees 2, 4 and 8.

## Judgement calls

- **A newline between pairs.** The paper's figure writes pairs as "(apple, banana), (orange, onion)", but its text
  doesn't give the tokenised format. Without a separator, the in-context
  statistics of "what follows this word" would mix graph edges with random pair boundaries. The model follows this
  format at 0.98, and puts 0.996 on the newline after a second word.
- **1200 pairs and 24 sequences per graph,** more than the 700 and 16 first proposed, so that every node has at
  least 384 rows in the last window (the minimum was 530).
- **The walk protocol as the second arm** in place of a shuffled-sequence control. A shuffled control is null by
  construction once degree labels are arbitrary; the label permutation covers it.
- **The context qualifier uses the plug-in PR at 32 rows in both windows,** not the moment estimate the reviewer
  suggested, because the moment estimate from 75 rows is very noisy in the log. Both are reported, and they
  disagree on whether the change is detectable at block 26.
- **Block 26 as primary,** fixed before the run because it is the layer the paper shows for its grid. Block 31 has
  the larger effect; it was a secondary readout.
- **A 10% margin** for the degree-8 to degree-2 ratio, fixed before the run.

## What this means

The hypothesis holds in the form tested: when the model has learned a graph from context, the activations at a word
spread over more dimensions the more neighbours the word has, by about 15% per doubling at block 26 and more at the
last block, and this is not explained by row counts, by how often the word occurred, by the preceding token, or by
the logit directions of the candidate next words. In the Pythia induction study in this repository, the pre-registered readout
(PR after the final LayerNorm, across the checkpoints where copying appears) did not separate matching-key prompts
from swapped-key controls in 13 of 15 runs on random filler, or in any run on natural filler. Here a
dataset-specific PR does track a property of the in-context computation.

The definition, with the criteria and the reviewer's findings, is in [EXPERIMENT.md](EXPERIMENT.md). Code:
`induction/graph/`. Raw per-graph files (1.7 GB, git-ignored): `induction/runs/graph-degree-pr/`.
