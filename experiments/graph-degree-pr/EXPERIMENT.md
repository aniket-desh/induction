---
name: graph-degree-pr
title: Does a token with more graph neighbours have a higher participation ratio in-context? (Llama-3.1-8B, inference only)
status: done
gpu: NVIDIA A40,NVIDIA RTX 6000 Ada Generation,NVIDIA A100-SXM4-80GB,NVIDIA A100 80GB PCIe,NVIDIA H100 80GB HBM3
count: 1
min_gpu_gb: 48
hours: 2
budget_usd: 10
disk_gb: 80
data:
secrets: HF_API_KEY
approved_utc: 2026-12-02T16:29:58Z
result: supported
finished_utc: 2026-12-02T17:03:35Z
writeup: induction/experiments/graph-degree-pr/README.md
---

# Does a token with more graph neighbours have a higher participation ratio in-context? (Llama-3.1-8B, inference only)

## Question

Park et al. (ICLR 2025, "In-Context Learning of Representations") show a pretrained LLM random walks over a graph
whose nodes are unrelated words, and find that the mean activation of each word rearranges to mirror the graph as
the context grows. They only use the mean per word. This experiment asks about the spread around that mean: in the
same task, do the activations at a word that has more neighbours in the graph occupy more dimensions (a higher
participation ratio, PR) than the activations at a word with fewer neighbours? The user's hypothesis is that they
do, because a word with more neighbours has more in-context associations to keep track of.

This is the first, deliberately small stage. It involves no training: one pretrained model, inference only.

## Hypothesis

PR at a word's positions increases with the word's degree once the model follows the graph, and does not depend on
degree early in the context, before the model can know the graph. Counting against it: PR that doesn't change with
degree within the margin below, or that falls with degree. No direction is assumed in the analysis.

## Method

Code: `induction/graph/data.py` (graphs, sequences) and `induction/graph/run.py` (model, behaviour, spectra), at the
commit of this definition. `python -m graph.data` and `python -m graph.run` (no arguments) run their exact checks.

- **Model:** `meta-llama/Llama-3.1-8B` (the paper's main model; gated, hence the secret), `torch.bfloat16`, Hugging
  Face transformers 4.46.3. No training and no fine-tuning. The Hub commit is recorded in `config.json`.
- **Words:** a fixed pool of 114 common nouns (`data.WORDS`), each one token with a leading space in this tokenizer
  (checked on the coordinator with the real tokenizer: 114 of 114). Each graph draws 24 of them at random.
- **Graphs:** 20 random simple connected undirected graphs with 24 nodes, 8 each of degree 2, 4 and 8 (56 edges),
  from Havel-Hakimi followed by 20 double edge swaps per edge; degrees are assigned to node indices at random.
  Seeds: `default_rng([0, g])` for graph g.
- **Sequences,** built as token ids (the id sequence equals what the tokenizer gives for the decoded text):
  - `pairs` (primary): `BOS a_0 b_0 \n a_1 b_1 \n ...` with a_i uniform over the 24 nodes and b_i uniform over
    a_i's neighbours; 1200 pairs (3601 tokens), 24 sequences per graph. At the first word of a pair every node is
    equally frequent as a first word and the preceding token is always `\n`, so neither depends on the node's degree.
    The word's total number of earlier occurrences still does: it is also a second word at a rate proportional to the
    sum of 1/deg over its neighbours, so a degree-8 word has occurred about 1.9 times as often as a degree-2 word
    (2.71 against 1.43 per 24 pairs). The analysis adjusts for this (Controls). At the second word of a pair the
    preceding token is one of the node's neighbours.
  - `walk` (the paper's grid protocol, secondary): `BOS v_0 v_1 ...`, a uniform random walk of 3600 steps, 12
    sequences per graph. Here visit frequency is proportional to degree and the preceding token is a neighbour.
- **Behaviour:** p(next token is a neighbour of the current node), from the softmax over the whole vocabulary, at
  the first word of each pair and at every walk step. Also p(`\n`) after the second word of a pair.
- **Rows:** residual-stream activations at the output of blocks 8, 16, 26 and 31 (0-based; `hidden_states[l + 1]`,
  before the final norm). Block 26 is primary: it is the layer the paper shows for its grid. A *group* is the rows of
  one node, in one role (`pairs_first`, `pairs_second`, `walk`), inside one context window. Windows: [0, 75),
  [75, 150), [150, 300), [300, 600), [600, 1200) pairs, and the same in tokens (x3) for walks.
- **Spectrum of a group:** rows in random order, the first n taken; in float64, K = Xc Xc^T / (n - 1) with
  Xc = X - mean(X); PR = (sum lambda)^2 / sum lambda^2 over K's eigenvalues. PR is capped at n - 1 and grows with
  n, so every node is measured at the same n: n = 32 in every window, and in the last window n = 384
  (`pairs_first`), 96 (`pairs_second`), 256 (`walk`), plus nested n = 32, 64, 128, 256 for a PR-against-n curve. A
  group with fewer rows than n is recorded as missing, never measured at a smaller n. Beside it, unbiased
  estimates of tr C and tr C^2 from disjoint quadruples of rows (`pythia.common.moment_estimators_meanfree`) have no
  cap; they use the same n rows in the last window and all rows of the group in earlier windows (where, for
  `pairs_second` and `walk`, the row count rises with degree; those early-window moment values are descriptive
  only). Total variance and the top-eigenvalue fraction are reported too.
- **Readout directions removed:** at the first word of a pair the model predicts one of deg neighbours, and
  row-to-row changes in that prediction alone can span up to deg - 1 directions. So the last window is measured a
  second time with rows projected onto the orthogonal complement of span{gamma * W_U[i]} for the 24 node tokens
  (W_U the unembedding, gamma the final norm weight): exact for block 31, a logit-lens approximation for block 26.
- **Per-graph statistic:** the OLS slope b_g of ln PR on log2(degree) over the graph's 24 nodes. exp(b) is the
  factor by which PR changes per doubling of degree, and exp(2b) the degree-8 to degree-2 ratio.
- **Across graphs:** the mean of b_g with a 95% percentile bootstrap interval over the 20 graphs (10 000 resamples;
  graphs are the independent unit), and a permutation p-value from shuffling degree labels within each graph
  (10 000 shuffles).

## Inputs

No dataset. The model weights are fetched from the Hugging Face Hub on the worker (about 16 GB); `data` is empty.

## Commands

From the project root on the worker.

1. Checks, pilot and timing (`pilot`):

```bash
set -euo pipefail
E=$PWD/$EXP_DIR            # $EXP_DIR is relative to the project root
cd induction
pip install -q --break-system-packages -r pythia/requirements.txt
export HF_TOKEN=$HF_API_KEY
python3 -m graph.data && python3 -m graph.run && python3 -m graph.analyze
nvidia-smi > $E/nvidia_smi.txt; pip freeze > $E/pip_freeze.txt
python3 -m graph.run --model meta-llama/Llama-3.1-8B --out runs/graph-degree-pr --pilot 2>&1 | tee $E/pilot.log
cp runs/graph-degree-pr/pilot.json $E/
```

The pilot runs the paper's own 4x4 grid (16 walks of 1400 steps) and one heterogeneous graph with 4 sequences per
protocol, and prints behaviour, tokens per second and peak GPU memory. The driver reads `pilot.json` and applies
the fixed rules below before step 2.

2. Main run (`main`), `N` = 20 unless the timing rule lowers it:

```bash
set -euo pipefail
E=$PWD/$EXP_DIR
cd induction
export HF_TOKEN=$HF_API_KEY
python3 -m graph.run --model meta-llama/Llama-3.1-8B --out runs/graph-degree-pr --n_graphs $N 2>&1 | tee $E/run.log
cp runs/graph-degree-pr/config.json $E/
```

3. On the coordinator after `orch finish` (CPU only), from `induction/`: `python3 -m graph.analyze --run
   runs/graph-degree-pr --out experiments/graph-degree-pr`, then `python3 -m graph.plot --run runs/graph-degree-pr
   --summary experiments/graph-degree-pr/summary.json --out figures/fig_graph_degree_pr`. Both exist at the commit
   of this definition and were run end to end on synthetic per-graph files with a planted effect (true dimensions
   12, 18, 24 by degree gave PR 12.0, 17.5, 22.8 and ratio 1.91 at n = 384).

## Expected outputs

- `induction/runs/graph-degree-pr/` (data folder): `pilot.json`, `config.json`, `graph00.npz` .. `graph19.npz`
  (adjacency, words, sequences, log-probabilities over the 24 node tokens, group counts, eigenvalues and moment
  estimates; about 10 MB each), and the primary-layer rows of graphs 0 and 1 as float16
  (`acts_graph0{0,1}_{pairs_first,pairs_second,walk}.npy`, about 1.5 GB in all) so the spectra can be recomputed on
  the coordinator.
- This folder: `pilot.log`, `pilot.json`, `run.log`, `config.json`, `nvidia_smi.txt`, `pip_freeze.txt`; after
  analysis `summary.json`, `tables.md`, figures and `README.md`.

## Controls

- **Sample count.** PR is compared only at equal n; the PR-against-n curve and the uncapped moment estimate show
  whether a difference (or its absence) is an artefact of n.
- **Visit frequency and preceding token.** At `pairs_first` the number of rows per node and the preceding token are
  independent of degree by construction (checked in `graph.data`). `pairs_second` and `walk` are reported
  separately as the arms where the preceding token does depend on degree.
- **Occurrence rate.** How often a word has appeared in the context rises with degree (Method). Within a degree
  class it still varies between nodes, with the degrees of their neighbours, so the analysis fits ln PR = graph
  intercept + b_deg log2(degree) + b_rate log2(occurrences per pair) and reports both coefficients with bootstrap
  intervals over graphs.
- **Prediction variability.** The primary PR includes row-to-row changes in the next-token prediction, whose
  support has deg tokens. The PR with the node tokens' readout directions removed is reported beside it for every
  role and layer; a degree effect that disappears there lives in the prediction, not in the rest of the
  representation.
- **Early context.** In the first window the model cannot know the graph, so the slope there (n = 32) should be
  near zero. A degree effect attributed to in-context structure must be larger in the last window than in the
  first at the same n; this is part of the verdict below. The number of nodes missing at n = 32 is reported per
  window.
- **Token identity.** Words are assigned to nodes at random per graph from a pool of 114.
- **Label permutation.** Shuffling degree labels within each graph gives the null distribution of the mean slope.
- **Behaviour by degree.** Rule-following is reported per degree class and context window, with each node's
  coverage (the fraction of its neighbours already seen after it in the same sequence), so a PR difference can be
  read against how well and how completely each class is being followed.
- **Pipeline against the paper.** The pilot's 4x4 grid must show rule-following that rises with context, as in the
  paper's Fig. 4.

## Success and failure criteria

Primary readout: `pairs_first`, block 26, last window, n = 384. With b the mean slope and R = exp(2b) the
degree-8 to degree-2 PR ratio, and their 95% bootstrap interval over graphs:

- **Supported:** the interval for b is entirely above 0 and R >= 1.10, and both qualifiers hold: (i) the paired
  bootstrap interval over graphs of b(last window) - b(first window), at n = 32 in both, is entirely above 0;
  (ii) the interval of b_deg adjusted for occurrence rate is entirely above 0. If (i) fails the reading is "degree
  effect, not shown to depend on context"; if (ii) fails it is "degree effect, not separable from how often the
  word has occurred".
- **Opposite:** the interval for b is entirely below 0 and R <= 1/1.10.
- **No effect within the margin:** the interval for R lies inside [1/1.10, 1.10] and the interval for b includes 0.
- **Small effect:** the interval for R lies inside [1/1.10, 1.10] and the interval for b excludes 0.
- **Inconclusive:** anything else, or the behavioural precondition fails.

Behavioural precondition: mean p(neighbour) at `pairs_first` in the last window is at least 0.5 in each degree
class separately (the floor for mass spread evenly over the 24 words is deg/24: 0.08, 0.17, 0.33). If a class
fails, the spectra are still reported, but the verdict is "inconclusive" and names the class that isn't followed.

The plug-in PR at n = 384 decides the primary reading. It is compressed toward n (roughly PR / (1 + PR / n)), so a
ratio is understated when PR is large; the uncapped moment estimate and the readout-removed PR are reported beside
it, and the write-up says so if they read differently.

Secondary readouts use the same rule at their own n and are reported as secondary: `pairs_second` (n = 96), `walk`
(n = 256), blocks 8, 16 and 31, the uncapped moment PR, and the slope in each window at n = 32. The run has failed
only if it produces no usable graphs (fewer than 10).

## Time and cost

Tokens: pilot 51 000; main 20 graphs x 36 sequences x 3601 = 2.59 million. Throughput is an estimate, not a
measurement: an 8B model costs about 16 GFLOP per token forward, so 1500 to 2500 tokens/s on an A40 in bfloat16,
which is 17 to 29 minutes for the main run (3 to 6 on an H100). The pilot measures it. Spectra are a few thousand
eigendecompositions of at most 384 x 384 per graph, done on the CPU (about 2 s per graph for 2 layers on the
coordinator's 2 cores in the planted test; the pilot's tokens per second do not include them). Setup: pod start, pip install and the
16 GB model download, about 15 minutes. Expected total 35 to 50 minutes on an A40, about $0.50; the 2-hour cap costs
$1.18 on an A40, $2.18 on an RTX 6000 Ada, $4.38 on an A100 and $8.78 on an H100, all under the $10 budget.

Memory: one process on one GPU. Weights 16 GB; at batch 4 the 33 hidden states take 3.9 GB, the logits 3.7 GB, the
float32 log-softmax of one sequence 1.8 GB, and the stacked rows of 24 sequences at 4 layers 2.8 GB: about 32 GB
peak, under the 48 GB minimum. CPU threads are not a bottleneck.

Timing rule: if the pilot's tokens per second project the main run beyond 55 minutes (below 790 tokens/s), lower
the number of graphs to what fits in 55 minutes, to no fewer than 10.

## If something fails

- Out of memory: rerun the step with `--batch 2`, then `--batch 1`. No other change.
- Download or gating error: check `HF_TOKEN`, retry once; if it still fails, finish the pod and report.
- A step errors: read the log, fix a plain bug on the coordinator, `orch push`, rerun; a change to the method is an
  amendment.
- Time: every finished graph is already on disk as its own file, and a rerun skips finished graphs, so a stop loses
  at most the graph in progress. At 1 h 30 min of pod age the driver finishes the pod with what exists.
- Nothing here needs the user except a change to the budget or the method.

## Fixed rules

- Budget $10 and 2 hours, one pod, one GPU. No second pod without the user.
- The primary readout, its n, the margin (10% for degree 8 against degree 2) and the readings above.
- A group with fewer rows than n is missing; n is never lowered for some nodes only.
- Pilot gates: (1) grid rule-following over the last 200 steps must be at least 0.6 and above its first-100 value,
  else stop: the pipeline doesn't reproduce the paper. (2) If `pairs` rule-following in the last window is below
  0.5 while the grid passes, run the main step anyway and report under the behavioural precondition; do not change
  the sequence format after seeing the pilot.
- The timing rule above, with its floor of 10 graphs, applied to the pilot's tokens per second and applied again
  to the time of the first finished graph of the main run (`graph 1 of N done, T s`: projected total N x T).

## Questions asked before launch

- Scope and cost were proposed to the user on 2026-12-02 (one model, inference only, 20 graphs with degrees 2, 4, 8,
  pairs sampling, PR at equal counts, cap $10 and 2 hours); the user answered "go ahead" and supplied `HF_API_KEY`.
- Changes since that proposal, within the same cap, to be reported with the result: a newline between pairs (without
  it the in-context bigram statistics mix edges with random pairs); 1200 pairs and 24 sequences per graph so each
  node has at least 384 rows in the last window (the proposal said 700 pairs and 16 sequences); the walk protocol
  as the secondary arm in place of a shuffled control, which the early-context window and the label permutation
  cover; bfloat16.

## Review

Reviewed by a general-purpose agent following `agents/experiment-reviewer.md`, given only this file, the code
and the user's fixed decisions. Verdict: needs revision. Every P0 and P1 finding was fixed before launch, and the
same reviewer's re-check of the revised definition and code found nothing open and no new P0 or P1.

- **P0, `$EXP_DIR` used after `cd induction`** (it is relative to the project root, so step 1 would have stopped
  before the pilot). Fixed: `E=$PWD/$EXP_DIR` before the `cd` in both steps.
- **P1, a word's total in-context frequency rises with degree at `pairs_first`** (it is a second word more often).
  Fixed: the Method states it; the analysis fits degree and occurrence rate together and the "Supported" reading
  requires the adjusted degree coefficient to exclude 0.
- **P1, the verdict ignored the early-context half of the hypothesis.** Fixed: "Supported" now requires the slope
  in the last window to exceed the slope in the first (paired interval over graphs, n = 32). I kept the plug-in at
  equal n as the deciding estimator instead of the moment estimate the reviewer suggested, because a moment
  estimate from the first window's 75 rows is very noisy in the log; the moment version is reported beside it.
- **P1, the behavioural precondition was a mean over degree classes.** Fixed: each class must reach 0.5, and the
  even-spread floors are stated.
- **P1, the next-token prediction has a support of deg tokens.** Fixed, and done for every graph instead of the two
  audit graphs: the last window is also measured with the node tokens' readout directions projected out, and the
  criteria say that the primary PR includes prediction variability.
- **P2:** analysis and plot scripts written and run on planted data before launch; "no effect" and "small effect"
  made exclusive; the timing rule is re-applied after the first graph, and the eigendecompositions moved to the
  CPU; nodes missing per window are reported; moment estimates use the same n rows in the last window; the
  plug-in's compression and which estimator decides are stated; the tokenizer round trip is asserted in `run.py`;
  code and definition are committed before launch. Not done: splitting the last window at pair 900 to look for
  drift inside it (rows of every node are spread evenly over the window at `pairs_first`, and coverage by degree
  is reported).

## Amendments

None.

<!-- Each change made during the run, with the time and the reason, recorded and committed before acting on it. -->

## Outcome

**Supported.** Write-up: [README.md](README.md).

- Pilot gates: grid rule-following 0.92 over the last 200 steps (0.46 over the first 100), passed; pairs
  rule-following 0.98 in the last window, passed; 10 774 tokens/s, so all 20 graphs ran (first graph 21 s, all 20
  in 401 s).
- Behavioural precondition: 0.993, 0.984, 0.964 for degree 2, 4, 8; met.
- Primary readout (first word of a pair, block 26, last window, n = 384): ratio 8/2 = 1.32 [1.26, 1.39], slope
  interval above 0, 20 of 20 graphs; above the 10% margin.
- Qualifier (i), context: slope in the last window minus the first at n = 32, +0.044 [0.011, 0.074]; met, weakly
  (the moment version doesn't exclude 0).
- Qualifier (ii), occurrence rate: adjusted degree coefficient +0.197 [0.120, 0.276]; met.
- Cost and time: one A100 80 GB at $2.19/h, about 11 minutes from launch to deletion, about $0.42 (estimate) against
  $10 and 2 hours. No amendments.
