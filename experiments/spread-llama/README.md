# In Llama-3.1-8B a source-token swap reaches the query by a key-dependent route from the third layer on

Yes. In the final weights of Llama-3.1-8B, swapping the source token moves the activations at the final query much
more when the key before the source matches the query than when the keys are swapped. The difference appears at
the output of decoder layer 2 (hidden state 3) and stays at every later layer. After layer 2, the key-dependent
response Q at the query is 0.0134 [0.0129, 0.0138] (random filler) and 0.0198 [0.0188, 0.0209] (natural filler),
in units of the swap's squared size at the embedding. That is 74 and 94 times Q at the position before the query,
which carries only leakage from the source, and 110 and 61 times the null Qnull. One layer earlier Q is at the
level of both baselines. By the final norm Q is 91.5 [85.9, 97.2] and 561 [548, 574]. This is one model at one
checkpoint, so there is no time axis; the only baselines are the two nulls.

## What was measured

The measurement is the same as stage A's (`experiments/spread-70m/README.md`, "What was measured"), on Llama's own
prompt manifest (`experiments/llama-demos/manifest/`). There are two primary cells, random and natural filler,
decoy first, query at position 128, source 32 tokens before it, 2048 families each. A family is six prompts: match
`… D E … A S … A`, control `… A E … D S … A` and norepeat `… G E … D S … A`, each with S = B and S = C. With
δ_g = h(g-C) − h(g-B) at a hidden state and position, and N = E‖e_C − e_B‖²,

$$D_g = \frac{\mathbb{E}\lVert\delta_g\rVert^2}{N}, \qquad
Q = \frac{\mathbb{E}\lVert\delta_m - \delta_c\rVert^2}{16N}, \qquad
Q_\text{null} = \frac{\mathbb{E}\lVert\delta_c - \delta_n\rVert^2}{16N},$$

at all 33 hidden states that HF returns and at every position. Hidden state 0 is the token embedding, hidden state
l (l = 1..31) is the output of decoder layer l − 1, and hidden state 32 is the final RMSNorm of layer 31's output.
The model ran in bfloat16 with one family per batch, so the B and C prompts of a pair, and all six prompts of a
family, always shared a batch; in bfloat16 a prompt's activations depend on its batch. Intervals are 95%
delete-one-block jackknife intervals over 32 blocks of 64 families.

## Q at the query, layer by layer

![Q and Qnull at the query](figures/fig_llama_query.png)

*Fig 1.* At the query, by hidden state: Q (solid ink), Q at q − 1 (dashed), and Qnull (grey). Top row divides by N;
bottom row divides by V_m + V_c, twice the position-centred variance, which removes the growth of the residual norm
with depth. Bands are 95% jackknife intervals.

| hidden state | random: Q | random: Q/Q(q−1) | random: Qnull | natural: Q | natural: Q/Q(q−1) | natural: Qnull |
|---|---|---|---|---|---|---|
| 2 (after layer 1) | 4.0e-5 [3.7e-5, 4.2e-5] | 1.09 [1.00, 1.19] | 3.3e-5 | 5.0e-5 [4.5e-5, 5.4e-5] | 1.56 [1.41, 1.71] | 3.7e-5 |
| 3 (after layer 2) | 0.0134 [0.0129, 0.0138] | 74 [67, 80] | 1.2e-4 | 0.0198 [0.0188, 0.0209] | 94 [72, 116] | 3.2e-4 |
| 4 (after layer 3) | 0.0221 [0.0214, 0.0228] | 39 [35, 43] | 3.4e-4 | 0.0381 [0.0360, 0.0402] | 49 [42, 56] | 1.3e-3 |
| 8 | 0.116 [0.112, 0.120] | 30 [27, 32] | 4.2e-3 | 0.331 [0.318, 0.343] | 40 [36, 44] | 0.045 |
| 16 | 0.772 [0.742, 0.801] | 52 [45, 59] | 0.019 | 2.52 [2.45, 2.58] | 40 [32, 48] | 0.61 |
| 24 | 4.29 [4.13, 4.46] | 105 [94, 116] | 0.056 | 12.5 [12.2, 12.8] | 35 [26, 43] | 2.40 |
| 31 (after layer 30) | 22.4 [21.4, 23.4] | 112 [102, 122] | 0.26 | 66.3 [64.7, 68.0] | 28 [25, 31] | 10.1 |
| 32 (final norm) | 91.5 [85.9, 97.2] | 92 [82, 103] | 1.12 | 561 [548, 574] | 27 [24, 30] | 87.1 |

(F = 2048 per cell. Every hidden state is in `summary/summary.npz`: keys `<cell>/ser_N`, `ser_V`, `diff_N`,
`diff_V`, `ratio_N`.)

Q − Qnull at the query has a jackknife interval above 0 at every hidden state from 2 on in both cells. At hidden
state 2 the excess is small, 6.7e-6 [3.9e-6, 9.6e-6] (random) and 1.3e-5 [8.5e-6, 1.7e-5] (natural), and that is
the size of the bfloat16 rounding floor, described below. The step that matters is from hidden state 2 to 3: Q at
the query grows about 340 times (random) and 400 times (natural), while Q at q − 1 grows 5 to 7 times. Layer 2 is
the first layer whose output carries a key-dependent copy of the source to the query. Under the V normalisation
(bottom row of fig 1), Q stays between 1.3e-3 and 1.9e-2 from hidden state 3 to 32. Q(q − 1) stays 27 to 140 times
lower. Qnull stays 23 to 110 times lower on random filler but only 3.2 to 61 times lower on natural filler, where it
climbs through the middle layers. Later layers add to the response, but most of its relative
size is set by layer 2.

D tells the same story without the contrast. At the query after layer 2 (hidden state 3), D_m is 18 times D_c on
natural filler (0.34 against 0.019) and 38 times on random filler (0.22 against 0.0058). At the final norm D_m is
1.09e4 and D_c 1.12e3 on natural filler. On random filler, D_m is 26 times
D_c at the final norm (1.72e3 against 65).

The logit index I, Δ_match − Δ_control from the logits, is 18.6 [18.3, 18.8] logits on natural filler and
8.45 [8.26, 8.64] on random filler.

## What the baselines do and don't control for

As in stage A, Qnull (control against norepeat) shares the key D before the source in both prompts, so it has none
of the key-by-value mixing at the source that Q contains. Q at q − 1 does contain that mixing: the position before
the query holds the same filler token in match and control, so Q there is only what the source passes to every
later position. At the query, Q exceeds Q(q − 1) by 27 to 140 times at every hidden state from 3 on, in both
cells (26.5 to 139). The leakage is real and grows with depth (fig 2), but it doesn't account for Q at the
query. What Q(q − 1)
can't remove is anything specific to the query token, which is the repeated key A in both match and control. So
Q(q)/Q(q − 1) measures key dependence that reaches the position holding the repeated token. That is the induction
route plus any other query-specific reading of the mixed source.

On natural filler Qnull sits above Q(q − 1) from hidden state 4 on. On random filler the two are close at every
layer. So natural text adds a key-independent difference between control and norepeat that random filler doesn't.

## How the swap spreads

![Spread maps](figures/fig_llama_maps.png)

*Fig 2.* Position × hidden-state maps of D_m, D_c and Q, d = 32, both fillers, log colour; white is exactly 0
(every position before the source, and the embedding except at the source).

The swap spreads from the source to every later position in both match and control, and the spread grows with
depth. Q over the filler between s and q is the leakage. The query column separates from the filler at hidden
state 3 in D_m and in Q but not in D_c, the same signature as the copy column in pythia-70m from step 1000 on.

## Precision

The main run is bfloat16. The first 32 families of each cell were rerun in float32 and, as a matched comparison,
again in bfloat16 with the same one-family batches. That bfloat16 rerun reproduces the main run's first 32
families exactly (identical logits and I_act), so the comparison isolates precision. Over hidden states 1-32 at
the query, the median relative difference between float32 and bfloat16 is 0.73% (natural) and 0.69% (random) for
Q, 0.6% and 0.5% for D_m, and 0.8% (natural) and 30% (random) for Qnull. I differs by 0.007 and 0.005 logits
(19.520 against 19.513; 8.334 against 8.339).

The large Qnull difference on random filler comes from a rounding floor. bfloat16 adds about 5e-6 (in units of N)
of noise to every squared-norm average; at hidden state 1 float32 gives Q around 1e-8 where bfloat16 gives 6e-6.
On random filler Qnull is small at every layer (1e-4 to 1.1 from hidden state 3 on), so the floor inflates it by
12-38% from hidden state 8 on (at the final norm 0.99 in bfloat16 against 0.73 in float32). Q is 23 to 110 times
larger and moves by under 1%. The pre-set rule was to report both precisions if the median moved by more than 10%, which Qnull on
random filler does. The bias raises Qnull, so it makes Q − Qnull smaller. The float32 values for the 32 families
are in `summary/precision.json`. Below hidden state 3, where Q and Qnull are both near 1e-5, neither precision
separates them, and the hidden-state-2 excess above is not read as a result.

## Checks

On all three runs (bfloat16 2 × 2048, bfloat16 2 × 32, float32 2 × 32), with the tolerances fixed in
`spread/checks.py`:

1. δ_g = 0 exactly before the source, at every hidden state, on the bfloat16 activations as run.
2. At the embedding, the sums of ‖δ_g‖² at the source agree across g = m, c, n and are 0 elsewhere; Q and Qnull
   there are exactly 0.
3. (δ_m − δ_c)·(u_C − u_B) at the final norm and the query equals I from the logits. The largest error is 0.006 of
   the tolerance.

The unembedding of the first family's final hidden state also matches the model's own logits: 0.060 against a
tolerance of 0.29 in bfloat16, and 5e-5 against 1e-3 in float32. The direct recomputation (check 4) and the old-run
reproduction (check 5) were stage-A checks of the same accumulation code and were not repeated here.

## Limits

- One model, final weights only: the measurement gives no onset and says nothing about training.
- d = 32 only; the distance dependence measured in pythia-70m was not measured here.
- Q at q − 1 estimates the leakage at the query from the adjacent position. Like Qnull, it can't separate the
  induction route from other query-specific uses of the mixed source.
- Q and D are averages of squared norms: they show how much the swap moves the activations and that this depends on
  the key, not which direction it moves them in or how the model uses it downstream.

## Cost and files

One A40, 18:27-18:46 UTC on 2026-12-06: $0.17 (orch estimate; the billed figure was not yet available), against a
$3 cap. The main run took 770 s (two cells of 2048 families at 376 s each), and the precision runs 18 s (bfloat16)
and 55 s (float32).

- Code: `induction/spread/llama.py` (runner and summary), `spread/checks.py`, `spread/plot.py --llama`; definition:
  [EXPERIMENT.md](EXPERIMENT.md).
- Summary: `summary/summary.npz`, `summary/precision.json`. Raw per-block sums: `induction/runs/spread-llama/`
  (`bf16`, `bf16_n32`, `fp32_n32`; not committed).
- Figures from `induction/`: `python -m spread.plot --llama --summary experiments/spread-llama/summary --out
  experiments/spread-llama/figures --model Llama-3.1-8B`.
