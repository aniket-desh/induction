# A source-token swap reaches the query by a key-dependent route in pythia-70m from step 1000

Yes. Swap the token at the source position (B to C) and look at how far the activations at the final query move.
At step 1000 that movement depends on whether the key before the source matches the query, and the difference is
large. In the two primary cells (8192 families, source 32 tokens back), the key-dependent response Q at the query
after layer 3 is 2.28 [2.22, 2.33] (random filler) and 2.56 [2.52, 2.61] (natural filler) in units of the swap's
squared size at the embedding. At step 0 it is 1.1e-7, and the null Qnull at the same site and step is 0.003-0.004.
The same holds at every site from layer 3 on, in all 14 distance cells (d = 2 to 120), so the pre-registered gate
for stages B and C passes on every criterion.

The main caveat is the baseline. Q is a mean of squared norms, so it is positive with no induction at all. Part of
it is leakage: the source token mixes with the key before it (A in match, D in control), and that mixture spreads to
every later position. Qnull doesn't contain that leakage, so Q at the position just before the query is the fairer
baseline. Against it, Q at the query is 257 [219, 294] times larger (random) and 474 [407, 541] times larger
(natural) at step 1000, after layer 3. At step 512 the ratio is only about 5, I is 0.02 logits, and the activations
do not move before the logits.

## What was measured

The prompts are the project's matched families (`results/pythia/manifest/`, unchanged). Each family has six
prompts: match `… D E … A S … A`, control `… A E … D S … A` and norepeat `… G E … D S … A`, each with S = B and
S = C. The query is at q = 128 and the source at s = q − d. In match the key before the source equals the query
token; in control the same two keys are swapped, so both conditions have the same tokens at the same positions.
At site l and position r, per family,

$$\delta_g(r) = h_r(g\text{-}C) - h_r(g\text{-}B), \qquad g \in \{m, c, n\},$$

the movement caused by the swap alone. Three quantities follow, each averaged over families and divided by
$N = \mathbb{E}\lVert e_C - e_B\rVert^2$, the swap's squared size at the embedding:

$$D_g = \frac{\mathbb{E}\lVert\delta_g\rVert^2}{N}, \qquad
Q = \frac{\mathbb{E}\lVert\delta_m - \delta_c\rVert^2}{16N}, \qquad
Q_\text{null} = \frac{\mathbb{E}\lVert\delta_c - \delta_n\rVert^2}{16N}.$$

D measures how far the swap spreads. Q measures how differently it moves the activations when the key matches and
when it doesn't. Neither assumes that the copied information keeps the source's direction. The earlier
dot-product alignment did assume that, and it stayed below 0.1 while a decoder read the source token from the query
at 95% (`experiments/patch70m-main/README.md`). The second normalisation divides by twice the position-centred
variance of h instead of N (D/2V_g, Q/(V_m + V_c)). It gives the same picture in every panel of fig 4, so the
numbers below use N.

Coverage: all 154 released checkpoints of `EleutherAI/pythia-70m`; every site (embedding, after each of the six
layers, final LayerNorm) and every position; the seven decoy-first distance cells of each filler (1024 families
each) and the two d = 32 primary cells (8192 families). Intervals are 95% delete-one-block jackknife intervals over
32 blocks of families. The blocks are paired across steps and conditions, so differences such as Q(1000) − Q(0) are
jackknifed directly. I is the logit index, Δ_match − Δ_control with Δ = m(C prompt) − m(B prompt) and
m = logit_C − logit_B.

## The gate at step 1000

| cell (F = 8192) | site | Q at the query | Q − Q(step 0) | Q − Qnull |
|---|---|---|---|---|
| random filler | after layer 3 | 2.28 [2.22, 2.33] | 2.28 [2.22, 2.33] | 2.27 [2.22, 2.32] |
| random filler | after layer 4 | 4.57 [4.47, 4.67] | 4.57 [4.47, 4.67] | 4.56 [4.47, 4.66] |
| random filler | after layer 5 | 8.19 [8.01, 8.36] | 8.19 [8.01, 8.36] | 8.17 [8.00, 8.35] |
| random filler | final LayerNorm | 26.7 [26.2, 27.2] | 26.7 [26.2, 27.2] | 26.7 [26.2, 27.2] |
| natural filler | after layer 3 | 2.56 [2.52, 2.61] | 2.56 [2.52, 2.61] | 2.56 [2.52, 2.60] |
| natural filler | after layer 4 | 5.37 [5.29, 5.46] | 5.37 [5.29, 5.46] | 5.36 [5.28, 5.45] |
| natural filler | after layer 5 | 9.51 [9.35, 9.66] | 9.51 [9.35, 9.66] | 9.48 [9.33, 9.63] |
| natural filler | final LayerNorm | 27.2 [26.9, 27.5] | 27.2 [26.9, 27.5] | 27.1 [26.8, 27.5] |

Q at step 0 is 1.1e-7 after layer 3 and 7e-7 at the final LayerNorm, so subtracting it changes nothing visible. All
seven distance cells of each filler pass at all four sites (`summary/gate.json`, `summary/tables.md`). The smallest
lower bound of Q − Qnull at the best site is 18.1 (natural, d = 120). Every exact check passed (below). Gate: passed,
so stages B and C run.

![Onset, random filler](figures/fig1_onset_random.png)

*Fig 1 (random filler; `fig1_onset_natural` is the same for natural filler).* Left: Q at the query by site and
checkpoint for each distance (1024 families each), with I underneath on the same time axis. The grey band is steps
512-1000; no checkpoint was released between them. Right: the d = 32 primary cell at the four gate sites. Solid ink
is Q at the query, dashed is Q at q − 1, dotted is the mean of Q over the filler between s and q, grey is Qnull.
The thin dotted line marks Q at the query at step 0.

The heatmaps all show the same structure. At every distance, Q at the query after layer 3 jumps between steps 512
and 1000, in the same interval as I. The jump is a factor of 92 at d = 2 and 8906 at d = 120 (random filler; 108 to
3578 on natural filler); it is larger at long distances because less leakage reaches the query there before the
copy. Below layer 3, Q at the query stays near the leakage level. The line panels show the run-up. Between steps 64
and 512, Q at q, Q at q − 1 and the filler mean all rise by 3.7 to 4.8 orders of magnitude after layer 3, while Qnull
rises by only 2.0 (random) and 2.6 (natural). Training builds the attention that carries the leakage before it
builds the copy, and Qnull, which lacks the leakage, falls behind.

## What each baseline controls for

Each baseline removes something different, and only one removes the leakage.

- **Step 0** (same families, random weights) removes whatever positive value Q has because it is a mean of squared
  norms. It controls for nothing learned.
- **Qnull** compares control with norepeat. Neither retrieves S, so Qnull measures how differently the swap travels
  when a prompt's context differs but retrieval is absent in both. The two prompts share the key D before the
  source, though, so δ_c = δ_n at the source. Qnull therefore has none of the key-by-value mixing at the source,
  which Q (match against control, keys A against D) does contain. Against Qnull, Q gets credit for that mixing.
- **Q at q − 1, and the filler mean over (s, q).** Those positions hold the same tokens in match and control, so Q
  there is only the leakage inherited from the source. q − 1 is the same distance from the source as the query, so
  it is the closer estimate of the leakage arriving at the query. The filler mean includes positions right after s,
  where the leakage is stronger. What this baseline doesn't remove is anything special about the query token: the
  query is A, which occurs earlier in both match and control, while q − 1 is filler. Q(q)/Q(q − 1) therefore
  measures key dependence that reaches the position holding the repeated token. That is the induction signal plus
  any query-specific way of reading the leakage.

| cell | step | I (logits) | Q(q)/Q(q−1) after layer 3 | Q(q)/filler mean after layer 3 | Q(q)/Q(q−1) at final LN |
|---|---|---|---|---|---|
| random | 256 | 3.3e-5 [1.1e-5, 5.5e-5] | 0.70 [0.52, 0.87] | 0.0074 [0.0066, 0.0081] | 0.87 [0.78, 0.97] |
| random | 512 | 0.020 [0.018, 0.022] | 5.3 [4.4, 6.1] | 0.26 [0.21, 0.31] | 5.1 [4.1, 6.0] |
| random | 1000 | 12.7 [12.5, 12.9] | 257 [219, 294] | 108 [104, 112] | 159 [138, 180] |
| random | 143000 | 9.70 [9.58, 9.83] | 81 [73, 90] | 14.9 [13.6, 16.2] | 54 [51, 57] |
| natural | 256 | 4e-6 [−1.7e-5, 2.5e-5] | 0.90 [0.72, 1.09] | 0.012 [0.009, 0.014] | 1.24 [1.07, 1.42] |
| natural | 512 | 0.024 [0.022, 0.026] | 5.4 [4.3, 6.5] | 0.46 [0.37, 0.54] | 6.3 [5.0, 7.6] |
| natural | 1000 | 13.0 [12.9, 13.1] | 474 [407, 541] | 154 [150, 159] | 317 [273, 361] |
| natural | 143000 | 17.9 [17.7, 18.1] | 434 [372, 495] | 134 [130, 137] | 136 [129, 143] |

(d = 32 primary cells, 8192 families. Every cell, step and site is in `summary/summary.npz`, keys `ratio_N` and
`ratio_V`.)

At every checkpoint from step 1000 on, Q at the query exceeds the leakage at q − 1 by a factor of 51 to 1115 at
every gate site in both primary cells, so the large Q in the gate table is not inherited leakage.

At step 512 the comparison is weaker. Q at the query is 5.3 [4.4, 6.1] (random) and 5.4 [4.3, 6.5] (natural) times
Q at q − 1, but below the filler mean (0.26 and 0.46 of it). So there is a small key-dependent excess at the query
over the adjacent position, but Q at the query is still smaller than the leakage near the source. I is also nonzero
at step 512: 0.020 [0.018, 0.022] and 0.024 [0.022, 0.026] logits. On random filler I's interval already excludes 0
at step 256, where Q(q)/Q(q − 1) after layer 3 is 0.70 [0.52, 0.87], below 1. The activations therefore don't show
the key-dependent response earlier than the logits do. Both first show it at step 512, and on random filler the
logits show it one checkpoint earlier. The ratio at the final LayerNorm at step 256 on natural filler, 1.24
[1.07, 1.42], is the only case below step 512 whose interval excludes 1. Its I interval there includes 0, and
after layer 3 at the same step the ratio is 0.90 [0.72, 1.09]. I don't read anything into it.

## How the swap spreads

![Spread maps, natural filler](figures/fig2_maps_natural.png)

*Fig 2 (natural filler, d = 32, 8192 families; `fig2_maps_random` for random filler).* Position × site maps of D_m,
D_c and Q at steps 0, 512, 1000, 4000 and 143000, log colour. White is exactly 0: every position before the source,
and the embedding everywhere except the source.

At step 0 the swap already reaches every later position, at a level that rises slowly with depth. The match and
control maps look identical, and Q after the source is between 1.5e-9 and 1.8e-6 at every site after the embedding.
By step 512 the spread over the filler after layer 3 is about 40 times larger (D_m averaged over the filler, 0.04 at
step 0 and 1.5-1.6 at step 512) and still looks the same in both conditions. At step 1000 the query column lights up after layer 3 in
D_m and in Q but not in D_c. That column is the copy. It stays through step 143000, while the leakage over the
filler grows with training. Q is also large at the source itself from layer 0 on. That isn't induction: the first
layer combines the value S with the key before it, which is A in match and D in control.

![Distance](figures/fig3_lag_random.png)

*Fig 3 (random filler, 1024 families per d; `fig3_lag_natural` for natural filler).* D at the query against d for
match (blue), control (orange) and norepeat (grey), per site, at steps 512, 1000 and 143000.

Without retrieval, how far the swap reaches the query falls steeply with distance. Under control after layer 3 at
step 1000, D falls from 15.2 [14.6, 15.8] at d = 2 to 0.13 [0.10, 0.16] at d = 120 on random filler, a factor of
about 120, and norepeat tracks it. Under match it barely depends on distance: 53.9 [51.9, 56.0] at d = 2 and 26.2
[24.9, 27.5] at d = 120. Natural filler gives the same pattern (59.3 to 27.1 under match, 15.7 to 0.11 under
control). At step 143000 the match curve slopes more on random filler (102 to 14.6) and stays flatter on natural
filler (68.5 to 43.9), and both stay far above control. At step 512 match sits slightly above control at every
distance after layer 3 (D_m − D_c = 0.62 [0.50, 0.75] at d = 2 and 0.005 [0.003, 0.007] at d = 120, random filler),
the same small excess seen against q − 1.

## Which layer adds the response

![Jump layer](figures/fig5_jump.png)

*Fig 5.* The layer whose output adds most to Q at the query, Q(after layer l) − Q(after layer l − 1), at every
checkpoint, d = 32 primary cells. Filled markers use the V normalisation and open markers use N. Marker size is the
number of the 32 delete-one-block replicates that give the same layer.

Under the V normalisation the jump layer is layer 3 from step 128 (random filler) and step 256 (natural filler, 21
of 32 replicates) on, with all 32 replicates agreeing at steps 512 and 1000 in both cells. Before that it moves
around (layer 5 at steps 0-8, layer 3 at step 16, layer 1 at steps 32-64), where Q is at the 1e-7 level. Layer 3 is where patch70m-main found the copying heads. On natural filler it stays at
layer 3 at all 143 checkpoints from step 1000 on. On random filler it moves late in training: of the 143 checkpoints
from step 1000 on, 40 give layer 3, 36 give layer 4 and 67 give layer 5, and at step 143000 it is layer 4 (32 of 32
replicates). patch70m-main's value patch at step 143000 still runs through layer-3 heads, so on random filler late
in training the jump layer doesn't track the copying layer. Later layers add more to an existing difference than
layer 3 creates. This matters for stage C, whose prediction is stated in terms of this readout. Under the N
normalisation the jump layer is layer 5 at almost every checkpoint, because increments grow with the residual norm
through depth. That is why stage C fixes V.

![Normalisations](figures/fig4_norm.png)

*Fig 4.* The d = 32 lines of fig 1 under both normalisations. The V normalisation removes the growth of the residual
norm through depth and training, which the N normalisation keeps. Neither changes the order of the curves or where
the jump happens. After layer 3 at step 1000, Q/(V_m + V_c) is 0.0091 [0.0089, 0.0093] (random) and 0.0090 [0.0089,
0.0092] (natural); its ratio to q − 1 is 226 [193, 259] and 456 [391, 521].

## Checks

All five exact checks passed. The tolerances were fixed in `spread/checks.py` before the run.

1. δ_g = 0 exactly at every position before the source, at every site (all 16 cells, every checked step).
2. At the embedding, the sums of ‖δ_g‖² at the source agree across g = m, c, n, are exactly 0 elsewhere, and
   Q = Qnull = 0 to within 1e-12 of N. The analysis shows Q there at 1.7e-17, which is float64 rounding.
3. (δ_m − δ_c)·(u_C − u_B) at the final LayerNorm and the query equals each family's I from the logits. The largest
   error is 0.038 of the tolerance, 1e-4 × (1 + max |logit|).
4. On a 16-family batch, D, Q, Qnull and V recomputed directly in float64 from the cached activations match the
   accumulated sums to within 1.4e-11 relative, for the full sample and every delete-one-block replicate.
5. E‖δ_g‖² on the primary cells reproduces the old P6 run's `dnorm` (patch70m-main, H100) at steps 0, 1000 and
   143000 to within 6e-8 relative, with zeros in the same places.

Checks 1-4 ran on the coordinator's CPU at steps 0 and 1000 before any GPU spend (`checks_cpu.json`, 32 primary and
8 distance families per cell). All five then ran at full counts on the A40 at steps 0, 1000 and 143000
(`checks_worker.json`) and on the H100 at step 1000 (`checks_worker_h100.json`).

The run was split across two GPUs (amendment 1). Steps computed on both agree: step 1000, 512 and 4000 match across
the A40 and the H100 to within 1.1e-10 relative in D, Q, Qnull and V, with identical I (`compare_a40_h100_*.json`).

## Limits

- One model, one seed, one prompt design. The distance cells use the first 1024 families of each manifest cell; the
  d = 32 distance cell is the first 1024 families of the primary cell.
- No checkpoint was released between steps 512 and 1000, so the onset is placed in that interval and nothing finer.
- Q at q − 1 estimates the inherited leakage at the query but is not the same position. It can't separate the
  induction route from other query-specific ways of reading the mixed source representation. A causal
  intervention can (patch70m-main's value patches do).
- Q and D are averages of squared norms. They say how much the swap moves the activations and whether that depends
  on the key, not which direction it moves them in or whether the model uses it.

## Cost and files

Pod spend $6.06 (orch estimate) against a $10 cap: an A40 ($1.31; 65 checkpoints plus the timing step) and an H100
($4.75; 89 checkpoints plus the step-1000 checks), 16:07-18:20 UTC on 2026-12-06. Project total about $1,712.

- Code: `induction/spread/` (`run.py`, `checks.py`, `analyze.py`, `plot.py`); definition and amendment:
  [EXPERIMENT.md](EXPERIMENT.md).
- Summary: `summary/summary.npz` (19 MB; series at q, s, q − 1 and the filler mean for every cell, step and site,
  both normalisations, the ratios, jump layers, and position × site maps of the primary cells at eight steps),
  `summary/gate.json`, `summary/tables.md`.
- Raw per-step sums: `induction/runs/spread-70m/step<N>/` (154 steps, 3.0 GB, not committed).
- Regenerate the figures from `induction/`:
  `python -m spread.plot --summary experiments/spread-70m/summary --out experiments/spread-70m/figures`.
