# In pythia-160m the key-dependent response at the query starts at layer 4 and its largest step moves to layer 5

The prediction is supported by the rule fixed in advance, with a qualification late in training. In pythia-160m,
the layer whose output adds most to the key-dependent response Q at the query is layer 4 at step 1000 and layer 5
at step 143000. That holds in both primary cells (8192 families each), with all 32 delete-one-block replicates
agreeing. It matches the move of the value pathway from layer 4 to layer 5 found by patching in
`experiments/pythia-scaling`. On random filler the readout stays at layer 4 until step 8000 and is layer 5 at every
checkpoint from 9000 on. On natural filler it stays at layer 4 until step 18000. From then on it moves among layers
5, 8 and 10, and it is layer 8 at 78 of the 143 checkpoints from step 1000 on. It is back at 5 at the last
checkpoint. So the end-of-training reading on natural filler depends on which checkpoint is called the end.

Below layer 4 nothing key-dependent reaches the query. After layer 3 at step 1000, Q at the query is 2.1e-5 (both
fillers), at the level of the leakage at the position before it. After layer 4 it is 1.84 [1.80, 1.87] (random) and
2.20 [2.16, 2.23] (natural), 273 and 525 times the leakage.

## What was measured

The measurement is stage A's (`experiments/spread-70m/README.md`) on `EleutherAI/pythia-160m`: 12 layers and 14
sites, every position, all 154 released checkpoints, the seven decoy-first distance cells of each filler at 1024
families, and the two d = 32 primary cells at 8192 families. Q = E‖δ_m − δ_c‖²/(16N), where δ_g is the movement a
source swap causes in condition g and N is the swap's squared size at the embedding. Q at q − 1 is the leakage
baseline, and Qnull compares control with norepeat. Intervals are 95% delete-one-block jackknife intervals over 32
blocks of families.

The jump layer, fixed in the definition before this run, is the layer l with the largest increment
Q(after layer l) − Q(after layer l − 1) at the query. It uses the V normalisation (Q divided by V_m + V_c at each
site), because under N the increments grow with the residual norm through depth.

## The jump layer over training

![Jump layer](figures/fig5_jump.png)

*Fig 1.* The jump layer of Q at the query at every checkpoint, d = 32 primary cells. Filled markers use the V
normalisation (the pre-registered readout) and open markers use N. Marker size is the number of the 32
delete-one-block replicates that give the same layer.

| cell (F = 8192) | step 1000 | step 143000 | from step 1000 on |
|---|---|---|---|
| random filler | layer 4 (32/32) | layer 5 (32/32) | layer 4 through step 8000 (8 checkpoints), layer 5 from 9000 (135) |
| natural filler | layer 4 (32/32) | layer 5 (32/32) | layer 4 through 18000 (18), then 5 (43), 8 (78) and 10 (4) |

The criterion asked for layer 4 at step 1000 and layer 5 at step 143000 in both cells, each with at least 30 of 32
replicates agreeing. That holds, so the prediction is **supported**.

Before step 1000 the readout settles at layer 4 by step 512 in both cells (32/32), and at step 256 on natural
filler. On random filler at step 256 it gives layer 5, but there Q at the query is still at the 1e-6 level, as are
both baselines.

On natural filler the late readout is less stable than on random filler. The smallest replicate agreement from step
1000 on is 20 of 32. From step 29000 to 104000, and again at 106000 and 111000, the largest increment comes from
layer 8. At step 143000 the increments
of layers 4, 5 and 6 under V are 0.0041, 0.0061 and 0.0010, and layer 8's is 0.0050. So layer 5 wins narrowly over
layer 8, by 32 of 32 replicates but not by much. Stage A showed the same kind of drift in pythia-70m: on random
filler the readout moved from the copying layer (3) to layers 4-5 late in training, while patch70m-main's value
patch still ran through layer 3. Late in training the jump layer can follow layers that amplify an existing
difference rather than the one that creates it. The 160m result at step 143000 should be read with that in mind,
in both directions.

## Q at the query, layer by layer

![Onset, random filler](figures/fig1_onset_random.png)

*Fig 2 (random filler; `fig1_onset_natural` for natural filler).* Left: Q at the query by site and checkpoint for
each distance (1024 families), with I underneath. Right: the d = 32 primary cell after layers 3-6. Solid ink is Q
at the query, dashed is Q at q − 1, dotted is the filler mean, grey is Qnull. The thin dotted line is Q at the query
at step 0.

| cell | step | I (logits) | after layer 3: Q, Q/Q(q−1) | after layer 4: Q, Q/Q(q−1) | after layer 5: Q, Q/Q(q−1) |
|---|---|---|---|---|---|
| random | 512 | 0.054 [0.051, 0.058] | 2.6e-6, 0.72 [0.52, 0.92] | 0.0025 [0.0021, 0.0029], 8.7 [7.2, 10.2] | 0.0047, 7.6 [6.5, 8.6] |
| random | 1000 | 12.9 [12.8, 13.1] | 2.1e-5, 1.6 [1.1, 2.0] | 1.84 [1.80, 1.87], 273 [230, 316] | 3.19 [3.13, 3.26], 235 [203, 266] |
| random | 143000 | 11.6 [11.0, 12.1] | 3.7e-4, 1.5 [1.3, 1.8] | 0.625 [0.612, 0.638], 371 [301, 441] | 2.56 [2.53, 2.60], 188 [169, 206] |
| natural | 512 | 0.054 [0.050, 0.058] | 6.3e-6, 0.74 [0.57, 0.90] | 0.0030 [0.0027, 0.0034], 8.9 [7.4, 10.4] | 0.0054, 8.5 [7.1, 9.9] |
| natural | 1000 | 13.2 [13.0, 13.4] | 2.2e-5, 0.75 [0.67, 0.84] | 2.20 [2.16, 2.23], 525 [446, 605] | 3.89 [3.82, 3.95], 379 [333, 425] |
| natural | 143000 | 22.0 [21.3, 22.7] | 1.1e-3, 3.3 [2.9, 3.7] | 1.04 [1.03, 1.06], 733 [642, 824] | 3.05 [2.99, 3.10], 495 [438, 551] |

(d = 32 primary cells, 8192 families; every cell, step and site is in `summary/summary.npz`.)

The table shows the move directly. Q at the query after layer 4 is largest near the onset and falls by step 143000
(1.84 to 0.63 on random filler, 2.20 to 1.04 on natural). After layer 5 it stays near 3 at both steps. So late in
training layer 4 contributes less, and layer 5 adds more on top of it.

The stage-A test, applied here only descriptively, passes in every cell. At step 1000, Q at the query exceeds both
its step-0 value and Qnull, with intervals excluding 0, at every site from layer 4 on in both primary cells and all
14 distance cells; the smallest lower bound of Q − Qnull after layer 4 is 1.38. `gate.json` also marks layer 3 as
passing in the two primary cells (and in 11 of the 14 distance cells), because its Q − Qnull interval sits just
above 0 there (lower bounds 1.4e-5 and 5.4e-6). Its size relative to the leakage (ratio 0.75 to 1.6) says nothing
key-dependent reaches the query at layer 3. On the timing, Q(q)/Q(q − 1) after layer 4 first exceeds 1
meaningfully at step 512 (8.7 and 8.9), the same checkpoint at which I first does (0.054 on both fillers). As in
70m, the activations don't move before the logits.

## How this compares with pythia-70m

| | pythia-70m (stage A) | pythia-160m |
|---|---|---|
| first layer whose output carries the key-dependent response to the query | 3 | 4 |
| Q after that layer, step 1000 (random / natural) | 2.28 / 2.56 | 1.84 / 2.20 |
| Q(q)/Q(q−1) after that layer, step 1000 | 257 / 474 | 273 / 525 |
| Q(q)/Q(q−1) after that layer, step 512 | 5.3 / 5.4 | 8.7 / 8.9 |
| I at step 512 (logits) | 0.020 / 0.024 | 0.054 / 0.054 |
| jump layer at step 1000 / step 143000 (random) | 3 / 4 | 4 / 5 |
| jump layer at step 1000 / step 143000 (natural) | 3 / 3 | 4 / 5 |

The two models look alike once the layer index is shifted by one. The response appears between steps 512 and 1000,
it is a few hundred times the leakage after the first layer that carries it, and the small excess at step 512 comes
with a small but nonzero I. In both models on random filler, the largest step moves one or two layers later during
training. In 160m that move matches an independent patching result (the value pathway goes from layer 4 to layer 5).
In 70m it doesn't (the value pathway stays at layer 3). So the readout agrees with patching in one model of two.
Patching, not this readout, decides which layer carries the copy.

![Distance](figures/fig3_lag_natural.png)

*Fig 3 (natural filler; `fig3_lag_random` for random filler).* D at the query against d for match (blue), control
(orange) and norepeat (grey), per site, at steps 512, 1000 and 143000 (1024 families per d).

The distance dependence is also like 70m's, shifted by one layer. Without retrieval the swap reaches the query less
and less as d grows: after layer 4 at step 1000 on random filler, D_c falls from 16.2 [15.6, 16.8] at d = 2 to 0.083
[0.073, 0.094] at d = 120. Under match it stays high: 48.0 [45.9, 50.1] at d = 2 and 23.8 [22.6, 25.0] at d = 120.
Natural filler gives the same shape (52.7 to 30.2 under match, 15.0 to 0.13 under control). By step 143000 the match
curve after layer 4 slopes more (32.2 to 6.3 on random filler), consistent with layer 4's smaller share late in
training. Below layer 4 match, control and norepeat coincide at every distance and step.

![Spread maps](figures/fig2_maps_random.png)

*Fig 4 (random filler, d = 32; `fig2_maps_natural` for natural filler).* Position × site maps of D_m, D_c and Q at
steps 0, 512, 1000, 4000 and 143000, log colour.

## Checks

On the H100 at steps 0, 1000 and 143000 (full counts) and on the first L40S at step 1000, checks 1-4 all pass
(49/49 at each step; `checks_worker.json`, `checks_worker_l40s.json`). Check 5 has no pythia-160m reference. The
check tolerances are fixed in `spread/checks.py`.

1. δ_g = 0 exactly before the source at every site.
2. At the embedding, the swap's sums agree across conditions and Q = Qnull = 0.
3. (δ_m − δ_c)·(u_C − u_B) at the final LayerNorm equals the logit index I.
4. A direct float64 recomputation matches the accumulated sums.

The 154 checkpoints came from four workers (amendments 1-3): an H100 (87 steps, including the three timing steps)
and three L40S (44, 12 and 11 steps), with no step computed twice. One step, 1000, was computed on both the H100
and an L40S as a cross-check. The two agree to within 4.9e-5 relative in D, Q, Qnull and V (tolerance 1e-4), with
I within 0.17 of check 3's tolerance (`compare_h100_l40s_step1000.json`). That is looser than the 1e-10 agreement
between the A40 and the H100 in stage A, since the L40S runs different float32 kernels. No step is missing.

## Limits

- Two model sizes, one seed each. The jump-layer readout matched patching in 160m but not in 70m late in training.
- The readout is the argmax of increments that can be close. At step 143000 on natural filler layer 5 beats layer 8
  by 0.0061 to 0.0050. Its value at a single checkpoint near the end of training is weak evidence.
- No checkpoint was released between steps 512 and 1000.
- Q measures how much the swap moves the activations and whether that depends on the key. Which layer causally
  carries the copy is a patching question.

## Cost and files

Pod spend $20.35 (orch estimate) against the user's $21 limit for this stage: H100 $14.10, L40S workers $3.88, $1.06
and $1.31. The run took 18:34-22:19 UTC on 2026-12-06. The timing step on the H100 measured 121-131 s per
checkpoint, against 270-340 s on an L40S. Project total about $1,733.

- Code: `induction/spread/`; definition and amendments: [EXPERIMENT.md](EXPERIMENT.md).
- Summary: `summary/summary.npz` (25 MB), `summary/gate.json`, `summary/tables.md`. Raw per-step sums:
  `induction/runs/spread-160m/step<N>/` (154 steps, 4.9 GB, not committed).
- Figures from `induction/`: `python -m spread.plot --summary experiments/spread-160m/summary --out
  experiments/spread-160m/figures --model pythia-160m --sites resid_post_3,resid_post_4,resid_post_5,resid_post_6`.
