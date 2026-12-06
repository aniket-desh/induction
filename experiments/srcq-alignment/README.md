# srcq-alignment: does a value swap at the source move the query along the same direction?

In pythia-70m it does, but only weakly and only downstream of the copying layer. Once copying appears (between steps 512 and 1000), the change at the final query lines up with the change at the source more in matching-key prompts than in the control from layer 4 on, and slightly less at layer 3, where the copying heads write. The alignment never exceeds about 0.1 of its maximum of 1, while a linear decoder reads the source token off the query at 95% ([patch70m-main](../patch70m-main/README.md)). So the copy mostly arrives in a different direction from the source's own change, and a same-direction dot product is the wrong instrument for it. The follow-up, [spread-70m](../spread-70m/), measures the response without assuming its direction.

This is a re-plot of saved summaries from `patch70m-main` (P6) and `pythia70m-main` (spectra). No model was run.

## Setup

Each prompt family holds match `… D E … A S … A` and control `… A E … D S … A`, each with source token S = B and S = C, with the same filler and positions. The source sits 32 tokens before the final `A` in both; the conditions differ only in whether the key before the source equals the query token. At a site, δ_p = h_p(S = C prompt) − h_p(S = B prompt). The measure is

    a = E[δ_s · δ_q] / sqrt(E‖δ_s‖² E‖δ_q‖²),

over 8192 families, with the source and the query read at the same site. It is normalised because the pre-LayerNorm residual norm changes by orders of magnitude over training; the raw dot products were not kept. Because the denominators differ between conditions, the sign of match − control could differ from that of the raw dot product.

## Figure

![random-token filler](figures/fig_srcq_random.png)

Columns are sites, from after layer 0 to the final LayerNorm; the x axis is the checkpoint (154 released checkpoints, step 0 drawn at 0.5). Blue is match, orange is control, bands are 95% delete-one-block jackknife intervals over 32 blocks of families, and the grey band marks steps 512–1000. Rows:

1. The paired-difference alignment a.
2. The source-aligned autocorrelation c(d = 32): positions centred over prompts, no B/C subtraction.
3. The ordinary fixed-lag autocorrelation c(τ = 32), pooling prompts whose source sits at seven distances from 2 to 120 (1024 families each).
4. Match − control of rows 1–3.
5. The participation ratio of the query activations.

The natural-text filler version is [fig_srcq_natural.png](figures/fig_srcq_natural.png).

## What it shows

Match − control of the alignment a, with 95% intervals:

| site | step 1000, random filler | step 1000, natural filler | step 143000, random filler |
|---|---|---|---|
| after layers 0–2 | within ±0.002 | within ±0.002 | +0.0002 to +0.013 |
| after layer 3 | −0.0093 [−0.0116, −0.0070] | −0.0131 [−0.0153, −0.0109] | +0.038 [+0.020, +0.056] |
| after layer 4 | +0.0182 [+0.0156, +0.0208] | +0.0244 [+0.0225, +0.0264] | +0.035 [+0.028, +0.041] |
| after layer 5 | +0.0256 [+0.0227, +0.0285] | +0.0334 [+0.0312, +0.0356] | +0.039 [+0.029, +0.048] |
| final LayerNorm | +0.0228 [+0.0200, +0.0257] | +0.0298 [+0.0278, +0.0318] | +0.052 [+0.049, +0.055] |

- **The source-aligned autocorrelation tracks the key, not the value.** Its match − control is already +0.03 to +0.04 at step 512 from layer 2 on, one checkpoint before the behaviour. In match prompts the token before the source is the query token, and a layer-2 head writes it into the source position; the B/C subtraction in row 1 cancels that.
- **The fixed-lag autocorrelation does not see the copy.** Its match − control starts at −0.006 at random weights, an offset that comes from the prompt layout, and stays within ±0.006 through the onset (steps 512 and 1000). Over all checkpoints it never exceeds 0.011 in absolute value, against 0.03–0.07 for the source-aligned version.
- **The participation ratio does not separate match from control at the onset.** The relative difference (match − control)/control is at most 0.3% at every site up to step 512, and the readout fixed in advance, its change across steps 512–1000 after the final LayerNorm, is +0.09% [−0.45%, +0.64%] ([project report](../../README.md)). The two curves are indistinguishable on the figure's log axis, but they are not identical later: the relative difference reaches 4–5% at single sites between steps 1000 and 4000, and 12% (random filler) to 16% (natural filler) late in training, long after copying is established. Both prompts are lookups (in the control the final `A` appeared earlier, followed by `E`), so the onset result says that the participation ratio does not register which value is retrieved. Against prompts whose query token is new in context it does change at the onset, by more than the 2% margin in all 15 runs, though after the final LayerNorm on random filler its sign differs between runs.

## Limits

One model, one lag (32) plotted of the seven saved, and a normalised measure in place of the raw dot product. Late in training the participation ratio after layers 2 and 3 falls to about 2, and the normalised quantities at those sites become noisy.

## Reproduce

From `induction/`: `python experiments/srcq-alignment/plot.py` (reads `experiments/patch70m-main/summary/p6_series_*.npz` and `results/pythia/pythia-70m/spectra.npz`).
