# Induction in Pythia: copying and its causal pathway appear in one checkpoint gap in all 15 runs, while the marginal spectrum doesn't separate matching from swapped keys

Yes. In every one of 15 Pythia training runs, the earlier matching context gains causal influence over the prediction between released checkpoints 512 and 1000. The runs are pythia-70m and its nine other seeds, pythia-70m-deduped, pythia-160m and its deduplicated twin, pythia-410m and pythia-1b. In pythia-70m, swapping the token after the earlier matching key moves the prediction 12.68 logits more than the same swap after a non-matching key at step 1000, against 0.02 at step 512 (8192 matched prompt families, 95% interval 12.53 to 12.83). A value patch from the source position meets its pre-registered pathway criterion in all 15 runs.

Across the same interval, the participation ratio (PR) of the final-layer query activations doesn't separate matching-key prompts from swapped-key controls in 13 of 15 runs on random-token filler, and in none of the 15 on natural-text filler (margin 2%, fixed in advance). The two exceptions are the two deduplicated runs, where match's PR falls below control's (−4.90% and −2.51%). Neither pass recurs in its non-deduplicated twin, so under the fixed replication rule this isn't a replicated effect of deduplication. Against prompts whose query token is new in context, the readout passes in every run, but on random filler its sign is positive in 10 runs and negative in 5, including two of the ten 70M seeds. An earlier version of this report read the pythia-70m result as "rank registers that a token has occurred before but not whether its key matches". Across runs the second half holds, but on random filler the first half has to be weakened: rank moves, in a direction that doesn't replicate even across seeds of one model. On natural filler the direction is positive in all 15 runs.

Interventions put the source's influence on a specific path in pythia-70m. A layer-2 head writes the preceding token into the source position, and a few heads, mostly in layer 3, read the source from there into the query. Four retrained replicas with a checkpoint every 16 steps split the induction rise into three groups that come in the same order in every replica: the key signals at the source first, then the copying heads' attention and a held-out decoder, then the causal effect together with the behaviour. In a separate synthetic hierarchy with known latents, supplying one latent didn't speed up learning of the other on any pre-registered speedup measure.

The user capped the project at $2,000 while runs were in progress (it stands at about $1,703, orch estimate; [budget-cap-001](coordination/budget-cap-001.md)). That cut these runs short:

- The hybrid RHM study stops at step 281,838 of 900,000, which keeps symbol stages 1–4 and gives up stage 5.
- pythia-410m was measured at 59 of 154 checkpoints, pythia-1b at 16 (every step up to 4000, and 143000), and pythia-70m seeds 5–9 at 30 each. Every readout is still defined, because each subset keeps every step up to 4000 and step 143000; what the subsets lose is the trajectory in between.
- pythia-410m-deduped was cancelled under the cap, and pythia-1b-deduped had already been dropped before launch to fit a shared GPU quota, so the two largest models have no deduplicated twin. The larger runs also patched fewer checkpoints and families (pythia-410m 26 checkpoints on 4096 families, pythia-1b 16 on 6144), and 160M and larger ran only the two primary prompt cells.

![Figure 1](figures/fig1_pythia70m.png)

*Figure 1. pythia-70m, all 154 released checkpoints. Random-filler primary cell: source 32 tokens before the query, query at position 128, 8192 families. Shaded: (512, 1000], where I has its onset and half-rise. A: copy accuracy, top-1 (solid) and two-way B versus C (dashed, chance 0.5). B: Δmatch, Δcontrol, Δnorepeat and I, with 95% paired-bootstrap intervals over families. C: PR of the query activations after the final LayerNorm (`ln_final`, left) and after block 3 (`resid_post_3`, right), with relative differences and 32-block jackknife intervals. D: source→query value patch at layer 3 on 6144 held-out families; the layer was chosen on a separate 25% of families.*

## What was measured

Each prompt family is one draw of six distinct mid-frequency tokens placed at fixed positions in shared filler, rendered as six prompts of 129 tokens. A real family from the primary cell:

```
              pos 54-55            pos 95-96          pos 128 (query)
match-S       [D: simeq][E: Media] … [A: ued][S] … [A: ued]
control-S     [A: ued][E: Media]   … [D: simeq][S] … [A: ued]
norepeat-S    [G: πο][E: Media]    … [D: simeq][S] … [A: ued]
S = B (' truth') or C (' detect')
```

In a match prompt the source S follows the same token as the query, so induction should predict S. A control prompt swaps the two keys, keeping the token histogram identical. At the query, m = logit_C − logit_B; each condition's Δ is m with C minus m with B, and the primary endpoint is I = Δmatch − Δcontrol. I is evidence of key-dependent copying; the circuit claims rest on the interventions.

A control prompt is itself an induction event, because its query token occurs earlier, followed by E. At step 1000 pythia-70m puts a log-probability of −6.4 on E in control prompts, against −12.8 in match and −12.8 in norepeat, mirroring the −6.4 it puts on S in match prompts. So "rank doesn't separate match from control" compares two induction events, and is a different statement from "rank doesn't see induction". The norepeat prompt, which replaces the earlier A so that the query token is new, is the comparison for the second.

Every series gets the same onset rule, fixed in [PLAN.md](PLAN.md) before any curve existed: the onset interval runs from the last checkpoint before the peak at which the mean is below 10% of its maximum or its 95% interval includes 0, to the next checkpoint, where the mean is at least 10% with an interval excluding 0; the half-rise interval uses 50%. Pythia releases no checkpoint between steps 512 and 1000. Design details: [pythia70m-pilot](experiments/pythia70m-pilot/README.md) and [pythia70m-main](experiments/pythia70m-main/README.md).

## Copying emerges in the same checkpoint gap in every run

In pythia-70m, Δmatch, I and both copy accuracies have their onset and half-rise in (512, 1000]. Two-way copy accuracy in match goes from 0.513 to 0.919 while control stays at 0.516. On random filler, Δcontrol and Δnorepeat stay below 1 logit throughout (on natural filler they reach about 2). Top-1 accuracy stays low (0.23 at step 1000), so the logit readouts are the endpoints.

![Across runs](figures/fig_runs.png)

*Figure 2. Random-filler primary cell, all 15 runs. Left: I. Middle and right: relative PR differences at `ln_final` against control and against norepeat (full-sample estimates; intervals are in the per-run figures and tables). Shaded: (512, 1000]. Dashed: deduplicated twins; thin grey: the nine extra 70M seeds; pythia-1b's step 143000 is the isolated dot.*

Across runs, I's onset is in (512, 1000] on both primary cells in all 15, and its half-rise is there in 14. The exception is pythia-160m-deduped, whose I dips and then peaks late, which moves its half-rise to (119000, 120000] on random filler ((1000, 2000] on natural filler, where its I keeps growing). At step 1000 on random filler the ten 70M runs give I between 10.78 and 14.88 logits; the two deduplicated runs are above that range (16.54 and 15.33). Per-run tables and figures: [pythia-scaling](experiments/pythia-scaling/README.md).

## Marginal spectra on the same examples

**Synthetic prompts.** The spectra use exactly the prompts the behaviour is measured on: query activations of each condition (16 384 rows), centred, PR = (Σλ)²/Σλ². The readout fixed in advance is the change in (PR_match − PR_x)/PR_x across I's onset interval, Bonferroni-corrected over the two references, against a 2% margin. In pythia-70m at `ln_final` it is +0.09% against control (interval −0.45% to +0.64%) and +3.25% against norepeat (+2.31% to +4.20%). Across runs:

| readout | random filler | natural filler |
|---|---|---|
| `ln_final`, match − control | 2 of 15 pass, both negative (70m-deduped −4.90% [−5.65, −4.15], 160m-deduped −2.51% [−3.30, −1.72]) | 0 of 15 |
| `ln_final`, match − norepeat | 15 of 15 pass: 10 positive, 5 negative (seeds 1 and 5, both deduplicated runs, 410m) | 15 of 15, all positive |
| after the value-patch layer, match − control | 0 of 15 | 0 of 15 |
| after the value-patch layer, match − norepeat | 15 of 15, all positive | 15 of 15, all positive |

The ten 70M runs alone give match − norepeat at `ln_final` from −2.87% to +7.09% on random filler. Match and norepeat prompts also differ in the context around the query, so this readout doesn't isolate the repeat.

"Flat" holds across the onset and not over all of training. In pythia-70m, match's PR at `ln_final` falls below control's after I's rise, peaking at −10.7% at step 69000 (interval −13.6% to −7.7%). An exploratory look across runs, not a pre-registered readout, finds match's PR below control's by step 4000 in all 15 runs (by less than two standard errors in four of them). 

**Natural text.** A separate experiment on held-out Pile text (16 384 documents, one position per group per document, 96 tokens of context) replicates the collaborator's plot: accuracy on repeated trigrams goes from 0.42 at step 512 to 0.91 at step 1000. The groups' PRs already differ at step 0, from the inputs, so the test is the change D of the relative difference across the half-rise interval, with a ±5-point margin. Against the identical-target control D = +4.6 points [+3.6, +5.6], which the fixed table reads as "small detectable change". Against the first occurrence of the same trigram, a control with almost no step-0 difference (+0.6%), D = +6.9 [+6.0, +7.8] (n = 10 201), which reads "distinguishes". After the jump, repeated-trigram positions become lower-dimensional than the first occurrence (+8.0% at step 1000, −14.2% at step 10 000). That was found by looking, so it was tested with a rule fixed in advance on five unseen runs (70M seeds 1–3, 70M-deduped and 160M), and all 10 decisions (two context lengths, PR and entropy rank) read "replicates". Two caveats bound this. Every model jumps in the same released interval, so the test can't tie the late drop to the jump's timing. And in the 70M-size runs the drop weakens after about step 50 000. Details: [natural-pythia70m](experiments/natural-pythia70m/README.md), [natural-replicate](experiments/natural-replicate/README.md); figures [fig_natural_pythia70m.png](figures/fig_natural_pythia70m.png), [fig_natural_replicate.png](figures/fig_natural_replicate.png).

## Where the source becomes causally useful

Full activation patching ran on pythia-70m at 12 checkpoints from step 0 to 143000, on 6144 held-out families in each primary cell (and the held-out 75% of 1024 in each cell with the decoy between source and query), in both directions, with raw logit effects.

![Patching](figures/fig_patching_pythia70m.png)

*Figure 3. pythia-70m. (a) Residual patch entering each layer at each position (pre: before the decoy; dk, dv: decoy key and successor; sk, s: source key and source; mid: filler between source and query; q: query), steps 512, 1000 and 143000. (b) Per-head effects at steps 1000 and 143000. (c) Pathway patches at the 12 checkpoints. The layer-by-checkpoint heatmap of the light patches at all 154 checkpoints is [fig1_pythia70m_heatmaps.png](figures/fig1_pythia70m_heatmaps.png).*

1. **The source is read from the source position by layer 3.** The source-position residual carries the whole effect into layers 0 to 3 and almost none from layer 5. Replacing only the value vector that layer 3's heads read from the source, keeping each recipient's attention pattern, moves the prediction by 12.05 logits in match and 0.07 in control at step 1000.
2. **A few heads, mostly in layer 3, do the reading.** A head counts as a copying head if its value patch and the knockout of its source→query edge both affect match more than control by at least 0.5 logits. No head qualifies before step 1000; from step 1000 on the set is always small (L3H1, L3H6 and L4H6 at step 1000, carrying 94% of Δmatch; L3H1, L3H3, L3H5 and L3H6 at step 143000, 77%), and its membership changes over training.
3. **Layer 2 writes the key into the source position.** Swapping the source-position residual between match and control prompts (same source token, different preceding key) transfers 0.05 logits entering layer 2 and 10.8 [10.6, 10.9] entering layer 3 at step 1000; head L2H1's output alone transfers 8.15 [8.02, 8.27].
4. **The effect is specific to the source position.** A patch at a filler position between source and query moves match − control by at most 0.0008 logits; patches at a decoy between source and query by at most 0.07.

Across runs, the value patch passes in all 15. In the larger models it is spread over several layers (in pythia-410m, 6.29 of I's 11.00 logits go through layer 11 at step 1000), and in pythia-160m the carrying layer moves from layer 4 at the onset to layer 5 late in training, so its fixed-layer patch passes only narrowly (minimum 0.82 logits) and has its half-rise at (85000, 86000]. Details: [patch70m-main](experiments/patch70m-main/README.md), [pythia-scaling](experiments/pythia-scaling/README.md).

## Lag against source alignment

Following Cagnetta and Acevedo, activations are centred per position and correlations are centred dot products between the query (at `resid_post_3`) and earlier positions, compared over all 154 pythia-70m checkpoints in three distance bands. The *fixed-lag average* pools the correlation at lag d over all seven distance cells, so the lag lands on the source in only one of them. The *source-aligned* c(d) restricts it to that cell. The *paired-difference alignment* uses the C-minus-B differences at source and query, which cancels the shared key token. A *decoder* is a ridge regression from the query activation to the source token's unembedding, scored on tokens it never saw.

![Lag against source](figures/fig_lag_vs_source_pythia70m.png)

*Figure 4. pythia-70m, random filler, three distance bands, all 154 checkpoints: behaviour, fixed-lag average with its dilution line, source-aligned c(d), paired-difference alignment, decoder and layer-3 value patch, for match, control and norepeat; 95% block-jackknife intervals. Natural filler: [fig_lag_vs_source_pythia70m_natural.png](figures/fig_lag_vs_source_pythia70m_natural.png).*

The source's identity reaches the query, but not along the source's own direction. The decoder reads the source token at the query with 95% two-way accuracy in match prompts at step 1000, against 0.50–0.53 in control prompts at distances of 16 or more, and its onset equals I's. Yet the paired-difference alignment is lower in match than in control at step 1000 (−0.0093 [−0.0116, −0.0070], primary cell) and turns positive only at steps 71000–72000 on random filler (4000–5000 on natural). So aligning by the source shows something the fixed-lag average misses, with the opposite sign from a naive expectation; that the copying heads write into an output-like subspace is a reading that wasn't tested. The fixed-lag average is the source-aligned value diluted about sevenfold. Details: [patch70m-main](experiments/patch70m-main/README.md).

## Inside the gap: dense-checkpoint replicas

Pythia's data order, recipe and step-0 weights are public, so the first 4096 steps were retrained from the released step-0 weights on the published order, with a checkpoint every 16 steps to step 2048, alongside two fresh initialisations and one permuted data order. At the released checkpoints from step 64 to 4000, the replica's held-out loss is within 0.017 nats of the released run's and its I within 0.88 logits, but all four runs pass those checks. What singles out the replica is its parameter distance to the released weights: 0.076 at step 512, against 0.209 for the permuted run and about 2.6 for the new initialisations. In the replica, I reaches 10% of its maximum at step 634 and 50% at step 721 (634–694 and 721–795 across the four runs). Details: [dense-main](experiments/dense-main/README.md).

![Order on the dense replicas](figures/fig_dense_order.png)

*Figure 5. Each curve minus its first value, divided by its own peak inside the window (to step 2048 on the main replica, 1536 on the others), over steps 384–1536. Large panel: main replica, random filler; small panels: main on natural filler and the other three replicas on random filler. Circles: half-rise crossing ± jackknife SE; triangles: onset. The dashed curves give no usable crossings.*

Patching and the lag measures were run every 16 steps through the rise. The rise splits into three groups, in the same order in all four replicas and both filler cells:

1. **The key signals at the source.** The layer-2 previous-token head's attention and the key structure at the source after layer 2 reach half-rise about 100–280 steps before I.
2. **The read.** The top layer-3 copying head's attention to the source reaches half-rise 51–94 steps before I, and the decoder 65–116 steps before.
3. **The causal use, with the behaviour.** The key transfer into layer 3, the layer-3 value patch and I rise together in three of the four replicas; in `seed1` the value patch trails I by 39 steps on the measurement grid, where it sits near half its peak over steps 800–832, and by 16.5 on the patching grid.

On the main replica's random cell, the pre-registered pairs put previous-token attention 151 steps [147, 155] before the layer-3 value patch, the key structure at the source 222 steps [218, 226] before it, and previous-token attention 150 steps [147, 154] before I. So the key is at the source before the layer-3 heads read it and before the behaviour moves. The key transfer can't show this, because it is read through those same heads. The strict criterion, the same order in all four runs, isn't met for any pair: the lags differ between replicas by tens of steps while each replica's interval is 3–21 steps wide. The single-head pair has no consistent order, half-rise orders across kinds of measurement depend on each one's scale, and these are replicas, not the released run. Details: [patch-dense](experiments/patch-dense/README.md).

## Hybrid Random Hierarchy Model

Small transformers (6 blocks, d = 256) were trained from scratch on sequences from one binary tree of depth 5 carrying two latents: a Random Hierarchy Model symbol (32 symbols, 8 rules each) and a binary attribute broadcast down the same tree. Each leaf is one atomic token for its (symbol, attribute) pair. Exact inference gives the Bayes loss and the stage floors of predictors restricted to each subtree height. There were 8 grammar draws × 2 seeds, every contrast paired within a pack and bootstrapped over grammar draws.

![RHM curves](figures/fig_rhm_curves_main.png)

*Figure 6. Excess loss over the exact Bayes value, symbol part (top) and attribute part (bottom), for every condition; thin lines are the 16 packs, thick lines their mean, dashed lines the stage floors. Training stops at step 281,838. The symbol part sits on each floor before dropping to the next and is past the midpoint of stage 4 at the cutoff; the attribute part runs through its stages in the first few thousand steps.*

- **Decodable first: the attribute, from initialisation.** A linear probe on the untrained network recovers 85% of the attribute posterior's information, against 5% for the symbol, so the attribute isn't decodable first by being learned first.
- **Improves prediction first: the attribute.** Its context benefit starts rising 0.84 decades [0.74, 0.96] earlier than the symbol's, and attribute stages 1–4 are all crossed before symbol stage 2.
- **Access to one latent didn't speed up the other.** In the independent condition, supplying the true attribute (T) gives a symbol-stage speedup of 0.87 [0.84, 0.90] against the no-feature arm, level with its shuffled control (1.02 [0.96, 1.08]). The attribute posterior (P) gives 0.62 [0.60, 0.64], slower than both its controls (0.83 [0.75, 0.93] and 0.73 [0.67, 0.81]). The true symbol (Y) gives an attribute-stage speedup of 0.55 [0.53, 0.58], slower than its control (0.85 [0.83, 0.87]). The speedup chart is [fig_rhm_q3_main.png](figures/fig_rhm_q3_main.png).

Details, including the coupled condition, the controls and the geometry measures: [rhm-main](experiments/rhm-main/README.md).

## How it was checked

- **Model and identities.** Our forward pass reproduces Hugging Face `GPTNeoXForCausalLM` block by block to within 2e-7 relative. Swapping the B and C labels leaves Δ unchanged, I at step 0 is −0.000 with an interval including 0, and at all 12 patching checkpoints the source patch at layer 0 and the query patch at the last layer equal Δ exactly.
- **Estimators.** PR recovers known synthetic spectra; the decoder is at 0.500 ± 0.003 at step 0; the natural-text miner agreed with a brute-force classifier on all of about 444 000 sites checked. Pairing cancels only part of PR's finite-sample bias: the unbiased estimator moves pythia-70m's match − control at step 1000 from +0.2% to −1.6%, a shift about as large as the readout's interval but under the margin.
- **Hybrid RHM.** Exact inference agrees with brute-force enumeration, sampled attribute correlations match p^d, and no leakage alarm fired.
- **Fact-check.** Every experiment write-up was checked claim by claim against its result files; patch-dense was checked last, after the raw outputs were deleted, against its committed json, tables and curves, which corrected 11 of its statements (mainly `seed1`'s exception in the last group, which depends on the checkpoint grid, and the reading of its PR and alignment curves). Three passes on earlier versions of this report, the first on the whole report and the later two on the changed parts, corrected 36 statements, and a fourth pass on this final version corrected 15, mostly summary sentences that had dropped a qualifier.

## Not checked

- **Order below 16 steps, and the replicas against the released run.** I, the key transfer and the value patch rise within one 16-step spacing in three replicas; how far the replicas' timing sits from the released run's own isn't measured.
- **Deduplication.** The match − control passes rest on two runs, and the two largest models have no twin, so a size effect there can't be separated from a data effect.
- **The basis change** behind the negative paired-difference alignment is a reading, not a test.
- **Late-training spectra.** Pre-norm sites are dominated by a few large directions late in training, and at `ln_final` wide late intervals suggest a few documents may dominate; a heavy-tail-robust estimate wasn't computed, and it would bear on readings above about step 50 000, not the onset window.
- **The query-position sweep** was measured on pythia-70m but no write-up reports it.
- **RHM symbol stage 5** lies beyond the cutoff, so nothing says whether access to either latent changes the deepest stage.

## Judgement calls

- **The norepeat condition was added** to the brief's match/control design, for the reason above.
- **Panel C's site** (`ln_final` primary) was fixed after a three-checkpoint pilot that already showed match − norepeat at +17% at `resid_post_3`; every site is reported.
- **Panel D uses one layer per run,** chosen at the last checkpoint on a separate split. That misses the share carried by other layers in the larger models, and in pythia-160m it picks the late layer rather than the onset one.
- **The natural-text primary window is the half-rise,** because a trigram model already produces an accuracy gap above the onset threshold.

## Deliverables

| brief §6 item | where |
|---|---|
| Four-panel pythia-70m figure | [figures/fig1_pythia70m.png](figures/fig1_pythia70m.png); every other run: `figures/fig1_<run>.png` |
| Layer-by-checkpoint heatmap of source-patching effects | [figures/fig1_pythia70m_heatmaps.png](figures/fig1_pythia70m_heatmaps.png) |
| Distance-stratified lag versus source comparison | [figures/fig_lag_vs_source_pythia70m.png](figures/fig_lag_vs_source_pythia70m.png), [natural filler](figures/fig_lag_vs_source_pythia70m_natural.png) |
| Synthetic-hierarchy figure | [figures/fig_rhm_curves_main.png](figures/fig_rhm_curves_main.png), with `fig_rhm_order_main.png`, `fig_rhm_q3_main.png`, `fig_rhm_geometry_main.png` |
| (brief, scaling) Larger sizes and deduplicated runs, labelled separately | [experiments/pythia-scaling](experiments/pythia-scaling/README.md), [figures/fig_runs.png](figures/fig_runs.png), [figures/fig_scale.png](figures/fig_scale.png) |
| Configs and seeds | each `experiments/<name>/EXPERIMENT.md` (fixed analysis choices, seeds, amendments) |
| Exact model revisions | a revisions file in each Pythia experiment (`summary/revisions.json`; top-level `revisions*.json` for the natural-text runs; `summary/p5_selection.json` for patch70m-main) and in `results/pythia/<model>/` |
| Prompt manifests | [results/pythia/manifest/](results/pythia/manifest/) (token IDs, SHA-256 sums); the natural-text manifests are not in git and no longer on disk; they are re-mined deterministically and their hashes are committed in `experiments/natural-*/manifest_hash.log` |
| Per-family measurements | **Deleted.** The raw per-family outputs were deleted on the user's instruction on 2 December, after the analyses were committed ([data-deleted-001](coordination/data-deleted-001.md)); `induction/runs/` now holds only the hybrid-RHM training histories, and the dense-replica checkpoints are gone. What remains are the committed summaries under `results/` and `experiments/*/summary/`: per-checkpoint estimates with their bootstrap or jackknife intervals for every run, the full-sample eigenvalue lists of the natural-text runs, and the full sample plus 32 jackknife replicates of every dense-order curve. A new per-family statistic needs the published tars under `/workspace-global/results/<job>/` (kept until about 2026-12-16) or a GPU rerun from the saved prompt manifests |
| Plotting code | `pythia/plot_fig1.py`, `pythia/plot_scale.py`, `patch/plot.py`, `natural/plot.py`, `natural/plot_replicate.py`, `dense/plot.py`, `rhm/plot.py` |
| Reproduction commands | The per-experiment write-ups and definitions predate the deletion, so their reproduction sections still describe raw outputs as on disk. GPU jobs: the "Commands" section of each `EXPERIMENT.md`, launched with `orch experiment launch <name>`. Steps that read the deleted raw outputs (`pythia.analyze`, `patch.analyze_p5`, `patch.analyze_p6`, `patch.dense_curves`, `dense.validate`, `dense.agree`, `dense.order`, `natural/analyze.py`, `natural/replicate.py`) no longer run as written and need those outputs restored from the tars or a rerun. Steps that read committed summaries still run: `pythia/plot_fig1.py`, `pythia/plot_scale.py`, `pythia/scaling_table.py`, `patch/onsets.py`, `patch/dense_order.py`, `patch/plot.py`, `natural/plot.py`, `natural/plot_replicate.py`, `dense/usability.py`, `dense/plot.py`; the RHM `rhm/report.py` and `rhm/plot.py` read the kept training histories in `induction/runs/rhm-main/` |

## Direct answers

**Did copying emerge?** Yes, in all 15 runs. I has its onset in (512, 1000] on both primary cells in every run; in pythia-70m it goes from 0.020 logits [0.018, 0.022] at step 512 to 12.68 [12.53, 12.83] at step 1000 (n = 8192 families), while Δcontrol is 0.27. In the dense replicas I's onset is at steps 634–694 on random filler (632–694 on natural).

**Did marginal rank distinguish it?** Not from the swapped-key control. Across I's onset interval, match − control PR at `ln_final` doesn't pass the 2% margin in 13 of 15 runs on random filler (pythia-70m: +0.09%, interval −0.45% to +0.64%) or in any run on natural filler; the two deduplicated runs pass with a negative sign, which doesn't replicate in their twins. Against novel query tokens the readout passes in every run, but on random filler its sign is positive in 10 runs and negative in 5, so it registers that something changed without a replicable direction there. On natural text the change against the first occurrence is +6.9 points [+6.0, +7.8], and a larger drop after the jump replicated in five unseen runs, without being tied to the jump's timing.

**Which measurement tracked its onset most clearly?** The layer-3 value patch and the key transfer into layer 3, which rise with I and can't be ordered against it at 16-step resolution in three of the four replicas (in `seed1` the value patch trails I by 16.5 to 39 steps, depending on the checkpoint grid it is read on). They aren't the first things to move: in every replica the key signals at the source reach half-rise about 100–280 steps before I, and the top copying head's attention and the decoder 51–116 steps before. Match − control PR barely moves, and the paired-difference alignment turns positive tens of thousands of steps later.

**What evidence locates the causal pathway?** Interventions on held-out families, not attention weights. In pythia-70m the layer-3 value patch moves the prediction by 12.05 logits in match against 0.07 in control at step 1000 (n = 6144), a few heads mostly in layer 3 pass both a value patch and an edge knockout from step 1000 on, L2H1 writes the preceding token into the source position (8.15 logits [8.02, 8.27]), and a filler-position patch moves match − control by at most 0.0008 logits. A value patch from the source passes its criterion in all 15 runs, and in the main replica the previous-token head's attention reaches half-rise 151 [147, 155] steps before the layer-3 read (98–158 across the four replicas).

**In the hybrid model, did learning one latent measurably accelerate learning the other?** No. The pre-registered verdicts are "inconclusive (censored)" for the true attribute (T) and the attribute posterior (P), and "slows" for the true symbol (Y). Against the no-feature arm their speedups are 0.87 [0.84, 0.90], 0.62 [0.60, 0.64] and 0.55 [0.53, 0.58], and P and Y are slower than their controls while T is level with its own. The censoring sits in the controls, where 1–2 of 16 runs had not crossed symbol stage 4 by the cutoff at step 281,838, while T and P crossed every endpoint stage. The truncation leaves symbol stage 5 untested; for T to reach a 1.25× speedup across stages 2–5 its stage-5 speedup would have to be about 3.7×, against at most 1.06 on any earlier stage.
