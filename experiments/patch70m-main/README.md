# patch70m-main: where the source becomes causally useful in pythia-70m, and what source alignment shows

The copying pathway in pythia-70m is local and stays local through training. The source token's effect on the
answer is read at the source position by a few attention heads in layer 3, and those heads find the source because
a layer-2 head (L2H1) has written the identity of the preceding token into the source position. This holds at
every P5 checkpoint from step 1000 on, while the specific layer-3 heads change over training. The aggregate causal
measurements (the layer-3 value patch, the source residual patch, the key transfer, the L2H1 patch), the
behavioural index I and a held-out decoder of the source token all rise between the released checkpoints 512 and
1000. So nothing in this run can order them, because Pythia
releases no checkpoints in that gap.

Aligning by the source does show something the fixed-lag average misses, but in the opposite direction from a naive
expectation. When the copy appears, the source token's own direction at the source position becomes *less* present
at the query in match prompts than in control prompts. Yet the source token is decodable at the query with 95%
accuracy on unseen tokens. So the copy at the query is anti-aligned with the source's own direction, while a
trained readout finds it. One untested reading is that the copying heads write the token into an output-like
subspace. The fixed-lag autocorrelation averaged over distances holds the source-aligned structure diluted about
sevenfold. It shows a small extra component at step 1000 and no detectable departure at step 143000. Both of those dot products mostly measure the shared key token, not the source.

The definition, fixed analysis choices and success criteria are in [EXPERIMENT.md](EXPERIMENT.md), and the full
onset table in [`results/patch/onsets.json`](../../results/patch/onsets.json). Generated tables are in
[tables.md](tables.md); the exact checks are in [exact_checks.json](exact_checks.json) and the
[pilot's checks log](../patch-pilot/checks.log). Raw per-family outputs are in `induction/runs/patch70m-main/`
(8.3 GB, not committed).

## Setup

Each prompt family holds six prompts: match, control and norepeat, each with source token B or C. In a match prompt
the query token equals the key that precedes the source, so an induction mechanism should predict the source. In a
control prompt the source follows a different key at the same positions and lag. In a norepeat prompt the query
token is new. The readout is the margin m = logit_C − logit_B at the query (position 128). Δ is m(source C) − m(source B)
within a condition, and I = Δmatch − Δcontrol. The two primary cells have the decoy pair before the source
(decoy-first) with source-to-query distance d = 32, one with random filler and one with natural-text filler. Source-first
cells put the decoy between source and query. P5 uses 8192 families in each primary cell and 1024 in each
source-first cell, at 12 checkpoints. P5 claims are on the held-out `eval` split (the last 75% of families), with ℓ*
and candidate heads chosen on `select` (the first 25%). Intervals are 95% paired bootstrap over eval families (P5) and
95% delete-one-block jackknife over 32 blocks of families (P6). The P6 dot products and I use all families of a
cell, so the primary-cell rows include `select` and the pilot's 1024 families. The decoder is scored on `eval`
families only.

The patches are as follows:

- **Residual patch.** Replaces the residual stream entering layer l at one position with the residual from the other
  source condition (B↔C) of the same family.
- **Per-head value patch.** Replaces only head h's contribution read from the source position at the query
  (A[q,s]·v[s]) with the donor's.
- **Edge knockout.** Removes that contribution entirely. Δ is measured with and without it, in match and in control.
- **Previous-token test.** Swaps the source-position residual, or one head's output there, between the match and
  control prompts of a family. These prompts share the source token but differ in the preceding key, so whatever
  moves the margin is information about the key. Its size is the transfer K, in logits.

P6 runs at all 154 checkpoints. It compares a set of dot products, all position-centred and normalised as in
Cagnetta and Acevedo, between the query site resid_post_3 and earlier positions:

- **Fixed-lag average.** Pooled over the seven distance cells at τ = d, so in only one cell of seven does the lag land
  on the source.
- **Source-aligned c(d).** Restricted to that cell.
- **Paired-difference alignment.** Uses the difference between the source-C and source-B prompts at both the query
  and the source. The shared key token cancels in this difference, so it is the dot-product measure that can speak
  to the source's identity.
- **Cross-layer versions.** The source side is read at resid_post_2.

P6 also includes a ridge decoder from the query activation to the source token's unembedding vector. It is fit on
`select` tokens and evaluated as two-way B-versus-C accuracy on tokens it never saw. Lag-based measures are reported
as their change since step 0, because match and control already differ at random weights (the query token sits at a
different key in each).

## Where the source becomes causally useful

### The pathway runs through layer 3 attention reading the source position

The residual patch at the source carries the full effect into layers 0 through 3. Entering layer 4, its match minus
control is 3–11% of I at most checkpoints from 1000 on (0.65 logits of 12.8 at step 1000 on the random cell, 1.58 of
18.0 at step 143000 on the natural cell). At step 64000 it is 19% (random) and 28% (natural). It is essentially
zero from layer 5. So most of the source's effect has left the source position by the end of layer 3, with layer
4 reading a further share, largest at step 64000. The
all-heads source-to-query value patch at layer 3 accounts for most of Δmatch: 12.0 of 13.0 logits at step 1000 and
9.1 of 10.4 at step 143000 (random cell). The same patch in control prompts is at most 0.30 logits (0.55 on the
natural cell). ℓ* = 3 by the pre-registered rule in all four cells, matching the light patches of `pythia70m-main`.

### Copying heads (criterion 1)

A head joins the copying set H_t at a checkpoint if two conditions both hold:

- its source-to-query value patch, match minus control, is at least 0.5 logits with an interval excluding 0;
- knocking out its source-to-query edge lowers Δmatch more than Δcontrol, by at least 0.5 logits, with an interval
  excluding 0.

H_t is empty at steps 0 to 512 and non-empty at every P5 checkpoint from 1000 on (eight checkpoints), in both cells, so "copying passes
through H_t" holds from 1000 on and "distributed over heads" holds nowhere.

| step | H_t, random cell | share of layer-3 value patch | share of Δmatch | H_t, natural cell | share of Δmatch |
|---|---|---|---|---|---|
| 1000 | L3H1, L3H6, L4H6 | 0.97 | 0.94 | L3H1, L3H6, L4H6 | 0.91 |
| 2000 | L3H0, L3H1, L3H6 | 0.95 | 0.87 | L3H0, L3H1, L3H6, L4H6 | 0.84 |
| 4000 | L3H0, L3H1, L3H5, L3H6 | 0.96 | 0.84 | L3H0, L3H1, L3H5, L3H6 | 0.78 |
| 16000 | L3H0, L3H1, L3H5, L3H6 | 0.97 | 0.81 | L3H0, L3H1, L3H5, L3H6, L4H7 | 0.77 |
| 64000 | L3H5, L3H6, L4H7 | 0.88 | 0.70 | L3H5, L3H6, L4H4, L4H7 | 0.75 |
| 143000 | L3H1, L3H3, L3H5, L3H6 | 0.90 | 0.77 | L3H1, L3H3, L3H5, L3H6, L4H7 | 0.79 |

The set changes over training while staying small and mostly inside layer 3. At step 1000, L3H6 and L3H1 carry
nearly all of the copy. L3H5 joins from step 3000 and is the largest head at step 64000 (3.5 logits, random cell). L3H3
qualifies only at step 143000, where its value-patch onset falls (64000–143000). At step 143000, L3H5, L3H6 and
L3H3 are comparable on the random cell (2.5, 2.2 and 2.1 logits), while L3H3 is the largest on the natural cell
(5.5). The two cells differ mainly in the layer-4 heads. On the random cell their value patches sit just above the
0.5-logit cutoff (0.53–0.62). On the natural cell L4H7 grows to 2.4 logits at step 64000, so late in training a
layer-4 head also reads the source there. The H_t shares for 3000 and 8000 are in `onsets.json`. The
individual heads' onsets are not all in the 512–1000 gap: L3H0's value patch reaches half its maximum at 1000–2000,
L3H5's starts at 2000–3000 and L3H3's at 64000–143000. The middle panel of figure (c) shows the per-head value patches and knockouts over checkpoints.

### The source position must know its preceding token (criterion 2)

Swapping the source-position residual between match and control prompts transfers the key information. The
transfer K is exactly 0 at layer 0, since both prompts have the same source token, and 0.05 logits entering
layer 2 at step 1000 (0.45 at step 143000). Entering layer 3 it is 10.8 logits [10.6, 10.9] at step 1000 and 8.7 [8.6, 8.9] at step 143000. K is at
least 6.0 logits at every P5 checkpoint from I's half-rise on, so criterion 2 is supported. The key information is
written into the source position by layer 2.

L2H1 writes most of it. Its per-head source-position patch transfers K = 8.15 [8.02, 8.27] at step 1000 and 7.46
[7.33, 7.59] at step 143000. Its source-key-to-source edge patch transfers the same amount, so it reads the key
from the preceding position, and it passes both tests at every P5 checkpoint from 1000 on. L2H7 has much
smaller K: 2.03 at step 1000, falling to 0.38 [0.36, 0.40] at step 64000 and 0.51 [0.49, 0.53] at step 143000.
Criterion 2 asks for K ≥ 0.5 at every checkpoint from I's half-rise on, so on the primary cell L2H7 does not
qualify as a previous-token head. On the natural cell it does (K ≥ 0.91 throughout), and there L2H1's K grows to
12.4 at step 143000.

### Position specificity (criterion 3, reported)

The effect is specific to the source position:

- **Mid-filler patch.** Swapping the residual at a filler position between source and query moves match minus
  control by at most 0.0005 logits (match alone by at most 0.0024) in the decoy-first cells, and by at most 0.0008
  (0.0030) in the source-first cells, at every layer and checkpoint.
- **Decoy patches.** In the source-first cells, patches at the decoy key and decoy value (which sit between source
  and query there) move match minus control by at most 0.07 logits, against 6.8–17.6 logits at the source (layers 0 to 3, steps
  from 1000 on).
- **Shuffled donor.** A source residual from an unrelated family transfers half the paired effect (6.5 of 13.0
  logits at step 1000 and 5.2 of 10.4 at step 143000, random cell). That fits removing the recipient's source
  token without supplying the other one.

## What aligning by the source reveals (criterion 4)

The table gives match minus control for the primary random cell, with lag-based measures as their change since
step 0. "Extreme" is the sign of the largest deviation, which the onset rule uses. Per-band tables for both fillers
are in [tables.md](tables.md). The 16–32 band includes the d = 32 cell, which is inside P5's `select` split and the
pilot. The primary-cell dot products use all 8192 families, so they also include `select` and the pilot; only the
decoder row is eval-only.

| measure (match − control) | step 1000 | step 143000 | extreme | onset | half-rise |
|---|---|---|---|---|---|
| I (logits) | 12.7 [12.5, 12.9] | 9.70 [9.58, 9.83] | + | 512–1000 | 512–1000 |
| decoder accuracy, unseen tokens | 0.454 [0.448, 0.460] | 0.408 [0.402, 0.415] | + | 512–1000 | 512–1000 |
| paired-difference alignment | −0.0093 [−0.0116, −0.0070] | 0.038 [0.020, 0.056] | + | 71000–72000 | 114000–115000 |
| paired-difference, cross-layer | −0.0012 [−0.0024, 0.0001] | 0.015 [−0.004, 0.033] | + | 116000–117000 | 116000–117000 |
| source-aligned c(d) | 0.0317 [0.0304, 0.0330] | 0.034 [0.026, 0.041] | + | 256–512 | 1000–2000 |
| cross-layer c | 0.0187 [0.0173, 0.0201] | 0.026 [0.019, 0.033] | + | 256–512 | 3000–4000 |

### The decoder rises with I and adds no timing information

At step 1000 the decoder reads the source token at the query with 95% two-way accuracy on tokens it was never fit
on, against 0.50–0.53 in control prompts at d ≥ 16. Its onset and half-rise intervals equal I's and the layer-3
value patch's (512–1000) in every band and both fillers. At d ≤ 8 control prompts also reach 0.64 on average (up to
0.80 at d = 2), because a nearby source token is readable at the query without copying; match minus control removes that. The decoder confirms that
source identity reaches the query when the copy appears. It does not say anything about timing beyond what I
already shows.

### The paired-difference alignment is negative when the copy appears

At step 1000 the paired-difference alignment in match prompts is *below* control at d ≤ 8 (−0.054), at 16–32 (−0.022)
and in the primary cell (−0.009), with intervals excluding 0. The natural filler shows the same thing (−0.043, −0.029,
−0.013). At d ≥ 64 it is null at step 1000 on both fillers. It turns positive later. In the primary cell that
happens at 71000–72000 on random filler and at 4000–5000 on natural filler. At natural d ≤ 8 it is still negative
at step 143000 (−0.0065 [−0.0115, −0.0015]). The cross-layer version is negative at step 1000 in the same places,
except the random primary cell, where its interval includes 0 (−0.0012 [−0.0024, 0.0001]). By step 143000 it is
comparable in size to the same-layer version.

The dip starts at step 512, when I is 0.02 logits, so the copy has barely begun. At step 512, both paired-difference
measures are already below control at every d ≥ 16 unit, on both fillers (−0.001 to −0.005 since step 0, intervals
excluding 0). On natural filler, the cross-layer version's extreme is this negative dip, so its onset falls at
256–512 in the primary cell and the 16–32 band, one released interval before I's.

By the pre-registered rule, aligning by the source reveals something in three ways. First, the paired-difference
alignment's onset or half-rise differs from I's by many released intervals in the 16–32 band and the primary cell,
on both fillers. Second, at natural d ≥ 64 its negative extreme has onset 1000–2000, one interval after I's. Third,
on natural filler the cross-layer version's onset comes one interval before I's. At d ≤ 8 the onset interval
coincides with I's, but there the extreme is the negative dip itself.

The finding is that the copy at the query is anti-aligned with the source position's own C-minus-B direction at
first, while a readout toward the unembedding finds it easily. One reading, which this run does not test, is that the layer-3
heads' OV circuits write the source token in an output-like subspace. Meanwhile they take over attention that would
otherwise mix the source's own representation into the query, as it does in control prompts. That would explain why
the source's direction is *less* present in match than in control at onset.

### The fixed-lag average is the source-aligned value, diluted

The pooled fixed-lag value at τ = d has the source-aligned row in one of seven distance cells. Under pure dilution,
its match minus control should be about the aligned value over 7. The pre-registered test is the jackknifed
difference between the two.

| band | random, step 1000 | random, step 143000 | natural, step 1000 | natural, step 143000 |
|---|---|---|---|---|
| d ≤ 8 | +0.0016 [0.0011, 0.0020] | −0.0020 [−0.0063, 0.0023] | +0.0007 [0.0002, 0.0013] | +0.0018 [−0.0006, 0.0043] |
| 16 ≤ d ≤ 32 | +0.0007 [0.0001, 0.0013] | +0.0036 [−0.0011, 0.0082] | −0.0006 [−0.0012, −0.00003] | −0.0011 [−0.0032, 0.0010] |
| d ≥ 64 | +0.0007 [0.0001, 0.0012] | −0.0012 [−0.0061, 0.0037] | +0.0005 [−0.0004, 0.0014] | −0.0015 [−0.0033, 0.0004] |

At step 143000 no band departs from dilution on either filler, so the fixed-lag average contains the source-aligned
structure diluted. The intervals there are ±0.002 to ±0.005, about the size of the pooled values themselves
(0.0035–0.0106), so this null has little power. At step 1000, five of six intervals exclude 0, three of them only
barely. The departures are small (0.0006–0.0016, against pooled values of about 0.005), and their sign is not consistent between fillers in the 16–32 band. So there
is an extra fixed-lag component at the time of the copy, but I can't say what it is. This changes little in
practice: under criterion 4 both the fixed-lag value and c(d) count as key-token evidence, so the average loses
what c(d) has, and c(d) lacks the source identity.

### Key-token measures pass the onset threshold at step 512 (descriptive)

In the primary cells and in most bands, c(d) and its cross-layer version pass the 10% threshold at step 512, one
released interval before I (the random 16–32 band is the exception). Step 512 is not a clean "before" point,
though. There the causal key transfer into layer 3 is 0.019 logits [0.017, 0.021] and I is 0.020: both are non-zero,
but tiny. The key-cancelling paired-difference measures have also started to move (previous section). So every
signal shows a first weak trace at step 512. The dot products cross 10% of their maximum there because their
maximum is reached early, while I's maximum is 12.8 logits. This is a description and not a claim that the
previous-token step precedes copying, because the onset rule favours series whose early values are a large
fraction of their peak.

### The marginal spectrum

The comparison with the marginal spectrum uses `pythia70m-main`'s fixed participation-ratio readout and is not
re-tested here, as pre-registered. That run's summary did not exist when this write-up was made, so
`onsets.json` has no `main` block yet. Rerunning `patch.onsets` with `--main` adds it.

## Checks

All pre-registered exact checks pass:

- **Exact identities.** On the main run's raw outputs, at all 12 P5 checkpoints and all four cells, the source patch
  at layer 0 equals Δ and the query patch at layer 6 transfers Δ (largest error 0). B↔C patches before the source
  are exactly 0 (pre-decoy filler, decoy key, decoy value and source key in decoy-first cells; filler and source key
  in source-first cells), and the match↔control source patch at layer 0 is exactly 0.
- **Model-based checks.** The pilot ran self-patch = 0, per-head patches equal to W_O residual patches (at most
  8.2e-7 in float64) and the P6 identities at steps 0, 1000 and 143000, with the same code hashes as this run. All
  127 checks in its log pass.
- **Head-sum vs all-heads.** At layer 3, the sum of single-head value patches is 98.6% of the all-heads patch at
  step 1000 and 96.9% at step 143000 (random cell), and 97.9% and 92.1% (natural cell), pooled over all families (eval only: 98.5, 96.8, 97.8
  and 92.0%). The gap is the interaction
  between heads through the nonlinear readout.
- **Shuffled-label decoder.** Its largest deviation from 0.5 over all checkpoints, sites and conditions is 0.047 for
  the bands and primary cells (0.049 for the individual distance cells). Its intervals exclude 0.5 in 5–14% of cases, more than the nominal 5%. The jackknife resamples evaluation blocks, but
  not the one label permutation, so it understates the decoder's spread under shuffling. The spread is small next
  to the effects (0.26–0.48).
- **Decoder at step 0.** The unembedding-target decoder is at 0.500 ± 0.003 at every site. The secondary
  embedding-target decoder reads 0.50–0.54 at sites after layer 0, and exactly 0.5 at the embedding. The same excess
  appears in control prompts (match minus control within ±0.008, with 59 of 64 intervals including 0). So at random
  weights, near-uniform attention mixes a share of the source embedding into the query, and an embedding-target
  readout picks it up. No token identity leaks through the query token itself or through the labels, and the excess
  cancels in every match-minus-control comparison.

## Limits

The 512-to-1000 gap is the largest limit. The aggregate copying patch, the previous-token head, the decoder and I
all switch on between those two released checkpoints, so this run supports co-occurrence and nothing about their order. The
dense replica with checkpoints inside that window is where the order can be tested; the runners take `--source` for
it. The previous-token and copying claims rest on patching match against control and B against C on synthetic
prompts with one source per prompt. Heads near the 0.5-logit cutoffs are labelled by the threshold. These are L2H7 late in training and the
random cell's layer-4 copying heads. Everything here is one model, pythia-70m.

## Files

| file | contents |
|---|---|
| `summary/p5_summary.npz`, `summary/p5_selection.json` | P5 effects per cell, split, patch group and checkpoint, as [estimate, lo, hi]; ℓ*, candidate heads, coarse onsets |
| `summary/p6_series_{random,natural}.npz`, `summary/p6_series_since0_*.npz`, `summary/p6_curves.npz` | P6 series per distance unit, site and checkpoint; since-step-0 versions; full lag curves at selected steps |
| [`../../results/patch/onsets.json`](../../results/patch/onsets.json) | onset table, head sets H_t and P_t, dilution tests (`python -m patch.onsets`) |
| [tables.md](tables.md), `tables.py` | criterion-4 tables generated from `onsets.json` |
| [exact_checks.json](exact_checks.json), `exact_checks.py` | exact checks on the main run's raw outputs |
| [`../../figures/fig_patching_pythia70m.png`](../../figures/fig_patching_pythia70m.png) | (a) residual patch by position and layer; (b) per-head maps at steps 1000 and 143000; (c) pathway patches over checkpoints |
| [`../../figures/fig_lag_vs_source_pythia70m.png`](../../figures/fig_lag_vs_source_pythia70m.png), `_natural` | per distance band over 154 checkpoints: I, fixed-lag average with its dilution line, c(d), paired-difference alignment, decoder, value patch |
| `run_queue.sh`, `run_queue.log`, `queue_slot*.log`, `analyze_*.log`, `code_sha256.txt`, `pip_freeze.txt` | how the run was executed |

Code: `induction/patch/`. Figures: `../.venv/bin/python -m patch.plot --p5 experiments/patch70m-main/summary --p6
experiments/patch70m-main/summary --out figures` from `induction/`.
