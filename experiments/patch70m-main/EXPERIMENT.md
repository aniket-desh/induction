---
name: patch70m-main
title: Full patching (P5) at 12 checkpoints and lag versus source alignment (P6) at all 154 checkpoints of pythia-70m
status: done
gpu: NVIDIA H100 80GB HBM3,NVIDIA H200
count: 8
min_gpu_gb: 40
hours: 5
budget_usd: 200
disk_gb: 300
data:
secrets:
approved_utc: 2026-12-02T01:50:16Z
result: supported
finished_utc: 2026-12-02T04:36:19Z
writeup: induction/experiments/patch70m-main/README.md
---

# Full patching (P5) at 12 checkpoints and lag versus source alignment (P6) at all 154 checkpoints of pythia-70m

## Question

Brief §3 and §4, PLAN.md P5 and P6, on `EleutherAI/pythia-70m`:

1. **Where does the source become causally useful?** The light patches of `pythia70m-main` and the pilots show that
   the source token's effect on the query passes through attention in layer 3 reading the source position. Which
   heads carry it, what they read, and what must earlier layers have written at the source position (information
   about the preceding token) for those heads to find it? A localisation claim needs a source- or pathway-specific
   intervention that affects match prompts more than the lag-matched control.
2. **Does aligning by the source reveal anything that the fixed-lag average or the marginal spectrum misses?**
   Over all 154 checkpoints, in distance bands: the ordinary position-centred autocorrelation anchored at the query
   (and its average over the distance sweep), the source-aligned centred dot product and its cross-layer and
   paired-difference versions, a held-out decoder of the source token from the query activation, and the causal
   patch effects, compared with the plan's onset rule.

## Hypothesis

No direction is assumed for the alignment measures. Expected from the pilots: the copying pathway runs through a
small number of layer-3 heads that read the source position, and the source position carries key information
written by an earlier-layer head; decodability of the source token at the query appears with I. What would count
against each reading is in "Success and failure criteria".

## Method

Code: `induction/patch/` (module docstrings give every equation; `README.md` the outputs), importing
`induction/pythia/` unchanged. Pilot `patch-pilot` (2026-12-02): 127/127 exact checks pass after two amendments
(a wrong analytic reference at τ = 0, and a float32 tolerance for the W_O identity at step 143000, which holds to
5e-7 in float64); timings below.

- **Model and checkpoints:** `EleutherAI/pythia-70m` from the Hub, commit hash per revision in each `info.json`;
  float32, TF32 off. P5 at the 12 checkpoints fixed in PLAN.md P5 (0, 128, 256, 512, 1000, 2000, 3000, 4000, 8000,
  16000, 64000, 143000); P6 at all 154 checkpoints.
- **Prompts:** the committed manifest `induction/results/pythia/manifest/` (SHA-256 in `SHA256SUMS`), as in
  `pythia70m-main`. Six prompts per family (match-B/C, control-B/C, norepeat-B/C). `select` = first 25% of the
  families used in a cell, `eval` = the rest.
- **P5 cells:** the two decoy-first primary cells (d = 32, query 128) at 8192 families, and the two source-first
  d = 32 cells at their 1024 families. In decoy-first cells every position before the source is identical in the B
  and C prompts, so B↔C patches at the decoy pair are exact nulls (code checks only); in source-first cells the
  decoy pair lies between source and query, so the brief's decoy patches carry information there.
- **P5 patches** (all in `patch/p5.py`; every prompt is a recipient, both directions averaged with signs so positive
  = toward the donor's source token; raw logit effects on m = logit_C − logit_B):
  - residual patches at a pre-decoy filler, decoy key, decoy value, source key, source, mid filler and query,
    resid_pre.l for l = 0..6 (the query patch at l = 6 is the positive control);
  - shuffled-donor control: the source residual from another family's prompt (another source token);
  - per-head output (z before W_O) patch at the query, 48 heads;
  - per-head and all-heads source→query value patch (the query reads the donor's value at the source through its
    own attention) and source→query edge knockout (the edge's contribution removed);
  - key information at the source, donors from the other key condition with the same source token (match↔control):
    residual at the source and at the source key per layer, per-head output at the source, and per-head
    source-key→source edge patch. Read out as the transfer K = (change of Δcontrol − change of Δmatch) / 2;
  - the same patches on control and norepeat prompts; attention probabilities q→s and s→sk (descriptive only).
- **P6** (`patch/p6.py`), at every checkpoint: for the 14 decoy-first query-128 distance cells (d ∈ {2, 4, 8, 16, 32,
  64, 120} × random/natural filler, first 1024 families each) and the two primary cells (8192 families), per
  condition and site (resid_pre_0, resid_post_0..5, ln_final): c_l(τ) = E[φ_{q−τ}·φ_q] with per-position centring
  and unit mean squared norm (Cagnetta & Acevedo Eq. 1), every lag; the fixed-lag average (rows of the seven
  distance cells of a filler pooled); the source-aligned c_l(d), its cross-layer matrix, and the paired-difference
  (C prompt − B prompt) versions, which remove what the two prompts share, including the key token that a
  previous-token head copies into the source position and that equals the query token in match only; the ridge
  decoder from the query activation to the source token's unembedding vector (secondary: embedding vector), fit on
  `select`, alpha by 2-fold CV on `select`, scored as two-way B-vs-C accuracy on `eval` families whose B and C
  never occur as fit targets, identical procedure per condition, plus a label-shuffled refit; behaviour and the
  light patches (source residual, source→query value patch per layer) on the distance cells.
- **Analysis on the worker:** `patch.analyze_p5` (paired bootstrap over families, 10 000 resamples, same indices
  at every step; 95% percentile intervals; select and eval separately; recovery fractions only where Δ's interval
  excludes 0 and its mean exceeds 0.5 logits) and `patch.analyze_p6` (delete-one-block jackknife over 32 blocks of
  families, blocks paired across conditions and distance cells; distance bands d ≤ 8, 16–32, ≥ 64 as equal-weight
  means over their cells).
- **On the coordinator afterwards:** the onset table (`patch/onsets.py`, the plan's onset rule applied identically to
  every series, joined with I, the light patches and the spectra from `pythia70m-main`), the figures
  `induction/figures/fig_patching_pythia70m.{png,pdf}` and `fig_lag_vs_source_pythia70m.{png,pdf}`, the write-up.

## Fixed analysis choices

- **Primary cell** for P5 claims: `random_decoy-first_q128_d32`; `natural_decoy-first_q128_d32` is the replication.
- **ℓ\***: the layer maximising the all-heads source→query value patch (match − control) at step 143000 on `select`
  (PLAN.md P4's rule, applied to this run's own data; cross-checked against `pythia70m-main`'s ℓ*).
- **Candidate copying heads:** for reference steps 1000 and 143000, every head whose per-head query-output patch
  (match − control) on `select` is at least 20% of the largest head's; the union over the two steps.
- **Candidate previous-token heads:** the same rule on the per-head source-position transfer K, layers < ℓ*.
- **I for the onset comparisons:** the P6 primary-cell series (random filler, 8192 families, all 154 checkpoints);
  `pythia70m-main`'s I and the coarse 12-step P5 series are reported beside it. "From I's half-rise on" in
  criteria 1 and 2 means every P5 checkpoint at or after the later end of that series' half-rise interval.
- **Lag-based measures are read as their change since step 0** (θ(t) − θ(0), jackknifed on the differenced block
  replicates; the same families at every checkpoint): c_l(d), the paired-difference alignment, the cross-layer
  versions, the integrated autocorrelation and the fixed-lag average. The pilot shows why: the fixed-lag and
  integrated measures already differ between match and control at random weights (pooled c at τ = d, d ≥ 64:
  −0.0066, interval −0.0078 to −0.0054), because the query token sits at the source key in match and at the decoy
  key in control. Raw values are in the summaries too.
- **P6 sites:** query site resid_post_{ℓ*} (the residual after the copying layer); source site for cross-layer
  measures resid_post_{ℓ*−1} (= resid_pre.ℓ*, what layer ℓ* reads). Every site is in the summaries and figures.
- **Onset rule** (PLAN.md P2), identical for every series: with x_max the largest checkpoint mean (after a sign flip
  if the extreme is negative), the onset interval runs from the last checkpoint before the passing run that ends at
  the peak to its first checkpoint, passing = mean ≥ 0.1·x_max and the 95% interval excludes 0; half-rise with 0.5.
  Applied to match − control (and match − norepeat) of every measure, and to match accuracy − 0.5 for the decoder.
  Two changes whose intervals overlap are reported as unordered; nothing between released checkpoints is resolved.
- The pilot's 1024 families are inside `select` of the primary cells (first 2048 of 8192); no `eval` family was seen.
  The d = 32 distance cell (and so the 16–32 band) is the primary cell's first 1024 families, inside P5's `select`
  (where ℓ* is chosen) and seen in the pilot; the write-up says so wherever that band is reported.

## Inputs

The committed manifest (in the code tree) and 154 Hub revisions of `EleutherAI/pythia-70m` (282 MB each,
downloaded to a temp dir per task and deleted after loading). Nothing from the global volume.

## Commands

```bash
set -euo pipefail
E=$PWD/$EXP_DIR
cd induction
pip install -q --break-system-packages -r pythia/requirements.txt
pip freeze > $E/pip_freeze.txt
nvidia-smi > $E/nvidia_smi.txt
sha256sum patch/*.py pythia/*.py > $E/code_sha256.txt
NG=$(nvidia-smi -L | wc -l)
# one retry of failed tasks after every slot has exited, then the analysis runs on whatever finished
bash $E/run_queue.sh $E $NG EleutherAI/pythia-70m runs/patch70m-main 2>&1 | tee $E/run_queue.log \
  || { rm -rf runs/patch70m-main/claims; bash $E/run_queue.sh $E $NG EleutherAI/pythia-70m runs/patch70m-main 2>&1 \
       | tee $E/run_queue_retry.log; } || true
python3 -c "
import os; from pythia.common import checkpoint_steps
p5 = [0, 128, 256, 512, 1000, 2000, 3000, 4000, 8000, 16000, 64000, 143000]
miss = [f'p5_{s}' for s in p5 if not os.path.exists(f'runs/patch70m-main/p5/step{s}/DONE')] + \
       [f'p6_{s}' for s in checkpoint_steps() if not os.path.exists(f'runs/patch70m-main/p6/step{s}/DONE')]
open('$E/missing_checkpoints.txt', 'w').write('\n'.join(miss) + '\n'); print('missing:', miss)"
python3 -m patch.analyze_p5 --run runs/patch70m-main/p5 --out $E/summary --gpu 1 2>&1 | tee $E/analyze_p5.log
python3 -m patch.analyze_p6 --run runs/patch70m-main/p6 --out $E/summary 2>&1 | tee $E/analyze_p6.log
du -sh runs/patch70m-main/* > $E/output_size.txt
```

`run_queue.sh` starts one loop per GPU; each loop claims the next unclaimed task (one stage at one checkpoint) by
an atomic `mkdir`, P5 tasks first (they are long), then P6 tasks with steps ≤ 10000 first, and runs
`python -m patch.run` for it. A finished checkpoint has `DONE`; a failed task is logged to `queue_failed.txt` and
the loop continues; the script exits nonzero unless all 12 + 154 checkpoints are done, in which case the command
block clears the claims and reruns the queue once, lists any checkpoint still missing in
`missing_checkpoints.txt`, and runs the analysis on the finished checkpoints.

## Expected outputs

- `$EXP_DIR/summary/`: `p5_summary.npz`, `p5_selection.json` (ℓ*, candidate heads, coarse onsets, head-sum check),
  `p6_series_{random,natural}.npz`, `p6_series_since0_{random,natural}.npz`, `p6_curves.npz` (each asserted under
  20 MB); `missing_checkpoints.txt`; logs; code hashes.
- `induction/runs/patch70m-main/p5/step*/p5_<cell>.npz` (about 185 MB per checkpoint, 2.2 GB in total) and
  `runs/patch70m-main/p6/step*/p6.npz` (39 MB per checkpoint, 6 GB in total), with `info.json`; a data folder.

## Controls

- **Lag-matched distractor:** control prompts (same positions, lag and token swap; the source follows a key that
  does not match the query). Every effect is reported for match, control and match − control.
- **Norepeat** prompts (query token new in context): recency and unigram reference.
- **Exact nulls built in:** B↔C patches at positions before the source are 0; the source residual patch at layer 0
  equals Δ; the match↔control source patch at layer 0 is 0; the decoder at `resid_pre_0` is exactly 0.5 (the B and
  C prompts' query activations are identical there). Checked in the pilot; the summaries let them be re-verified.
- **Shuffled donor** at the source, **mid filler** patch (an intervening position), **query** patch at layer 6
  (positive control: transfers the answer by construction), **label-shuffled decoder** (should be 0.5), decoder at
  **step 0** (random weights: 0.50 in the pilot for the unembedding target).
- **Head sum versus all heads:** reported per layer and checkpoint (they agree only to first order).

## Success and failure criteria

The run succeeds if all 12 P5 and 154 P6 checkpoints finish and the summaries are produced; missing checkpoints are
listed and the analysis runs without them. Scientific readings, decided now (on `eval`, primary cell; the natural
cell is reported beside it as a replication):

1. **Copying heads, per head and per checkpoint.** At each P5 checkpoint, head h is in the copying set H_t if its
   source→query value patch (match − control) is at least 0.5 logits with an interval excluding 0, **and** knocking
   out its source→query edge lowers Δmatch more than Δcontrol (knockout change of Δ, match − control, at most −0.5
   logits, interval excluding 0). Reported: H_t at every checkpoint, with its summed share of the all-heads value
   patch of layer ℓ* and of Δmatch. "The copying passes through heads H_t" is claimed at each checkpoint where H_t
   is non-empty; whether H_t is the same across checkpoints is a separate, reported observation (the pilot
   suggests it changes between steps 1000 and 143000). "Distributed over heads" is said only where H_t is empty.
   The candidate-head rule above only orders the heads in the figures.
2. **Previous-token information at the source.** "The source position must know its preceding token" is supported
   if the match↔control residual patch at the source at layer ℓ* transfers K ≥ 0.5 logits with an interval
   excluding 0 at step 143000 and from I's half-rise on, and K at layer 0 is 0. A candidate previous-token head is
   called one if its per-head source-position patch transfers K ≥ 0.5 logits (interval excluding 0) at the same
   checkpoints **and** its source-key→source edge patch does too (it reads the key from the preceding position).
   K and its interval are reported next to every label, because a head near the cutoff (L2H7 in the pilot at step
   143000: K = 0.50) is labelled by noise; the claim is worded around the heads with K far above it.
3. **Position specificity.** Reported, not tested: the mid-filler residual patch against the source patch at each
   layer; the shuffled-donor patch against the paired patch; the decoy patches in the source-first cells.
4. **Lag versus source alignment.** What each measure can speak to is fixed now. The plain centred dot product
   at the source, c(d), and its cross-layer version measure, in match − control, mostly the key token that a
   previous-token head copies into the source position and that equals the query token in match only: they are
   evidence about the previous-token step, not about the source's identity reaching the query. Only the
   paired-difference alignment (same layer and cross-layer) and the decoder speak to the source token's identity
   at the query. For every measure (pooled fixed-lag c at τ = d, integrated autocorrelation, c(d), cross-layer,
   paired-difference versions, decoder, causal value patch at ℓ*, I), per distance band and for the primary cell,
   the readings are limited to: match − control (and match − norepeat) with its interval at step 1000 and at step
   143000 (lag-based measures as change since step 0), and the onset and half-rise intervals. The pooled fixed-lag
   value at τ = d contains the source-aligned value in one of seven distance cells' rows, so its expected match −
   control under pure dilution is approximately the aligned value divided by 7 (approximately, because the pooled
   rows are centred and scaled with pooled moments). The test is the jackknifed since-step-0 difference
   (pooled m − c) − (aligned m − c)/7 per band at steps 1000 and 143000 (same blocks for both terms): an interval
   that clearly excludes 0 is called a departure from the approximate dilution null; otherwise the fixed-lag
   average contains the source-aligned structure, diluted. Interval-versus-interval comparisons between the pooled
   and aligned series are not used, because the aligned series has more power by construction. "Aligning by the
   source reveals something" is claimed for a source-identity measure (paired-difference alignment, decoder)
   whose onset or half-rise interval differs from I's by at least one released checkpoint interval, or for a
   departure from the dilution null; onset differences against the pooled fixed-lag series are reported as
   descriptive only (the onset rule's interval condition favours the higher-powered series).
   The marginal-spectrum comparison uses `pythia70m-main`'s fixed readout (relative PR difference at its panel-C
   site) and is not re-tested here. Null results are reported as nulls with their intervals.

## Time and cost

Measured in `patch-pilot` on one H100 (one process): P6 194–202 s per checkpoint at full counts (14 distance cells
at 1024 families with light patches, two primary cells at 8192 families), so 154 checkpoints = 8.4 GPU-hours. P5:
162 s per cell and checkpoint at 1024 families (every group, 322 patched forwards), so a full P5 checkpoint (two
primary cells at 8192 families and two source-first cells at 1024) takes about 2 × 8 × 162 + 2 × 162 ≈ 2900 s, and
12 checkpoints 9.7 GPU-hours. Total 18.1 GPU-hours; with 8 GPUs and the queue (P5 tasks first, so the last task to
start is a short P6 one) about 2.4 h of compute plus 15 min setup and 20 min analysis and publishing, about 3 h;
cap 5 h. 8 × H100 at $3–4.4/h = $24–35/h: expected about $100, worst case at the cap $176, under the $200 budget. Peak GPU memory per process about 12 GB (pilot), one process per GPU. Threads:
`ORCH_CPUS / 8` per process.

Timing check on the worker: the first round of P5 tasks logs its seconds per checkpoint. If it is more than 1.5×
the pilot's per-family rate, nothing changes as long as the projected finish is inside 4 h; otherwise the P6 tasks
for steps > 10000 not yet started are moved to a second worker (an amendment, listing exact steps).

## If something fails

- P6 step 0 is required: every since-step-0 reading and the dilution test depend on it (it is the first P6 task
  in the queue and covered by the retry). If it is still missing after the retry, it is run on a new worker before
  any analysis is reported; `onsets.py` falls back to raw values with a warning meanwhile.
- A task fails (download, error): logged; the queue continues. After the queue ends, rerun `run_queue.sh` once
  (it only does checkpoints without `DONE`; remove stale `claims/` entries of failed tasks first). A checkpoint
  still missing is listed under Amendments and the analysis runs without it.
- Out of GPU memory: lower `--bs_p5` / `--bs_p6` (an amendment).
- At the cap: the worker publishes what is on disk; each checkpoint is complete once `DONE` exists. The missing
  checkpoints are run on a second worker with exactly those steps, and the analysis then runs over the collected
  per-checkpoint files.
- Fewer than 8 GPUs in stock: launch with 4 (an amendment) and a 7 h cap; the queue takes one slot per GPU
  (`NSLOTS` = `nvidia-smi -L | wc -l`).

## Fixed rules

- The manifest, family counts (8192 primary / 1024 other), the select/eval split, the checkpoint lists.
- The fixed analysis choices and success criteria above. Anything chosen after seeing results is an amendment and
  marked exploratory in the write-up.
- Float32 with TF32 off.

## Questions asked before launch

None: the user's brief gives the design and a standing go-ahead for every experiment in it with no compute cap
(PLAN.md ground rule 2).

## Review

Experiment-reviewer (2026-12-02): no P0, three P1, five P2. Changes:
- P1, the lag-versus-source criterion compared a quantity with a diluted, confounded copy of itself, and the
  fixed-lag measures differ between match and control at step 0: lag-based series are read as change since step 0
  (new `p6_series_since0_*`), the 1/7 dilution is the stated null (ratio reported by `patch/onsets.py`), and
  interval readings are limited to steps 1000 and 143000 plus the onset comparison.
- P1, c(d) and cross-layer m − c measure the shared key token: criterion 4 now says only the paired-difference
  measures and the decoder speak to the source's identity reaching the query; c(d) is evidence about the
  previous-token step.
- P1, the copying-head criterion would call a localised effect distributed: applied per head and per checkpoint
  (set H_t with its shares, computed in `patch/onsets.py`); stability of H_t reported separately.
- P2, one failed checkpoint skipped the analysis: one retry with claims cleared, missing checkpoints listed, the
  analysis runs regardless.
- P2, slot count hard-coded: taken from `nvidia-smi -L`.
- P2, previous-token label at the cutoff: K and its interval reported beside every label.
- P2, which I: the P6 primary-cell series, named under fixed analysis choices.
- P2, the d = 32 distance cell lies in P5's `select` and was seen in the pilot: stated.

Re-check (same reviewer): eight of nine fixed; the dilution reading still had no interval and one clause gave the
aligned series a power advantage (P1), and onsets.py needed P6 step 0 (P2). Fixed: `analyze_p6` jackknifes the
since-step-0 difference (pooled m − c) − (aligned m − c)/7 per unit, which is now the only dilution test (the ratio
is descriptive); the power-favoured clause is removed and onset gaps against the pooled series are descriptive;
P6 step 0 is listed as required and `onsets.py` falls back with a warning if it is absent.

## Amendments

Added after seeing results; none changes a criterion, threshold or site:
- `onsets.py` now also records the sign of each series' extreme (`extreme_sign`). The onset rule flips the sign
  of a negative extreme, so without it the onset of a negative dip (the paired-difference alignment at step 1000)
  reads like a rise.
- `exact_checks.py` re-verifies the exact nulls on the main run's raw outputs at all 12 P5 checkpoints and reports
  head-sum vs all-heads (signed B-minus-C over the match prompts) and the decoder's shuffled-label and step-0
  values with their controls. The model-based checks (self-patch, W_O identity, P6 identities) are the pilot's.
- `plot.py` shows all candidate copying heads in panel (c), not the first four (L3H6 had been left out).
- The P5 summary does not store the per-head head-sum, so it comes from `exact_checks.py` rather than
  `p5_selection.json`.

## Outcome

Completed 2026-12-02 04:16 UTC: 12/12 P5 and 154/154 P6 checkpoints, no failures, summaries produced (run
succeeds). Write-up: [README.md](README.md); onset table `results/patch/onsets.json`. On `eval`, primary cell:
1. Supported: H_t is non-empty at every P5 checkpoint from 1000 on, in both cells, and empty at 0-512. It changes
   over training ({L3H1, L3H6, L4H6} at 1000; {L3H1, L3H3, L3H5, L3H6} at 143000) and carries 88-97% of the layer-3
   value patch and 70-94% of Delta_match.
2. Supported: K at resid_pre.3 is >= 6.0 logits at every checkpoint from 1000 on (10.8 at 1000, 8.7 at 143000), and
   K at layer 0 is exactly 0. L2H1 is a previous-token head (K 8.15 / 7.46, with an equal edge patch). L2H7 fails on
   the primary cell (K 0.38 at 64000) and qualifies on the natural cell.
3. Reported: mid filler <= 0.0005 (decoy-first), decoys in source-first cells <= 0.07, shuffled donor about half the
   paired patch.
4. Aligning by the source reveals something, by the pre-registered rule. The paired-difference alignment's onset
   and half-rise differ from I's by many intervals (16-32 band and primary cell, both fillers), because match falls
   below control at the copy's onset (step 1000) and turns positive only later. The decoder's onset equals I's
   (512-1000) everywhere. The fixed-lag average departs from dilution at step 1000 in 5 of 6 bands (small, with an
   inconsistent sign) and in no band at step 143000. Every aggregate causal series and I rise in the same released
   interval (512-1000), so their order is unresolved. The marginal-spectrum comparison awaits pythia70m-main's
   summary.

Cost: 2 h 29 m on 8 x H100, $87.34 (orch estimate; budget $200). Pod finished and deleted.
