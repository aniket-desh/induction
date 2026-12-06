---
name: pythia70m-main
title: Matched induction intervention, marginal spectra and light patching at all 154 Pythia-70m checkpoints
status: done
gpu: NVIDIA H100 80GB HBM3,NVIDIA H200
count: 4
min_gpu_gb: 40
hours: 8
budget_usd: 260
disk_gb: 200
data:
secrets:
approved_utc: 2026-12-02T00:30:28Z
result: supported
finished_utc: 2026-12-02T05:10:21Z
writeup: induction/experiments/pythia70m-main/README.md
---

# Matched induction intervention, marginal spectra and light patching at all 154 Pythia-70m checkpoints

## Question

Across all 154 training checkpoints of `EleutherAI/pythia-70m`, when does key-dependent copying appear on matched
synthetic prompts (I = Δmatch − Δcontrol), and do the marginal covariance spectra of the query-site activations,
computed on exactly the same prompts, change with it? At the same checkpoints, how much of the source token's
effect on the prediction passes through the residual stream at the source, at the query, and through the value the
query reads directly from the source position, in the matching-key condition against the lag-matched distractor?
This is brief §1, §2 (synthetic part) and the P4 part of §3, and it produces figure 1.

## Hypothesis

From the motivating plot and the pilot: I is near 0 at step 0 and rises steeply before step 1000 (the pilot's step
1000 already shows |Δmatch| ≈ 12 logits on the primary cells). Whether the participation ratio of match differs
from control or norepeat, before or after that rise, is the open question; no direction is assumed. Counts against
"copying emerged": an I interval that includes 0 at every checkpoint. Counts against "marginal rank does not
distinguish it": the primary rank readout below (difference in differences of the relative PR difference at
`ln_final` across I's onset, Bonferroni over two references, margin 0.02) passing for either reference.

## Method

Code: `induction/pythia/` (module docstrings give every equation; `README.md` the file formats). The pilot
`pythia70m-pilot` finished on 2026-12-02: all 74 exact checks pass (each block, LN_f and unembedding reproduce
plain HF to 1e-7 relative at steps 0, 1000 and 143000; patch identities exact; B/C swap exact), and its three
checkpoints took 430, 400 and about 410 s on one H100 (see that folder's `checks.json`, `run.log` and Outcome).

- **Checkpoints:** all 154 branches `step0, step1, step2, step4, …, step512, step1000, …, step143000`; each
  revision's Hub commit hash recorded in its `info.json` and in `summary/revisions.json`.
- **Prompts:** the manifest built in `pythia70m-pilot`, committed at `induction/results/pythia/manifest/` (seed
  20261201; pool = held-out frequency ranks [1000, 11000), 10 000 tokens; 40 cells). Pythia-70m (d_model 512)
  uses the first 8192 families of each primary cell (`random_decoy-first_q128_d32`, the primary;
  `natural_decoy-first_q128_d32`, the replication) and all 1024 of every other cell. Six prompts per family
  (match-B/C, control-B/C, norepeat-B/C) of identical length; the same token IDs at every checkpoint.
- **P2 behaviour** at the query of every prompt: m = logit_C − logit_B; per family Δmatch, Δcontrol, Δnorepeat,
  I = Δmatch − Δcontrol, I_norepeat = Δmatch − Δnorepeat; per prompt logits and log-probs of B, C, E, rank of the
  source token, top-1. Copy accuracy as top-1 = source token and as two-way sign(m), chance 0.5.
- **P3 spectra** at the query, 8 sites (`resid_pre_0` = token embedding, `resid_post_0..5` = residual after block l
  before the final LayerNorm, `ln_final` = after the final LayerNorm), per condition with the B and C prompts pooled
  (2 × 8192 rows per condition in a primary cell), covariance in float64 centred over examples: PR, entropy rank,
  total variance, top-1/5/10 eigenvalue fractions, full eigenvalue lists, delete-one-block jackknife over 32 blocks
  of families (every cell), PR at 1/8, 1/4, 1/2 and all families, and PR from unbiased moment estimators.
- **P4 light patching** on all families of the primary cells (select = first 25%, eval = rest), both directions with
  signed effects averaged (positive = toward the donor's source token): residual patch at the source and at the
  query at `resid_pre.l`, l = 0..6, and the source→query value patch for all heads of layer l = 0..5 (the query reads
  the donor's value vector at the source position through the recipient's own attention pattern). The same
  patches on control and norepeat pairs.
- **Saved activations:** only an audit sample, the query sites of the first 256 families of each primary cell at
  every checkpoint (float16, about 4 GB in total). Bulk activations are not kept (coordinator note 002, 2026-12-02):
  later analyses regenerate them on a GPU from the loader and the manifest. Every measurement is kept: per-prompt
  readouts, per-family patch effects, full eigenvalue lists, jackknife replicates of every spectral statistic, the
  sample-count sweep and the unbiased-PR estimates.
- **Analysis on the worker** (`analyze.py`): paired bootstrap over families (10 000 resamples, the same resample
  indices at every checkpoint), 95% percentile intervals for behaviour and patching; jackknife intervals for
  spectra; onset and half-rise intervals by the rule below; small summary files into `$EXP_DIR/summary/`.
- **Figure** (`plot_fig1.py`, on the coordinator from the summary): `induction/figures/fig1_pythia70m.{png,pdf}`
  and the patching heatmaps.

## Fixed analysis choices (from PLAN.md, restated so the driver cannot move them)

- Primary endpoint I on `random_decoy-first_q128_d32`; `natural_decoy-first_q128_d32` is the replication.
- Onset rule (identical for every measurement): x_max = largest checkpoint mean, p its checkpoint; crit(t) = mean ≥
  f·x_max and the 95% interval excludes 0; the interval runs from the last checkpoint before p at which crit fails
  to the first later checkpoint. f = 0.1 onset, f = 0.5 half-rise. A measurement whose extreme is negative is
  sign-flipped first. Always reported as a checkpoint interval.
- Panel C site: `ln_final` (after the final LayerNorm, the input to the unembedding) as primary, with `resid_post_3`
  beside it. Fixed by the coordinator on 2026-12-02 after the three-checkpoint pilot and before the full curves
  existed (PLAN.md P3): at step 143000 the pre-norm residual has PR of 2–4 at several sites because a few very
  large directions dominate it, so the top-eigenvalue fractions are reported next to PR, and every site appears in
  a supplementary figure.
- Panel D: source→query value patch at the layer ℓ* that maximises (match − control) on the select split at step
  143000; plotted on eval, match against control (control = lag-matched distractor: same position, same lag, same
  token swap, after a key that doesn't match the query).
- "Flat" is never asserted bare: for (PR_match − PR_x)/PR_x, x ∈ {control, norepeat}, report the interval at every
  checkpoint, the largest absolute value over training with its interval, and the difference in differences across
  the onset interval of I with its jackknife interval.
- Checkpoints are spaced by a factor of 2 up to step 512 and every 1000 steps after; nothing inside a gap is
  resolved, and two changes in the same gap are reported as unordered.

## Inputs

Precondition, met before approval: the pilot's checks all pass, its three checkpoints finished, and its manifest
is copied to `induction/results/pythia/manifest/` and committed (SHA-256 of each file in
`induction/results/pythia/manifest/SHA256SUMS`).

The committed manifest (`induction/results/pythia/manifest/`, about 20 MB) and the 154 Hub revisions of
`EleutherAI/pythia-70m` (282 MB each, downloaded one at a time per process and deleted after use).

## Commands

```bash
set -euo pipefail
E=$PWD/$EXP_DIR
cd induction
pip install -q --break-system-packages -r pythia/requirements.txt
pip freeze > $E/pip_freeze.txt
nvidia-smi > $E/nvidia_smi.txt
bash $E/run_main.sh $E 4 2>&1 | tee $E/run_main.log
python3 -m pythia.analyze --run runs/pythia70m-main --manifest results/pythia/manifest --out $E/summary \
    --boot_out runs/pythia70m-main/analysis 2>&1 | tee $E/analyze.log
du -sh runs/pythia70m-main > $E/output_size.txt
```

`run_main.sh` starts one `pythia.run` process per GPU slot (no slot or every-position saves: `--slot_steps` is
empty by default; `--n_actq 256`) (`--shard i/N`, `CUDA_VISIBLE_DEVICES` assigned
round-robin, `OMP_NUM_THREADS = ORCH_CPUS / N`), each taking every N-th checkpoint: first its checkpoints at or
below step 4000 and step 143000 (the rise and the panel-D reference), then the rest in coarse-to-fine order so a
partial run still spans training. A checkpoint that fails (download or error) is logged and skipped; the process
continues and exits nonzero at the end, listing its failed steps. Each process writes one folder per checkpoint
with `DONE` last and skips checkpoints already done, so a rerun resumes.

## Expected outputs

`$EXP_DIR/summary/` (behaviour, patch and spectra summaries, onsets, revisions; each file asserted under 20 MB
so it merges through git; about 15 MB in total), logs and run script; bootstrap replicates in
`induction/runs/pythia70m-main/analysis/`; per-checkpoint measurements and the audit activations in `induction/runs/pythia70m-main/stepN/` (data folder,
about 30 MB per checkpoint plus 26 MB of audit activations, about 9 GB in total).

## Controls

- Control prompts (keys swapped: identical token histogram, the query's earlier occurrence is followed by E).
- Norepeat prompts (query token new in context): the recency / unigram control for behaviour, and the non-induction
  reference for spectra.
- B/C counterbalancing: every family is run with both source tokens; I is also reported separately for families
  where B or C is the more frequent token.
- Patching: lag-matched distractor (control) for the source→query patch; the built-in identities (source patch at
  layer 0 = Δ, query patch at layer 0 = 0, at layer 6 = Δ, self-patch = 0) were verified in the pilot.
- Step 0 (random weights): I's interval should include 0. If it excludes 0 (possible with 8192 families, since
  from layer 1 on the source position also mixes in its preceding token, A in match and D in control), the step-0
  value is reported as a sensitivity floor and the run continues.

## Success and failure criteria

The run succeeds if all 154 checkpoints finish with every file and the summary is produced. The scientific
readings, decided now:
- Copying emerged on the primary cell if I's interval excludes 0 from some checkpoint on and its mean at step
  143000 exceeds 1 logit; its onset and half-rise intervals are reported by the rule above. If I's interval never
  excludes 0, copying did not emerge on these prompts.
- Marginal rank, primary readout: the relative PR difference (PR_match − PR_x)/PR_x at `ln_final`, for
  x = control and x = norepeat, and its difference in differences across I's onset interval (block-paired
  jackknife). Rank "distinguishes induction" for reference x only if that difference in differences has an
  interval excluding 0 after a Bonferroni correction over the two references (z = 2.24) and its magnitude is at
  least 0.02 (2% of PR). This is computed by `analyze.py` into `onsets.json` → `primary_rank_readout`. Otherwise
  the report states the largest relative difference compatible with the data (the envelope of the intervals) and
  the interval of the difference in differences.
- Secondary and exploratory (named as such in the write-up): the same difference in differences across I's
  half-rise interval; the same readout at `resid_post_3`; every other site and the entropy rank; the change of each relative difference since step 0
  (θ(t) − θ(0), jackknifed), which separates a difference present at initialisation (match and norepeat differ in
  context make-up) from one that develops with training.
- Source→query value patch (panel D): it carries a preferential pathway through layer ℓ* if match − control is at
  least 0.5 logits with an eval interval excluding 0 at step 143000 and at every checkpoint from I's half-rise
  interval on. The write-up gives it as a fraction of Δmatch and beside the query-patch positive control, shows
  every layer in the heatmaps, and calls it "a pathway through ℓ*", not the whole pathway. Its onset interval is
  compared with I's. Computed by `analyze.py` into `onsets.json` → `panel_d_criterion`.

## Time and cost

Measured in `pythia70m-pilot` on one H100 (fp32, TF32 off, one process): 430, 400 and about 410 s for steps 0,
143000 and 1000, each with slot and every-position saves, which the main run doesn't make (primary cells about 100 s
each including patching on 8192 families; spectra with jackknife 154 s over all 40 cells; other cells 6–8 s each). The GPU was at 99% utilisation, so one process per GPU. 154
checkpoints × about 400 s = 17 GPU-hours; on 8 GPUs about 2.2 h, plus about 15 min setup and 15 min analysis and
publishing, so about 2.7 h expected. Cap 6 h (2.2× margin). 8 × H100 at $3–4.4/h each is $24–35/h: expected
about $95, worst case (H200 at the cap) under the $260 budget.

Timing check on the worker: each shard logs seconds per checkpoint. If the first round (8 checkpoints) averages
more than 1.5× the pilot (630 s), nothing changes because the cap still covers it (19–20 checkpoints per shard ×
630 s = 3.5 h); if it averages more than 2.5× (1050 s), a second 8-GPU worker is launched on the remaining
checkpoints (an amendment), since the cap would otherwise be hit; the analysis then runs as described under "If
something fails".

## If something fails

- A process crashes: read its log, fix, push, rerun `run_main.sh` (finished checkpoints are skipped).
- A checkpoint download fails: `fetch` retries 4 times with growing waits; if it still fails the step is logged
  and skipped and the shard continues. After the shards finish, `run_main.sh` is rerun once (it only does steps
  without `DONE`); a revision still missing is recorded under Amendments and the analysis runs without it.
- Out of GPU memory: lower `--batch_tokens` (an amendment).
- If `run_main.sh` still exits nonzero after its one rerun (a revision missing for good), `set -e` stops the job
  before the analysis: the driver then runs the `pythia.analyze` command by hand on the checkpoints that exist.
- At the cap: the worker publishes what is on disk. Each checkpoint is complete once its `DONE` exists; the
  analysis runs on whatever checkpoints are done, and the write-up states the missing ones. If more than 10
  checkpoints are missing, launch a second worker with `--steps` set to exactly the steps without `DONE` in the
  collected output (an amendment), so no step folder is produced twice; the analysis then runs on a
  CPU worker over the collected small per-checkpoint files (behaviour, spectra, patch; about 25 MB per checkpoint).
- Disk filling: per-checkpoint output is about 60 MB (about 9 GB in total); `disk_gb` 200 leaves room for downloads.

## Fixed rules

- The manifest, the family counts (8192 primary / 1024 other) and the select/eval split are not changed.
- The fixed analysis choices above are not changed during or after the run; anything chosen after seeing results
  is recorded as an amendment and marked exploratory in the write-up.
- Float32 with TF32 disabled for every forward pass.

## Questions asked before launch

None: the user's brief gives the design and a standing go-ahead for every experiment in it with no compute cap
(PLAN.md ground rule 2).

## Review

Reviewer (experiment-reviewer agent, 2026-12-02) found one P0, three P1 and eight P2 issues. Changes:
- P0, the manifest and pilot didn't exist yet: the pilot has finished (all checks pass, three checkpoints timed);
  its manifest is committed at `induction/results/pythia/manifest/` with SHA-256 sums; a precondition under Inputs.
- P1, the rank criterion was too easy and had many chances: one primary readout (now at `ln_final`, see below) (difference in
  differences across I's onset, Bonferroni over the two references, 2% margin); other sites, entropy rank, the
  half-rise difference in differences and the change since step 0 are secondary and exploratory.
- P1, the summary files would exceed git's 20 MB merge limit: bootstrap replicates go to the data folder,
  non-primary spectra keep only est/se of three statistics in `spectra_other.npz`, and analyze.py asserts each
  summary file is under 20 MB (tested on fake outputs).
- P1, the panel-D criterion had no checkpoint or magnitude: at least 0.5 logits with an interval excluding 0 at
  step 143000 and at every checkpoint from I's half-rise on, reported as a fraction of Δmatch beside the positive
  control and worded as "a pathway through ℓ*".
- P2: a failed checkpoint is logged and skipped instead of ending its shard; steps ≤ 4000 and 143000 run first;
  `pr_unb` is computed from float32; code committed before launch; second-worker steps named exactly; difference in
  differences across the half-rise added as secondary; a nonzero I at step 0 is a reported floor, not a stop.
- P2, the 290 GB of saved activations: first kept and flagged to the coordinator, who decided (note 002) to drop
  them except a 256-family audit sample of query activations per primary cell.
- Coordinator note 002 also fixed panel C's site to `ln_final` with `resid_post_3` beside it; the rank readouts
  follow it.
- Re-check (same reviewer): P0 and P1 resolved, nothing new at P0/P1. P2s fixed: the size assert uses rp-collect's
  20 000 000-byte limit (19 MB), the panel-D criterion is computed into `onsets.json`, and the manual analysis
  fallback is stated. The write-up will say that the coordinator saw three-checkpoint pilot spectra before fixing
  panel C's site.

## Amendments

- 2026-12-02 00:30 UTC. No 8-GPU H100 or H200 pod could be placed (three attempts, "no longer any instances
  available"). Now 4 GPUs, one process each (`run_main.sh $E 4`), cap 8 h: 154 checkpoints × about 410 s / 4 ≈ 4.4 h,
  plus about 0.5 h setup, analysis and publishing; worst case 4 × $5.29/h × 8 h = $169, within the $260 budget. The
  timing rule becomes: if the first round of 4 checkpoints per shard (the early, cheaper non-slot checkpoints)
  averages more than 1.3× the pilot (530 s), a second 4-GPU worker is launched with `--steps` set to the second half
  of every shard's list (an amendment), since 38–39 checkpoints per shard × 530 s is 5.7 h.

- 2026-12-02 01:55 UTC. A partial analysis of the first 44 checkpoints (run on the worker, not published) showed
  the onset rule giving two-way copy accuracy an onset at step 0, because the rule measures from 0 while this
  statistic's zero is its chance level 0.5. `analyze.py` now subtracts 0.5 from two-way accuracy before applying the
  rule (a correction of the measurement's zero, not of the rule); pushed to the worker before the final analysis.

## Outcome

Run 2026-12-02 00:32–05:00 UTC on 4 × H100 ($17.56/h), 4.5 h, about $78 (budget $260). Write-up: [README.md](README.md).
- All 154 checkpoints finished with every file, 0 failures; summary produced.
- Copying emerged: I's interval excludes 0 from step 256 on, and its mean at step 143000 is 9.70 logits (> 1). Onset
  and half-rise are both (512, 1000].
- Primary rank readout at `ln_final`: match − control +0.09% (Bonferroni −0.45% to +0.64%), does not pass;
  match − norepeat +3.25% (+2.31% to +4.20%), passes.
- Panel D: the layer-3 value patch passes (≥ 5.10 logits, interval excluding 0, at every checkpoint from step 1000 on).

