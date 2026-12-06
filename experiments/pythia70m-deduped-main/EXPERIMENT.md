---
name: pythia70m-deduped-main
title: P7: matched induction intervention, spectra and light patching at all 154 checkpoints of pythia-70m-deduped
status: done
gpu: NVIDIA H100 80GB HBM3,NVIDIA H200
count: 4
min_gpu_gb: 40
hours: 6
budget_usd: 110
disk_gb: 150
data:
secrets:
approved_utc: 2026-12-02T05:14:24Z
result: not-supported
finished_utc: 2026-12-02T09:05:46Z
writeup: induction/experiments/pythia70m-deduped-main/EXPERIMENT.md
---

# P7: matched induction intervention, spectra and light patching at all 154 checkpoints of pythia-70m-deduped

## Question

The same questions as `pythia70m-main`, for `EleutherAI/pythia-70m-deduped`, the identical architecture trained on
the deduplicated Pile (PLAN.md P7; coordinator note 003, priority 1). When does key-dependent copying (I) appear, do
the marginal spectra on the same prompts change with it, and does the source→query value patch carry a preferential
pathway? Results are kept separate from the non-deduplicated run and labelled "deduplicated" everywhere; nothing is
pooled.

## Hypothesis

The same as `pythia70m-main`, whose early numbers put I's onset and half-rise in (512, 1000]. Counts against
"copying emerged": an I interval that includes 0 at every checkpoint. Counts against "marginal rank does not
distinguish it": the primary rank readout (difference in differences of the relative PR difference at `ln_final`
across I's onset, Bonferroni over the two references, margin 0.02) passing for either reference.

## Method

Identical to `pythia70m-main` (its definition, reviewed twice, is the design) except the model name and two code
changes made for P7 and verified in `pythia-scale-pilot`:
- Patching recomputes only the positions a patch can change, reusing the recipient's cached keys and values, with
  baselines from the same path; it equals full recomputation to 3e-5 logits at steps 0 and 1000, and to 3e-3 of the
  largest effect at step 143000, where the network amplifies float32 rounding.
- Spectra are computed per site from query activations held in host memory, equal to the in-loop accumulation to
  1e-6 relative.
`pythia-scale-pilot` ran the block-wise HF checks and identities for `pythia-70m-deduped` at steps 0, 1000 and
143000 (all pass), and timed one checkpoint at this configuration at 277 s on one H100.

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
`EleutherAI/pythia-70m-deduped` (282 MB each, downloaded one at a time per process and deleted after use).

## Commands

```bash
set -euo pipefail
E=$PWD/$EXP_DIR
cd induction
pip install -q --break-system-packages -r pythia/requirements.txt
pip freeze > $E/pip_freeze.txt
nvidia-smi > $E/nvidia_smi.txt
bash pythia/run_shards.sh EleutherAI/pythia-70m-deduped runs/pythia70m-deduped-main 4 $E --n_primary 8192 --n_other 1024 2>&1 | tee $E/run_main.log
python3 -m pythia.analyze --run runs/pythia70m-deduped-main --manifest results/pythia/manifest --out $E/summary \
    --boot_out runs/pythia70m-deduped-main/analysis 2>&1 | tee $E/analyze.log
du -sh runs/pythia70m-deduped-main > $E/output_size.txt
```

`pythia/run_shards.sh` starts one `pythia.run` process per GPU slot (no slot or every-position saves: `--slot_steps` is
empty by default; `--n_actq 256`) (`--shard i/N`, `CUDA_VISIBLE_DEVICES` assigned
round-robin, `OMP_NUM_THREADS = ORCH_CPUS / N`), each taking every N-th checkpoint: first its checkpoints at or
below step 4000 and step 143000 (the rise and the panel-D reference), then the rest in coarse-to-fine order so a
partial run still spans training. A checkpoint that fails (download or error) is logged and skipped; the process
continues and exits nonzero at the end, listing its failed steps. Each process writes one folder per checkpoint
with `DONE` last and skips checkpoints already done, so a rerun resumes.

## Expected outputs

`$EXP_DIR/summary/` (behaviour, patch and spectra summaries, onsets, revisions; each file asserted under 20 MB
so it merges through git; about 15 MB in total), logs and run script; bootstrap replicates in
`induction/runs/pythia70m-deduped-main/analysis/`; per-checkpoint measurements and the audit activations in `induction/runs/pythia70m-deduped-main/stepN/` (data folder,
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

277 s per checkpoint on one H100 (`pythia-scale-pilot`, step 143000, every cell, full jackknife), so 154 × 277 s =
11.9 GPU-hours; on 4 GPUs about 3.0 h plus about 0.5 h for setup, analysis and publishing. Cap 6 h; 4 × H100 at
$4.39/h is $17.56/h, so about $60 expected and $105 at the cap; budget $110. If the pod is placed on A100 80 GB
instead (allowed by the coordinator's allocation note when no H100 is in stock), fp32 throughput is about 3×
lower: the cap would be hit, so an A100 placement uses 8 GPUs or is amended before the first step.

## If something fails

- A process crashes: read its log, fix, push, rerun `pythia/run_shards.sh` (finished checkpoints are skipped).
- A checkpoint download fails: `fetch` retries 4 times with growing waits; if it still fails the step is logged
  and skipped and the shard continues. After the shards finish, `pythia/run_shards.sh` is rerun once (it only does steps
  without `DONE`); a revision still missing is recorded under Amendments and the analysis runs without it.
- Out of GPU memory: lower `--batch_tokens` (an amendment).
- If `pythia/run_shards.sh` still exits nonzero after its one rerun (a revision missing for good), `set -e` stops the job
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

skipped: a rerun of the reviewed `pythia70m-main` design on a second model with the same architecture; the only
code changes (row-restricted patching, per-site spectra) are covered by exact checks in `pythia-scale-pilot`.

## Amendments

## Outcome

Run 2026-12-02 05:39–09:02 UTC on 4 × H100 ($17.56/h), about 3.4 h and $60 (budget $110); 265 s per checkpoint
per GPU, every cell, full jackknife. pythia-70m-deduped only; it is never pooled with pythia-70m. Raw outputs in
`induction/runs/pythia70m-deduped-main/` (7.4 GB, not committed); summary in `summary/` and
`induction/results/pythia/pythia-70m-deduped/`.
- All 154 checkpoints finished with every file, 0 failures; summary produced.
- Copying emerged on both primary cells. Random filler: I's interval excludes 0 from step 256 on, I = 16.54 at step
  1000 and 11.18 at step 143000. Natural filler: from step 512 on, I = 18.18 at step 143000. Onset and half-rise
  are (512, 1000] on both cells, the same interval as pythia-70m.
- ℓ* = 3 on both cells, as in pythia-70m.
- Primary rank readout at `ln_final`, random filler: match − control −4.90% (Bonferroni −5.65% to −4.15%) and
  match − norepeat −18.7% (−19.4% to −18.0%); both pass the rule, with the opposite sign to pythia-70m (+0.09%,
  does not pass; +3.25%, passes). At step 1000 PR is 131 (match), 137 (control), 160 (norepeat), against 156, 156,
  150 in pythia-70m. Natural filler: match − control −0.59% (−1.28% to +0.09%), does not pass, so the data allow
  at most a 1.3% difference; match − norepeat +17.9% (+16.8% to +19.0%), passes, the same sign and size as
  pythia-70m (+22.0%).
- Secondary readout at `resid_post_3`: match − control +0.57% (random) and +1.63% (natural), neither passes;
  match − norepeat +11.1% and +21.3%, both pass, the same sign as pythia-70m (+17.1%, +22.3%).
- Panel D: the layer-3 value patch passes on both cells (random ≥ 6.49 logits from step 1000 on and 10.23 at
  step 143000, 88% of Δmatch; natural ≥ 11.15 and 15.84).
- So the twin replicates I's onset, ℓ*, the value pathway and the natural-cell rank difference, but the sign of
  the random-cell rank difference at `ln_final` does not replicate. The P7 write-up treats it as model-specific.
