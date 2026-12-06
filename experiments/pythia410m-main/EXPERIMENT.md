---
name: pythia410m-main
title: P7 scaling run pythia410m-main: behaviour, spectra and light patching on the primary cells at all 154 checkpoints
status: done
gpu: NVIDIA H100 80GB HBM3,NVIDIA H200,NVIDIA A100-SXM4-80GB
count: 4
min_gpu_gb: 80
hours: 8
budget_usd: 170
disk_gb: 200
data:
secrets:
approved_utc: 2026-12-02T05:53:26Z
result: supported
finished_utc: 2026-12-02T12:47:46Z
writeup: induction/experiments/pythia-scaling/README.md
---

# P7 scaling run pythia410m-main: behaviour, spectra and light patching on the primary cells at all 154 checkpoints

## Question

Does the pythia-70m result hold at other sizes, on deduplicated data and across training seeds (PLAN.md P7;
coordinator note 003)? For `EleutherAI/pythia-410m`: when does key-dependent copying (I = Δmatch − Δcontrol) appear on the
matched synthetic prompts, do the marginal spectra on the same prompts change with it, and does the source→query
value patch carry a preferential pathway? The P7 figure puts one row per model on a shared checkpoint axis, and a
table gives the onset and half-rise intervals per model and seed. Deduplicated and non-deduplicated runs are never pooled.

## Hypothesis

From `pythia70m-main`: I is 0 at step 0 and rises within one gap between released checkpoints. For pythia-70m that
gap is (512, 1000]. Whether larger models or other seeds move the onset is open. The rank readouts may or may not
pass; no direction is assumed. The pre-stated readings are under "Success and failure criteria".

## Method

The design is that of `pythia70m-main` (reviewed twice); this section lists only what differs. Code
`induction/pythia/` at the commit recorded in each `info.json`; manifest `induction/results/pythia/manifest/`.

- **Models:** `EleutherAI/pythia-410m`, all 154 Hub checkpoints (step0, 1, 2, 4, …, 512, 1000, …, 143000); the Hub commit of each
  revision is recorded. The PolyPythias seeds (`-seedK`) vary both weight initialisation and data order (model card).
- **Cells:** the two primary cells (d = 32, q = 128, decoy-first; random filler primary, natural filler replication)
  with 8192 families each (8192 for d_model ≤ 1024, 16 384 above, PLAN.md P1). The distance and position sweeps
  are trimmed for these runs (coordinator allocation note 001, second item of its trimming order).
  `pythia70m-deduped-main` keeps them.
- **Behaviour (P2):** as in pythia70m-main.
- **Spectra (P3):** at every site (`resid_pre_0`, `resid_post_0..L-1`, `ln_final`) per condition, from the query
  activations of every family. PR and total variance get the 32-block jackknife; for models wider than 512, entropy
  rank and top-k fractions are full-sample only (`--jack_eig 0`) to keep the eigendecompositions affordable. The 70m
  seeds keep the full jackknife. Full eigenvalue lists, PR against sample count and unbiased-moment PR are kept.
- **Light patching (P4):** source and query residual patches at every `resid_pre.l` and the source→query value patch
  at every layer, in both directions, for match, control and norepeat, as in pythia70m-main. Only the positions a
  patch can change are recomputed, reusing the recipient's cached keys and values. This is checked against full
  recomputation in `pythia-scale-pilot`: 3e-5 logits at steps 0 and 1000, and 3e-3 of the largest effect at step
  143000, where the network amplifies float32 rounding. Run arguments: `--cells primary --spectra_cells primary --jack_eig 0 --n_patch 4096 --patch_steps reduced`. For 410m, `--patch_steps reduced`
  patches at 35 checkpoints (every step ≤ 10 000, every 10 000th after, and 143000); for 1b, `reduced20k` patches at
  23 (every step ≤ 4000, every 20 000th, and 143000; coordinator note 004). `--n_patch` limits patching to the first
  N families. Select is the first 25% of the families used; eval is the patched families after
  select. The reduced checkpoint set follows the first item of the coordinator's trimming order (allocation note 001).
  The smaller patched-family count is ind-core's own trim for cost (410m keeps 2048 eval families); 1b's 6144 families
  (2048 eval) and its checkpoint set are the coordinator's (note 004). `pythia-1b-deduped` is not run (note 004).
- **Precision:** float32 with TF32 off. TF32 failed the acceptance rule fixed in `pythia-scale-pilot`.
- **Panel-D layer ℓ*:** per model, the value-patch layer maximising match − control on select at the last patched
  checkpoint (143000).
- **Analysis on the worker:** `analyze.py`, as in pythia70m-main (paired bootstrap 10 000, jackknife, onset rule),
  into `$EXP_DIR/summary/<model>/`. The secondary rank readout is at `resid_post_ℓ*`, the residual after each
  model's panel-D layer.

## Fixed analysis choices

As in `pythia70m-main` (restated there in full): primary endpoint I on the random-filler primary cell; the onset
rule; the primary rank readout at `ln_final` (difference in differences across I's onset interval, Bonferroni over
the two references, margin 0.02 relative PR); the panel-D criterion (match − control ≥ 0.5 logits with an eval
interval excluding 0 at the last patched checkpoint and every patched checkpoint from I's half-rise on); "flat" never
asserted bare; the checkpoint-spacing caveat.

Comparisons across models and seeds (fixed before any P7 result is seen):
- Two onset (or half-rise) intervals count as different only if they are disjoint.
- A difference with size or with deduplication counts only if it falls outside the range of the ten 70m runs
  (pythia-70m and seeds 1–9), whose spread is the seed-to-seed reference.
- Rank-readout passes across models are reported as a count against the number of tests made (models × sites ×
  references). A pass counts as replicated only if it also passes in the model's deduplicated or non-deduplicated
  twin.

## Inputs

The committed manifest and the Hub revisions above. Precondition, met: block-wise HF checks and patch identities pass
for each model family in `pythia-scale-pilot` (160m, 160m-deduped, 410m, 410m-deduped, 1b, 1b-deduped, 70m-seed1;
seeds 2–9 share 70m-seed1's architecture and loader path).

## Commands

```bash
set -euo pipefail
E=$PWD/$EXP_DIR
cd induction
pip install -q --break-system-packages -r pythia/requirements.txt
pip freeze > $E/pip_freeze.txt
nvidia-smi > $E/nvidia_smi.txt
R="bash pythia/run_shards.sh EleutherAI/pythia-410m runs/pythia410m-main/pythia-410m 4 $E --n_primary 8192 --cells primary --spectra_cells primary --jack_eig 0 --n_patch 4096 --patch_steps reduced"
$R 2>&1 | tee -a $E/run.log || $R 2>&1 | tee -a $E/run.log || true
python3 -c "from pythia.common import checkpoint_steps as c; import os; print(*[s for s in c() if not os.path.exists(f'runs/pythia410m-main/pythia-410m/step{s}/DONE')])" > $E/missing_pythia-410m.txt
python3 -m pythia.analyze --run runs/pythia410m-main/pythia-410m --manifest results/pythia/manifest --out $E/summary/pythia-410m \
    --n_primary 8192 --boot_out runs/pythia410m-main/pythia-410m/analysis 2>&1 | tee -a $E/analyze.log
```

`pythia/run_shards.sh` starts one `pythia.run` process per GPU (`--shard i/N`), each taking its checkpoints at or
below step 4000 and step 143000 first, then the rest coarse to fine. A failed checkpoint is logged and skipped and
the script exits nonzero at the end; the commands rerun it once automatically (only steps without `DONE` run), then
analyse whatever finished and list any missing steps in `$E/missing_<model>.txt`.

## Expected outputs


`$EXP_DIR/summary/<model>/` (small summary files, each under 19 MB) and logs; per-checkpoint measurements and a
256-family audit sample of query activations in `induction/runs/pythia410m-main/<model>/stepN/` (data folder).

## Controls

As in pythia70m-main: control prompts, norepeat prompts, B/C counterbalancing, the lag-matched distractor for the
value patch, step 0, and the patch identities (verified per model in `pythia-scale-pilot`).

## Success and failure criteria

The run succeeds if every checkpoint finishes with its files and the summary is produced for each model. The
scientific readings are those of pythia70m-main, per model, computed by `analyze.py` into `onsets.json`:
- **Copying:** I's interval excludes 0 at every checkpoint from some step to the last, and its mean at step 143000
  exceeds 1 logit (`copying_criterion`).
- **Rank:** `primary_rank_readout` and `secondary_rank_readout`.
- **Panel D:** `panel_d_criterion`.
- **Onsets:** the onset and half-rise intervals of every measurement go into the P7 table.

## Time and cost

About 280 s per checkpoint without patching and about 890 s more at each of the 35 patching checkpoints (from 2053 s with all 8192 families patched). Host memory: each process holds the float32 query activations of one primary cell (5.2 GB) plus the
prefetched next checkpoint; the launch's hardware line is checked against 4 processes before the first step. That totals about 21 GPU-hours; on 4 GPUs about 5.8 h including setup and analysis. Cap 8 h;
worst case at H200 prices about $169, within the $170 budget. On A100 80 GB (allowed by the coordinator when
no H100 is in stock), fp32 throughput is about 3× lower. If placed on A100, the definition is amended before the
first step: either more GPUs, or the remaining checkpoints split across a second worker with `--steps`.

Clock rule: once each shard has finished at least one patched and one unpatched checkpoint past step 4000 (or, for
runs that patch every checkpoint, one checkpoint past step 4000), the driver projects that shard's remaining time
as (its remaining patched checkpoints × measured seconds per patched checkpoint) + (its remaining unpatched
checkpoints × measured seconds per unpatched checkpoint), from `patch_step` and `timing_s` in each `info.json`. If
that plus 1 h for analysis exceeds the time left before the cap, the remaining steps are split between this worker
and a second worker: this worker's job is stopped and restarted with `--steps` set to its half, the second gets the
complementary `--steps`, so no step is computed twice (an amendment).

## If something fails

- **A checkpoint fails:** it is logged and skipped, and `run_shards.sh` reruns once automatically. A revision still
  missing is listed in `missing_<model>.txt` and under Amendments, and the analysis runs on the checkpoints that exist.
- **Out of GPU memory:** pass a smaller `--batch_tokens` (an amendment).
- **At the cap:** the worker publishes what is on disk. The missing checkpoints are run on a second worker with
  `--steps` set to exactly those steps, and the analysis then runs on a CPU worker over the collected per-checkpoint
  measurement files.

## Fixed rules

The manifest, family counts, select/eval split, patching scope, precision and analysis choices above are not
changed during the run.

## Questions asked before launch

None: covered by the user's standing go-ahead (PLAN.md ground rule 2) and coordinator notes 003 and the allocation
notes 001–002 (scope, trimming order, launch order).

## Review

Reviewed by the experiment-reviewer agent on 2026-12-02, on pythia160m-main and pythia1b-main, which stand for the
shared template.
- First pass: two P1s and four P2s. The 1b time was underestimated (fp32 is compute-bound; it is now projected from
  the FLOP count). There was no rule for comparing models and seeds (three rules added). The P2s are fixed: the copying
  criterion is computed, the n_patch trim is attributed, host memory is stated, and an automatic retry is followed by
  analysis.
- Second pass: P1s resolved. One new P1, that the clock rule over-projected for reduced-set patching, is fixed:
  patched and unpatched checkpoints are projected separately, and a split restarts the first worker with
  complementary `--steps`.
- After review, coordinator note 004 set 1b's patching to 23 checkpoints on 6144 families and dropped
  pythia-1b-deduped. Only 1b's settings, time and cap changed; the design is unchanged.

## Amendments

- 2026-12-02 09:10 UTC (before launch). On the `pythia160m-main` pod one GPU was thermally throttled (87 °C, SM
  clock 645 of 1980 MHz), so its static quarter of the checkpoints (`--shard i/4` took every 4th step) ran at 2.4×
  the time of the others and would have overrun the cap. `run_shards.sh` now passes `run.py --claim`: each process
  takes the next checkpoint without `DONE` by exclusively creating `step<N>/CLAIM` (`common.claim_next`), in the same
  priority order as before (steps ≤ 4000 and 143000 first, then coarse to fine), and stale claims are deleted before
  each pass so the automatic rerun still retries failed steps. Only which process runs which checkpoint changes; the
  measurements, commands and analysis are unchanged. Checked on the coordinator with four processes, one 3× slower
  (every step done exactly once; the slow one did 26 against about 42).

- 2026-12-02 12:37 UTC: stopped early under the user's budget cap (`coordination/budget-cap-001.md`: the induction
  project is capped at $2,000). Measurement was stopped at 12:37 with 59 of 154 checkpoints done (every step ≤ 4000,
  143000, and a coarse grid that claim order had reached; the full list of missing steps is in
  `missing_pythia-410m.txt`). The checkpoint being measured on each GPU at the stop was discarded. The analysis runs
  unchanged on the checkpoints that exist, as the "If something fails" section provides. Onset intervals, the rank
  readouts across I's onset interval, ℓ* (step 143000) and the panel-D criterion at the patched checkpoints that
  exist are all defined on this subset; the later-training trajectories are on a coarse grid.

## Outcome

Run 2026-12-02 09:54–12:37 UTC on 4 × H100 ($17.56/h), stopped early under the user's budget cap (see Amendments);
pod time about 2.9 h including the analysis and publishing, about $50. pythia-410m only; its deduplicated twin was
cancelled, so nothing here can pass the replication check. Raw outputs in `induction/runs/pythia410m-main/` (not
committed); summary in `summary/pythia-410m/` and `induction/results/pythia/pythia-410m/`.
- 59 of 154 checkpoints measured: every step ≤ 4000, then 6000, 8000, 10000 and a roughly 4000-step grid to 142000,
  and 143000 (`missing_pythia-410m.txt` lists the other 95). 26 of the 35 planned patched checkpoints exist,
  including every step ≤ 4000, 10000 and 143000.
- Copying emerged on both primary cells: I = 11.00 (random) and 12.12 (natural) at step 1000; 7.34 / 18.13 at step
  143000. Onset and half-rise are (512, 1000] on both cells, the same gap as every other P7 run so far, so the
  hypothesis holds.
- ℓ* = 11 on both cells. The value patch is spread over several layers: at step 1000 (random) it is 6.29 logits
  through layer 11 and 0.73–1.23 through each of layers 7–10; at step 143000 it is 2.59 through layer 11 and 1.37
  through layer 10.
- Panel D at ℓ* = 11 passes: min 2.26 logits (random) and 4.40 (natural) from step 1000 on, intervals excluding 0;
  at step 143000 it is 2.59 (31% of Δmatch) and 5.57 (26%).
- Primary rank readout at `ln_final`: match − control +0.28% (Bonferroni −0.53% to +1.09%, random) and +0.36%
  (−0.41% to +1.14%, natural), neither passes; match − norepeat −3.61% (−4.41% to −2.81%, random) passes with the
  negative sign, and +15.1% (+13.9% to +16.3%, natural) passes.
- Secondary readout at `resid_post_11`: match − control +0.04% / +0.59%, neither passes; match − norepeat +13.3% /
  +19.7%, both pass.
- Write-up: `induction/experiments/pythia-scaling/README.md` (P7, all runs).
