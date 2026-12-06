---
name: pythia160m-main
title: P7 scaling run pythia160m-main: behaviour, spectra and light patching on the primary cells at all 154 checkpoints
status: done
gpu: NVIDIA H100 80GB HBM3,NVIDIA H200,NVIDIA A100-SXM4-80GB
count: 4
min_gpu_gb: 80
hours: 7
budget_usd: 150
disk_gb: 200
data:
secrets:
approved_utc: 2026-12-02T05:14:24Z
result: supported
finished_utc: 2026-12-02T10:30:20Z
writeup: induction/experiments/pythia160m-main/EXPERIMENT.md
---

# P7 scaling run pythia160m-main: behaviour, spectra and light patching on the primary cells at all 154 checkpoints

## Question

Does the pythia-70m result hold at other sizes, on deduplicated data and across training seeds (PLAN.md P7;
coordinator note 003)? For `EleutherAI/pythia-160m`: when does key-dependent copying (I = Δmatch − Δcontrol) appear on the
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

- **Models:** `EleutherAI/pythia-160m`, all 154 Hub checkpoints (step0, 1, 2, 4, …, 512, 1000, …, 143000); the Hub commit of each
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
  143000, where the network amplifies float32 rounding. Run arguments: `--cells primary --spectra_cells primary --jack_eig 0`. For 410m, `--patch_steps reduced`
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
R="bash pythia/run_shards.sh EleutherAI/pythia-160m runs/pythia160m-main/pythia-160m 4 $E --n_primary 8192 --cells primary --spectra_cells primary --jack_eig 0"
$R 2>&1 | tee -a $E/run.log || $R 2>&1 | tee -a $E/run.log || true
python3 -c "from pythia.common import checkpoint_steps as c; import os; print(*[s for s in c() if not os.path.exists(f'runs/pythia160m-main/pythia-160m/step{s}/DONE')])" > $E/missing_pythia-160m.txt
python3 -m pythia.analyze --run runs/pythia160m-main/pythia-160m --manifest results/pythia/manifest --out $E/summary/pythia-160m \
    --n_primary 8192 --boot_out runs/pythia160m-main/pythia-160m/analysis 2>&1 | tee -a $E/analyze.log
```

`pythia/run_shards.sh` starts one `pythia.run` process per GPU (`--shard i/N`), each taking its checkpoints at or
below step 4000 and step 143000 first, then the rest coarse to fine. A failed checkpoint is logged and skipped and
the script exits nonzero at the end; the commands rerun it once automatically (only steps without `DONE` run), then
analyse whatever finished and list any missing steps in `$E/missing_<model>.txt`.

## Expected outputs


`$EXP_DIR/summary/<model>/` (small summary files, each under 19 MB) and logs; per-checkpoint measurements and a
256-family audit sample of query activations in `induction/runs/pythia160m-main/<model>/stepN/` (data folder).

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

376 s per checkpoint. Host memory: each process holds the float32 query activations of one primary cell (2.1 GB) plus the
prefetched next checkpoint; the launch's hardware line is checked against 4 processes before the first step. That totals about 16 GPU-hours; on 4 GPUs about 4.5 h including setup and analysis. Cap 7 h;
worst case at H200 prices about $148, within the $150 budget. On A100 80 GB (allowed by the coordinator when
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

- 2026-12-02 09:05 UTC (during the run). GPU 3 of the pod was thermally throttled (87 °C, SM clock 645 of
  1980 MHz, throttle reason 0x20), so shard 3 ran at ~850 s per checkpoint against ~350 s on GPUs 0-2 and would have
  overrun the 7 h cap. A second job (`rebalance`, script logged in `rebalance.log`) waited for shards 0-2 to finish
  (09:28), paused shard 3 (SIGSTOP; its in-progress step was redone, never half-written), ran shard 3's 23 remaining
  checkpoints on GPUs 0-2 with the same arguments (`--steps <list> --shard g/3`), and killed shard 3 at 10:15 when
  none were missing. The main job's automatic resume pass then found all 154 DONE and ran the analysis. Measurements
  are unchanged; 15 checkpoints come from the throttled GPU, which only affects speed. Later runs use claim-based
  scheduling (`run.py --claim`), which avoids this.

## Outcome

Run 2026-12-02 05:39–10:27 UTC on 4 × H200 ($21.16/h), about 4.8 h and $102 (budget $150); ~350 s per checkpoint
per healthy GPU. pythia-160m only, never pooled with pythia-160m-deduped. Raw outputs in
`induction/runs/pythia160m-main/` (13 GB, not committed); summary in `summary/pythia-160m/` and
`induction/results/pythia/pythia-160m/`.
- All 154 checkpoints finished with every file, 0 failures (`missing_pythia-160m.txt` empty); summary produced.
- Copying emerged on both primary cells: I's interval excludes 0 from step 512 on; I = 0.05 at step 512 and 12.92
  (random) / 13.20 (natural) at step 1000; 11.57 / 21.98 at step 143000. Onset and half-rise are (512, 1000] on both
  cells, the same gap as pythia-70m, so the hypothesis holds.
- ℓ* = 5 on both cells (the select-split argmax at step 143000). The value pathway moves during training: at step
  1000 the source→query value patch (match − control, random cell) is 12.0 logits through layer 4 and 0.82 through
  layer 5; by step 143000 it is 2.16 through layer 4, 6.73 through layer 5 and 1.90 through layer 8.
- Panel D at ℓ* = 5 passes, narrowly: min 0.82 logits (random) and 0.91 (natural) from step 1000 on, with intervals
  excluding 0. At step 143000 it is 6.73 (random), 55% of Δmatch, and 7.53 (natural), 31%. Its onset is (512, 1000]
  but its half-rise is (85000, 86000] (random) and (48000, 49000] (natural), because layer 5 takes over late.
- Primary rank readout at `ln_final`: match − control −0.09% (Bonferroni −0.92% to +0.75%, random) and +0.33%
  (−0.33% to +0.99%, natural), neither passes, so the data allow at most a 1% difference; match − norepeat +3.63%
  (+2.55% to +4.72%, random) and +17.6% (+16.6% to +18.7%, natural), both pass. This is the pythia-70m pattern
  (+0.09% / +3.25% random, +22.0% natural m − n).
- Secondary readout at `resid_post_5`: match − control +0.79% / +0.55%, neither passes; match − norepeat +14.3% /
  +22.2%, both pass.
- PR at `ln_final` collapses late in training (random cell 3.3 at step 143000, natural 9.2), so relative
  differences there late in training are ratios of small numbers.
