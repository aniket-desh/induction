---
name: patch-pilot
title: P5/P6 pipeline pilot: exact checks, every measurement end to end, timing at three checkpoints
status: done
gpu: NVIDIA H100 80GB HBM3,NVIDIA H200
count: 1
min_gpu_gb: 40
hours: 2.5
budget_usd: 15
disk_gb: 100
data:
secrets:
approved_utc: 2026-12-02T00:45:58Z
result: supported
finished_utc: 2026-12-02T01:44:07Z
writeup: induction/experiments/patch-pilot/README.md
---

# P5/P6 pipeline pilot: exact checks, every measurement end to end, timing at three checkpoints

## Question

Does the code for PLAN.md stages P5 (full activation patching) and P6 (lag-aligned versus source-aligned
measurements) in `induction/patch/` run end to end on a worker, do its exact checks pass, and how long does one
checkpoint of each take? The answers set the GPU count, time cap and budget of the full runs (P5 at 12 checkpoints,
P6 at all 154 checkpoints of `EleutherAI/pythia-70m`), and the pilot's outputs are what the analysis and plotting
code is developed against.

## Hypothesis

None scientific. Expected: every exact check passes; P6 takes a few minutes per checkpoint at full family counts;
P5 takes about 2.5 minutes per cell and checkpoint at 1024 families (so about 20 minutes per primary cell at 8192).

## Method

Code: `induction/patch/` (each module's docstring states its definitions and equations), importing the shared
library `induction/pythia/` unchanged (forward pass with hook sites, prompt families, light patches).

- **Model and checkpoints:** `EleutherAI/pythia-70m`, Hub branches `step0`, `step1000`, `step143000` (commit hashes
  recorded in each `info.json`), float32, TF32 off.
- **Prompts:** the committed manifest `induction/results/pythia/manifest/` (SHA-256 in its `SHA256SUMS`), the one
  `pythia70m-main` uses. Primary cells `random_decoy-first_q128_d32` and `natural_decoy-first_q128_d32`; the
  14 decoy-first distance cells at query index 128 (d ∈ {2, 4, 8, 16, 32, 64, 120}, both fillers). Six prompts per
  family: match-B/C, control-B/C, norepeat-B/C.
- **Checks** (`python -m patch.checks`, 32 families per primary cell for P5, 1024 for the decoder, at the three
  steps): listed under Controls.
- **P6** (`python -m patch.run --what p6`) at full counts: per distance cell (first 1024 families), per condition
  and site (`resid_pre_0`, `resid_post_0..5`, `ln_final`), the position-centred autocorrelation c_l(τ) anchored
  at the query for every lag, the source-aligned c_l(d), its cross-layer matrix, the paired-difference
  (C prompt − B prompt) versions, a 32-block jackknife of each; the fixed-lag average (rows of the seven distance
  cells pooled); the held-out ridge decoder of the source token's unembedding (and, secondary, embedding) vector
  from the query activation, fit on `select` families, scored on `eval` families whose B and C never occur in the
  fit set, plus a label-shuffled refit; behaviour readouts and the light patches (source residual, query residual,
  source→query value patch per layer) on the distance cells. The same moments and decoder on the primary cells at
  8192 families.
- **P5** (`python -m patch.run --what p5`) on the first 1024 families of each primary cell (the full run uses
  8192) and on the source-first d = 32 cells (`random_source-first_q128_d32`, `natural_source-first_q128_d32`,
  1024 families each, all of them in the full run too). In the decoy-first primary cells every position before
  the source, including the decoy pair, is identical in the B and C prompts, so B↔C patches there are exact nulls
  that serve only as code checks; in the source-first cells the decoy pair lies between source and query, and the
  brief's decoy patches carry information. Every group of `patch/p5.py`: residual patches at a pre-decoy filler, decoy key, decoy value, source key,
  source, mid filler and query, l = 0..6; shuffled-donor source patch; match↔control patches of the source and
  source-key positions; per-head output patch at the query; per-head and all-heads source→query value patch and
  edge knockout; per-head output patch and source-key→source edge patch at the source position from the other key
  condition; attention probabilities of q→s and s→sk.

## Inputs

The committed manifest (about 20 MB, in the code tree) and three Hub revisions of `EleutherAI/pythia-70m`
(282 MB each, downloaded to a temp dir and deleted after loading). Nothing from the global volume.

## Commands

Three jobs, in order, each started after the previous one ends (`orch exec --wait`), so a failure in one is fixed
and re-run without repeating the others.

```bash
# job checks
set -euo pipefail
E=$PWD/$EXP_DIR
cd induction
pip install -q --break-system-packages -r pythia/requirements.txt
pip freeze > $E/pip_freeze.txt
nvidia-smi > $E/nvidia_smi.txt
sha256sum patch/*.py pythia/*.py > $E/code_sha256.txt      # code provenance (.git is not copied to workers)
python3 -m patch.checks --manifest results/pythia/manifest --out $E --steps 0,1000,143000 2>&1 | tee $E/checks.log
```

```bash
# job p6
set -euo pipefail
E=$PWD/$EXP_DIR
cd induction
pip install -q --break-system-packages -r pythia/requirements.txt
python3 -m patch.run --what p6 --manifest results/pythia/manifest --out runs/patch-pilot/p6 \
    --steps 0,1000,143000 2>&1 | tee $E/p6.log
```

```bash
# job p5
set -euo pipefail
E=$PWD/$EXP_DIR
cd induction
pip install -q --break-system-packages -r pythia/requirements.txt
python3 -m patch.run --what p5 --manifest results/pythia/manifest --out runs/patch-pilot/p5 \
    --steps 0,1000,143000 --n_primary 1024 2>&1 | tee $E/p5.log
du -sh runs/patch-pilot/* > $E/output_size.txt
```

## Expected outputs

- `$EXP_DIR/checks_patch.json`, `checks.log`, `code_sha256.txt`, `p6.log`, `p5.log`, `pip_freeze.txt`, `nvidia_smi.txt`,
  `output_size.txt`.
- `induction/runs/patch-pilot/p6/step{0,1000,143000}/` with `p6.npz` (about 20 MB) and `info.json` (timings).
- `induction/runs/patch-pilot/p5/step{0,1000,143000}/` with `p5_<cell>.npz` for the four P5 cells (about 20 MB
  each at 1024 families) and `info.json`.

## Controls

The exact checks, each with the failure it would catch:

- P5 self-patch: every patch with donor = recipient changes the margin by less than 1e-4 × max |m| (catches a hook
  that writes another prompt's values; a consistently wrong position or head would still be a no-op here).
- P5 W_O identity: Pythia's blocks are parallel-residual, so the per-head output patch at the query (HQ) and at the
  source (KZS) must equal a residual patch at resid_pre.{l+1} of W_O[:, head] Δz at that position (checks head and
  position indexing of the per-head groups).
- P5 source residual patch at layer 0 equals Δ of the condition per prompt, and the query residual patch at layer 6
  equals Δ (sign conventions and donor pairing).
- P5 residual patches at every position before the source (decoy-first: pre-decoy filler, decoy key, decoy value,
  source key; source-first: pre filler, source key) are 0 at every layer: the B and C prompts are identical there (the built-in null; a nonzero value would mean a
  position or pairing bug).
- P5 match↔control patch of the source position at layer 0 is 0 (the source token is the same in both).
- P5 all-heads source→query value patch equals `pythia.measure`'s edge patch (independent implementation).
- P5 per-head value patches summed over heads against the all-heads patch: reported, not tested (they agree only to
  first order).
- P6 synthetic autocorrelation (rows x_p = a_p z + noise, known c(τ)), pooling of moments equals joint moments, and
  the identities c(0) = 1, cross(l, l) = c_l(d), paired-difference cross(l, l) = paired-difference c_l(d), and the
  paired difference is 0 before the source.
- P6 decoder: on synthetic data with a linear code of the target it decodes unseen tokens (accuracy > 0.95); with
  permuted targets, synthetic and real, it is at 0.5 within 4 standard errors. Step-0 accuracies are printed for
  the question whether token identity leaks to the query at random weights.

## Success and failure criteria

The pilot succeeds if every check passes and both runners finish the three steps with all files. A failing check
is fixed and the job re-run before any full run is defined. The timings set the full runs: P6 at 154 checkpoints
and P5 at 12 checkpoints × 8 times the pilot's family count.

## Time and cost

Not yet measured; estimated from `pythia70m-pilot` on one H100 (a clean forward over 1024 families of a cell
about 2.5 s; a patched forward over 8192 families about 3.5 s): checks about 15 min (three downloads, small
batches, 96 extra forwards for the W_O identity); P6 about 6 min per step (14 distance cells with light patches,
two primary cells with all-position moments) = 18 min; P5 about 322 patched forwards × 0.45 s ≈ 2.5 min per cell
and step, × 4 cells × 3 steps = 30 min. With 10 min setup, about 75 min; cap 2.5 h. Only H100/H200 are listed
because FP32 without TF32 is about 3× slower on an A100, so timings would not transfer and the cap would be
tight; `info.json` records the GPU. One H100 at $3–4.4/h: about $4, at most $11 at the cap (H200 similar), under the $15
budget. Peak GPU memory: P6 holds per-block moments (3 conditions × 32 blocks × 8 sites × 129 positions × 512 ×
8 bytes ≈ 1.3 GB per cell, two at a time) and a batch of 128 families at every position (1.6 GB, about 5 GB with
float64 copies); P5 a batch of 256 families (about 4 GB); both well under 40 GB. One process per GPU; threads at
the default (`ORCH_CPUS`).

If P6 comes out over 1.5× the estimate, nothing changes in the pilot; the full run's GPU count is sized from the
measured time.

## If something fails

- A check fails: read the log, fix the code on the coordinator, `orch push`, re-run the checks job (decided
  without asking). The runner jobs start only after the checks pass.
- Out of GPU memory: lower `--bs_p6` / `--bs_p5` (an amendment).
- Hub download fails: `pythia.run.fetch` retries four times; if a step still fails the runner logs it and continues.
- At the cap: each step folder is complete once its `DONE` exists; the runner jobs are re-run on a new worker for
  the missing steps.

## Fixed rules

- The manifest, the select/eval split (first 25% of the families used / the rest) and the three steps.
- Float32 with TF32 off.
- Check thresholds: 1e-4 × max(1, max |m0|) for every P5 identity; synthetic autocorrelation error < 0.03; pooled
  moments equal joint moments to 1e-5; paired difference before the source ≤ 1e-10 × its largest value; decoder
  synthetic accuracy > 0.95; label-shuffled accuracy within 4 SE of 0.5. Changing one is an amendment that states
  the measured error and why it is float error rather than a bug.

## Notes for the full runs

- `prompts.split(F)` takes the first 25% of the families used, so the P6 d = 32 distance cell (the primary cell's
  first 1024 families) treats families 256–1023 as eval while the 8192-family analyses treat them as select. No
  head or layer chosen on the primary cell's select split is read out on the d = 32 distance cell's eval.
- The distance-cell decoder is fit on 512 rows in 512 dimensions; its accuracy is compared only across the
  1024-family distance cells, never against the 8192-family primary cell.

## Questions asked before launch

None: the user's brief gives the design and a standing go-ahead for every experiment in it with no compute cap
(PLAN.md ground rule 2); this is the pilot the worker prompt asks for.

## Review

Experiment-reviewer (2026-12-02): one P1, six P2. Changes:
- P1, decoy and unrelated-position patches are zero by construction in decoy-first cells: P5 now also runs on the
  two source-first d = 32 cells (1024 families each), where the decoy pair lies between source and query; the
  definition says the pre-source patches in decoy-first cells are code checks only.
- P2, runner jobs skipped the pip install: added to every job.
- P2, A100 timings would not transfer: GPU list is H100/H200 only.
- P2, tolerances not fixed: listed under Fixed rules.
- P2, the self-patch check was overclaimed: reworded, and an exact W_O identity check for the per-head groups added.
- P2, code provenance null on workers: code committed before launch and `sha256sum` of the code written to this folder.
- P2, split shift between 1024- and 8192-family analyses and the small distance-cell decoder: noted under "Notes
  for the full runs".
- P2, two P5 time estimates: made consistent.

## Amendments

- 2026-12-02 01:20 UTC, after the first checks job (119/124 pass). (1) The P6 synthetic autocorrelation check failed
  with error 0.179, all of it at τ = 0: the analytic reference a_p a_q / sqrt((a_p²+s²)(a_q²+s²)) is wrong at
  p = q, where the noise is shared and c(0) = 1 by definition; at every other lag the estimator agrees to 0.007
  (verified with a numpy reimplementation on the coordinator). The reference is fixed (c(0) = 1); the 0.03
  tolerance is unchanged. (2) The W_O identity for per-head patches passed at steps 0 and 1000 (max error 3e-6 and
  4e-5 logits) but missed by 0.012–0.021 logits at step 143000 (threshold 1e-4 × max|m0| ≈ 0.0025). The identity is
  exact in exact arithmetic, and step 143000 is where pythia70m-pilot measured large float32 amplification
  (2e-6 input → 2e-3 at layer 3). Now tested two ways: in float64 (whole model cast; tolerance 1e-5 × max|m0|, set
  by storing patch outputs in float32), which decides whether the indexing is right, and in float32 with tolerance
  2e-3 × max|m0| (≈ 0.05 logits at step 143000, about 2.5× the largest measured miss). All other thresholds unchanged.

## Outcome

- Checks: 127/127 pass after the amendment (W_O identity holds to 4.6e-7 logits in float64 at step 143000; float32
  misses of 0.012-0.021 logits there are round-off). Built-in nulls (pre-source patches, key patch at l=0,
  self-patch) are exactly 0.0.
- Both runners finished all three steps. Timing on one H100: P6 194-202 s per checkpoint at full counts; P5 162 s
  per 1024-family cell and checkpoint (all 322 patched forwards). Outputs: P6 39 MB per step, P5 about 18 MB per
  1024-family cell.
- One analysis bug found on the pilot outputs and fixed before the full run: `analyze_p6` signed the light patches a
  second time (they are already signed by `pythia.measure`), which cancelled them; an assertion now checks that the
  source patch at layer 0 equals Δ per family.
- Cost: one H100 for about 1 h 20 min, about $6 (budget $15). Write-up: [README.md](README.md).
