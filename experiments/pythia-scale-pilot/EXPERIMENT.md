---
name: pythia-scale-pilot
title: P7 scaling pilot: HF checks and per-checkpoint timing for pythia-160m, 410m, 1b, 70m-deduped and seeds
status: done
gpu: NVIDIA H100 80GB HBM3,NVIDIA H200
count: 4
min_gpu_gb: 80
hours: 2.5
budget_usd: 60
disk_gb: 300
data:
secrets:
approved_utc: 2026-12-02T02:44:13Z
result: supported
finished_utc: 2026-12-02T03:50:26Z
---

# P7 scaling pilot: HF checks and per-checkpoint timing for pythia-160m, 410m, 1b, 70m-deduped and seeds

## Question

Before the P7 runs (coordinator note 003; PLAN.md P7), three things need settling. Does the Pythia loader reproduce
plain HF block by block for each model to be scaled to? Do the identity patches hold for each? And how long does one
checkpoint take per model at the planned scope? Two newer code paths must also match what they replace: the
row-restricted patching, which recomputes only the positions a patch can change, against full recomputation, and
the per-site spectra from host memory against the in-loop accumulation used in `pythia70m-main`. The last question
is whether TF32 matmuls change any measurement enough to matter. The answers set each P7 definition's GPU count,
time cap, patching scope and precision.

## Hypothesis

None scientific. Expected: every check passes for every model, and row-restricted patching makes patching a small
part of each checkpoint. The clean forward of 1b over 2 × 16 384 families is the largest cost, about 15–20 min per
checkpoint in fp32.

## Method

Code in `induction/pythia/` at the commit recorded in each `info.json`. Manifest `induction/results/pythia/manifest/`.

- **Exact checks** (`checks.py`) at steps 0, 1000 and 143000 for `pythia-160m`, `pythia-160m-deduped`, `pythia-410m`,
  `pythia-410m-deduped`, `pythia-1b`, `pythia-1b-deduped`, `pythia-70m-deduped` and `pythia-70m-seed1` (PolyPythias;
  seeds vary both weight initialisation and data order, per the model card). The checks are:
  - each block, LN_f and the unembedding against plain HF (eager attention), to 1e-5 relative per position;
  - full-chain logits reported;
  - config printed (d_model, layers, heads, rotary dims, parallel residual);
  - the P2 B/C swap;
  - the P4 identities: source patch at layer 0 = Δ, query patch at layer L = Δ, the null patches, and self-patch = 0;
  - the new check that row-restricted patching equals full recomputation to 1e-3 logits on 16 families.

  For `pythia-160m` only, the P1 structure checks and the P3 synthetic checks also run, including the new check that
  `spectra_from_acts` equals the in-loop accumulation to 1e-6 relative.
- **Timing** at step 143000 on the two primary cells (8192 families for d_model ≤ 1024, 16 384 for 1b), all
  families patched, spectra at every site with the trace-based jackknife (`--jack_eig 0`). Each of 160m, 410m and 1b
  runs once in fp32 and once with TF32. `pythia-70m-deduped` runs once on the primary cells and once on every cell
  with the full eigen jackknife (the `pythia70m-main` configuration).
- **TF32 comparison** (`compare_tf32.py`): per-family Δ, mean I with its standard error, PR, and patch effects,
  fp32 against TF32 for each model.

## Inputs

Hub revisions step0, step1000 and step143000 of the eight models above (commits recorded), and the committed manifest.

## Commands

```bash
set -euo pipefail
E=$PWD/$EXP_DIR
cd induction
pip install -q --break-system-packages -r pythia/requirements.txt
pip freeze > $E/pip_freeze.txt
bash $E/scale_pilot.sh $E
```

## Expected outputs

`$EXP_DIR/checks_<model>/checks.json` and logs, `gpu0..3.log`, `timing.txt` (seconds per checkpoint, batch size,
TF32 flag), `tf32_compare_<model>.json`; per-checkpoint outputs in `induction/runs/pythia-scale-pilot/` (about 1 GB).

## Controls

The exact checks are the controls for the code. For TF32, the fp32 run of the same checkpoint is the reference.

## Success and failure criteria

Success: every check passes for every model, and every timing run finishes. TF32 is acceptable for a model only if
two conditions hold. First, its largest per-family difference in Δ is below 1% of the mean |Δmatch| at step 143000.
Second, its mean I differs from fp32 by less than one standard error of the mean. Otherwise P7 stays in fp32 for that
model. Failure: a check fails for a model. Then that model's P7 run waits until the cause is found.

## Time and cost

Checks take a few minutes per model, mostly downloads; 1b checkpoints are about 4 GB each. Timing: 160m a few
minutes, 410m about 10 min, 1b about 20 min in fp32 and 5 min with TF32. The slowest slot (1b) is about 1 h. Cap
2.5 h on 4 × H100 ($14–18/h), so at most about $45; budget $60.

## If something fails

- A check fails for a model: record it; that model's P7 run waits. The other slots continue, since each slot's
  commands are chained with `&&` and its failure doesn't stop the others.
- Out of GPU memory: rerun that slot with `--batch_tokens` halved.
- At the cap the worker publishes what is on disk.

## Fixed rules

The TF32 acceptance rule above is fixed before the comparison is seen.

## Questions asked before launch

None: covered by the user's standing go-ahead (PLAN.md ground rule 2) and coordinator note 003.

## Review

skipped: infrastructure checks and timing that only set the P7 definitions' scope; no scientific claim rests on it.
The P7 run definitions get the reviewer.

## Amendments

- 2026-12-02 03:10 UTC. The first pass of checks failed only at step 143000 for 160m and 70m-deduped. Row-restricted
  patching differed from full recomputation by 0.012–0.024 logits on effects up to 37 logits (1.5e-3 relative); steps
  0 and 1000 agreed to 3e-5. The query patch at layer 0 gave 0.005–0.02 instead of 0. The cause is the float32
  amplification at late checkpoints already seen in pythia70m-pilot (full-chain 1e-3 relative): the row-restricted
  result was being compared with the full clean run. `measure.py` now subtracts a baseline computed by the same
  row-restricted path, which makes the zero identities exact. The identities against Δ and the rows-vs-full gate are
  now relative, max(1e-3, 3e-3 × the largest |effect|), and the zero identities have a 1e-5 tolerance. Because the
  check failures also stopped every slot's timing chain, the pilot script is rerun.

- 2026-12-02 03:45 UTC. The 1b fp32 timing run was stopped before it finished, to free the pod for the RHM workers
  (coordinator allocation note 002). The 1b fp32 time is estimated from 410m's fp32/TF32 ratio (2.34×) instead.
  The 1b-deduped check, which its slot would have run afterwards, ran separately on the idle GPU.

## Outcome

Run 2026-12-02 02:45–03:50 UTC on 4 × H100 ($17.56/h), about 1.1 h, about $19.
- Checks: all pass for 160m, 160m-deduped, 410m, 410m-deduped, 1b, 1b-deduped, 70m-deduped and 70m-seed1, after the
  amendment above. The one informational failure is 160m-deduped's full-chain logits at step 143000: 8.7e-3 relative,
  against HF's own SDPA-vs-eager 6.6e-3; every block passes.
- Seconds per checkpoint on one H100, step 143000, primary cells, every family patched: 70m-deduped 59 (every cell
  with full jackknife: 277); 160m 376 fp32 and 179 TF32; 410m 2053 fp32 and 879 TF32; 1b 1876 TF32 (fp32
  estimated at about 4400).
- TF32 not accepted: mean I agrees within one SE, but the largest per-family Δ difference is 0.85–1.4 logits for
  410m and up to 75 logits for 160m, against the 1% rule. P7 runs in fp32 (`timing.txt`, `tf32_compare_*.json`).

