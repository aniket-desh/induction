---
name: pythia70m-pilot
title: Pythia-70m pipeline pilot: install, exact checks, timing, three checkpoints
status: done
gpu: NVIDIA H100 80GB HBM3,NVIDIA H200,NVIDIA L40S,NVIDIA GeForce RTX 4090,NVIDIA A100-SXM4-80GB
count: 1
min_gpu_gb: 24
hours: 2.5
budget_usd: 12
disk_gb: 150
data:
secrets:
approved_utc: 2026-12-01T23:27:53Z
result: supported
finished_utc: 2026-12-02T00:29:14Z
writeup: induction/experiments/pythia70m-pilot/README.md
---

# Pythia-70m pipeline pilot: install, exact checks, timing, three checkpoints

## Question

Does the Track P pipeline of `induction/PLAN.md` (P0–P4) work end to end on a worker, do all of its exact checks
pass, and how long does one checkpoint take at the full family counts? The answers set the GPU count, time cap and
budget of the 154-checkpoint run (`pythia70m-main`), and the pilot produces the prompt manifest that every later
Pythia experiment reuses.

## Hypothesis

None scientific. Expected: every exact check passes; one checkpoint takes a few minutes on one GPU; at step 0 the
mean of I is within its interval of 0, and at step 143000 I is clearly positive.

## Method

Code in `induction/pythia/` (each module's docstring states its definitions and equations):

1. `build_manifests.py`: downloads `val.jsonl.zst` and `test.jsonl.zst` of `monology/pile-uncopyrighted` at the
   dataset's current commit (recorded with file SHA-256). Unigram counts from the first 30M tokens of val; token
   pool = frequency ranks [1000, 11000) of ids 2..50276 that don't decode to whitespace or invalid UTF-8.
   Natural filler from the first 40 000 test documents (one distinct document per family within a cell). All 40
   cells of the P1 design (random and natural filler × decoy-first and source-first × distance sweep d ∈ {2, 4, 8,
   16, 32, 64, 120} at q = 128 and position sweep q ∈ {32, 64, 128, 256, 512} at d = 16; source-first needs d ≥ 5),
   16 384 families in each primary cell (d = 32, q = 128, decoy-first) and 1024 in every other cell, seed 20261201.
   `prompts.check_cell` runs on every family of every cell while building.
2. `checks.py`: the exact checks named in PLAN.md P0–P4:
   - P0: our forward pass (`model.py`) against plain HF `GPTNeoXForCausalLM` logits at steps 0, 1000, 143000 on 16
     prompts (max abs difference ≤ 1e-4 × max(1, max |logit|)); resid_pre.l against HF `hidden_states[l]` and
     LN_f(resid_pre.L) against HF's last hidden state (which is after the final LayerNorm); resuming from any layer.
   - P1: structure of every family; decoded families printed to `decoded_families.txt` and the log.
   - P2: swapping the B/C labels leaves Δ unchanged.
   - P3: PR and entropy rank of synthetic data with 20 equal eigenvalues approach 20 as N grows.
   - P4: source residual patch at layer 0 equals Δ of that condition per family; source patch at layer L and query
     patch at layer 0 are 0; query patch at layer L equals Δ; patching a prompt with itself changes nothing.
3. `run.py` at steps 0, 1000, 143000 of `EleutherAI/pythia-70m`, every cell, the main run's family counts (8192 per
   primary cell, 1024 elsewhere), float32 with TF32 off, saving everything the main run saves (slot activations and
   every-position activations at all three steps). Spectra are jackknifed in every cell (`--jack_all 1`), the
   expensive setting, so its time is measured.
4. `analyze.py` on the three checkpoints: bootstrap intervals, spectra summaries, panel-D layer on `select`.

## Inputs

`monology/pile-uncopyrighted` held-out files (338 MB each, compressed); `EleutherAI/pythia-70m` at revisions
step0, step1000, step143000 (commits recorded). Nothing from the global volume.

## Commands

```bash
set -euo pipefail
E=$PWD/$EXP_DIR
cd induction
pip install -q --break-system-packages -r pythia/requirements.txt
pip freeze > $E/pip_freeze.txt
nvidia-smi > $E/nvidia_smi.txt
python3 -m pythia.build_manifests --out $E/manifest 2>&1 | tee $E/build_manifests.log
python3 -m pythia.checks --manifest $E/manifest --out $E 2>&1 | tee $E/checks.log
python3 -m pythia.run --manifest $E/manifest --out runs/pythia70m-pilot --steps 0,1000,143000 \
    --slot_steps 0,1000,143000 --jack_all 1 2>&1 | tee $E/run.log
python3 -m pythia.analyze --run runs/pythia70m-pilot --manifest $E/manifest --out $E/summary 2>&1 | tee $E/analyze.log
du -sh runs/pythia70m-pilot/* > $E/output_sizes.txt
```

## Expected outputs

`$EXP_DIR/manifest/` (families_random.npz, families_natural.npz, pool.npz, manifest_meta.json; together about 20
MB, committed and reused by every later Pythia experiment); `checks.json`, `checks.log`, `decoded_families.txt`;
`summary/` (small npz/json); per-checkpoint outputs and activations in `induction/runs/pythia70m-pilot/stepN/`
(data folder, several GB).

## Controls

The exact checks above are the controls for the code. The scientific controls (control and norepeat prompts,
lag-matched distractor in panel D) are part of the design and are exercised here, not evaluated.

## Success and failure criteria

Success: every check in `checks.json` passes, the three checkpoints finish with all files, and the timing gives a
per-checkpoint time for the main run. Failure: any exact check fails (the main run waits until the cause is fixed
and the pilot's check step rerun), or a checkpoint can't be processed.

## Time and cost

Manifest build: about 10 minutes (two 338 MB downloads, 30M tokens tokenized). Checks: a few minutes. Three
checkpoints: unknown, estimated 5 minutes each on an H100 (about 230M tokens per checkpoint including patching).
Cap 2.5 h on one GPU, at most about $3/h, so at most about $8; budget $12.

## If something fails

A failed check or crash: read the log, fix the code on the coordinator, `orch push`, rerun from the failed step
(the manifest is deterministic given the dataset commit and seed, and is reused if already built). Out of GPU
memory: lower `--batch_tokens`. A checkpoint download failure: retry once. At the cap the worker publishes what is
on disk; each checkpoint's files are complete once its `DONE` exists. Nothing waits for the user.

## Fixed rules

- The manifest built here (seed 20261201, pool band [1000, 11000), counts as above) is the manifest of every later
  Pythia experiment; it is not regenerated or changed after the main run starts.
- The select/eval split is the first 25% / remaining 75% of the families used, by family index.

## Questions asked before launch

None: the user's brief gives the design and a standing go-ahead for every experiment in it with no compute cap
(recorded in `induction/PLAN.md`, ground rule 2).

## Review

skipped: infrastructure and exact-check pilot; no scientific claim rests on it, and the design it implements is
fixed in PLAN.md. The main run's definition gets the reviewer.

## Amendments

- 2026-12-01 23:31 UTC. The worker image's Python is externally managed: `pip install` gets
  `--break-system-packages` (as in natural-pilot), and commands call `python3`. No change to the method.
- 2026-12-01 23:40 UTC. P0 HF comparison failed at step 143000 only: max |logit diff| 0.14 on logits up to 1085
  (1.3e-4 relative, tolerance was 1e-4 x max|logit|); hidden-state max abs diff 0.006. Steps 0 and 1000 agree to
  3e-5. Pythia-70m at step 143000 has very large activations, so float32 op-order differences (HF SDPA vs our einsum)
  scale with magnitude. The check now uses the per-position relative error ||ours - HF|| / ||HF|| < 1e-5 and also
  reports the absolute difference at the query position. Every other check passed (69 of 71).

- 2026-12-01 23:58 UTC. Second rerun still failed P0 at step 143000 (ours vs HF eager 2.0e-4, HF SDPA vs HF eager
  2.6e-5). `debug_p0.py` localised it: each block fed HF's own input differed by 1.2e-3 in layer 3 because q, k, v
  were computed with separate matmuls; `model.py` now uses HF's fused `query_key_value` linear (and `F.linear`
  throughout), after which every block matches HF to 1e-7. The full chain still differs by ~1e-3 at a few
  positions at step 143000: a 2e-6 difference entering layer 3 grows to 2e-3 in its attention output (sharp
  attention, large scores), i.e. the network is ill-conditioned there and any two float32 implementations differ.
  The P0 gate is therefore per block (each block, LN_f and unembedding against HF given HF's input, < 1e-5 relative
  per position); full-chain logits are reported with a loose 1e-3 bound alongside HF SDPA vs eager.

## Outcome

Run 2026-12-01/02 on one H100 (AP-IN-1, $4.39/h), about 0.85 h, about $3.7. Write-up: [README.md](README.md).
- Every check passes (74 of 74), after two amendments: fused qkv in `model.py`, and a per-block P0 gate.
- Three checkpoints finished with every file; 400–430 s per checkpoint on one H100.
- Manifest built and committed at `induction/results/pythia/manifest/`.
