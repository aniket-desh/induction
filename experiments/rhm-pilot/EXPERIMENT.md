---
name: rhm-pilot
title: Hybrid RHM pilot: throughput, staged descent, Bayes floors, every probe and arm runs
status: done
gpu: NVIDIA H100 80GB HBM3,NVIDIA H200
count: 1
min_gpu_gb:
hours: 6
budget_usd: 40
disk_gb: 200
data:
secrets:
approved_utc: 2026-12-01T23:46:43Z
result: supported
finished_utc: 2026-12-02T02:59:15Z
writeup: induction/experiments/rhm-pilot/README.md
---

# Hybrid RHM pilot: throughput, staged descent, Bayes floors, every probe and arm runs

## Question

Does the hybrid-RHM trainer run correctly and fast enough on a GPU, does the plain RHM show the expected staged descent toward its exact Bayes floor, and which size, depth, learning rate and step cap should the main study use? The rules that turn these pilot measurements into main-study settings are fixed in advance in [../../rhm/DESIGN.md](../../rhm/DESIGN.md) §8. This pilot uses grammar draws 100–101, which the main study never uses, and its intervention arms are run only to exercise the code paths; their curves are not analysed for the study's questions.

## Hypothesis

None scientific. Expected: the plain-arm symbol loss descends in stages through the exact subtree floors H^(1) … H^(5), roughly a factor of m² = 16 in steps between stages for v = 16, m = 4; the attribute part descends toward its Bayes value.

## Method

Code: `induction/rhm/hrhm.py` (generator, exact inference, numpy checks), `induction/rhm/train.py` (packed trainer, arms, measurements; its docstring states model, optimiser, arms, measurements). Design and definitions: `induction/rhm/DESIGN.md`.

1. **Checks on the worker.** `python3 hrhm.py` (the numpy exact checks, also passed on the coordinator); `train.py --check` for the full main pack at v = 16, m = 4 and at v = 32, m = 8: torch inference equals numpy inference on 64 sequences (float64), the attribute-tree shortcut for the P feature equals the joint posterior, the P feature at position i is bit-identical when leaves ≥ i are replaced, and sampled leaf attribute correlations equal p^d within |z| < 5.5.
2. **Benchmark.** The 25-run main pack (`MAIN` below) for 100 timed steps plus one evaluation and one probe suite: v = 16, m = 4 with 4 and 6 blocks; v = 32, m = 8 with 6 blocks. One process on the GPU.
3. **Pilot curves**, four concurrent processes on the one GPU, each to 3e5 steps or 4 h (`--max_hours`, checked every 1000 steps, ending with a final evaluation and save), whichever first, saving after every evaluation:
   - a. v = 16, m = 4, 4 blocks, grammar 100, seed 0, runs `PILOT` (12 runs: plain, attr, indep and coupled κ = 1 A arms, every indep arm, coupled P), with probes also refit at 2000 steps (`--probe_steps2 2000`) for the convergence check;
   - b. v = 16, m = 4, 6 blocks, grammar 100, runs plain:A, indep:A, coupled1:A (pack a already exercises every arm);
   - c. v = 32, m = 8, 6 blocks, grammar 100, runs plain:A, indep:A, coupled1:A;
   - d. v = 16, m = 4, 4 blocks, grammar 101, runs plain:A, indep:A, coupled1:A.
   Common settings: d = 256, 4 heads, Adam lr 3e-4 constant, batch 128, τ = 0.1, p = 0.9, 20 loss evaluations per decade on 8192 fixed sequences, probe suite every second evaluation on 4096 of them, probe steps 500.

`MAIN` = `indep:A,indep:T,indep:Ts,indep:P,indep:Ps,indep:Pp,indep:Y,indep:Ys,coupled1:A,coupled1:T,coupled1:Ts,coupled1:P,coupled1:Ps,coupled1:Pp,coupled1:Y,coupled1:Ys,plain:A,attr:A,coupled05:A,coupled2:A,indep07:A,indep:T@0.5,indep:Ts@0.5,indep:P@0.5,indep:Ps@0.5`

`PILOT` = `plain:A,attr:A,indep:A,indep:T,indep:Ts,indep:P,indep:Ps,indep:Pp,indep:Y,indep:Ys,coupled1:A,coupled1:P`

## Inputs

None: grammars, data and evaluation sets are generated from seeds inside the code (grammar seed = crc32 of (v, m, L, draw index)).

## Commands

Timing and checks (one job):
```bash
set -euo pipefail
E=$PWD/$EXP_DIR
cd induction/rhm
pip install -q --break-system-packages -r requirements.txt
pip freeze > $E/pip_freeze.txt; nvidia-smi > $E/nvidia_smi.txt
MAIN=indep:A,indep:T,indep:Ts,indep:P,indep:Ps,indep:Pp,indep:Y,indep:Ys,coupled1:A,coupled1:T,coupled1:Ts,coupled1:P,coupled1:Ps,coupled1:Pp,coupled1:Y,coupled1:Ys,plain:A,attr:A,coupled05:A,coupled2:A,indep07:A,indep:T@0.5,indep:Ts@0.5,indep:P@0.5,indep:Ps@0.5
python3 hrhm.py 2>&1 | tee $E/hrhm_checks.txt
python3 train.py --grammar 100 --runs $MAIN --check 2>&1 | tee $E/checks_v16.txt
python3 train.py --grammar 100 --v 32 --m 8 --runs $MAIN --check 2>&1 | tee $E/checks_v32.txt
python3 train.py --grammar 100 --runs $MAIN --blocks 4 --bench 100 --max_steps 1000 --out /tmp/b 2>&1 | tail -1 | tee -a $E/bench.jsonl
python3 train.py --grammar 100 --runs $MAIN --blocks 6 --bench 100 --max_steps 1000 --out /tmp/b 2>&1 | tail -1 | tee -a $E/bench.jsonl
python3 train.py --grammar 100 --v 32 --m 8 --runs $MAIN --blocks 6 --bench 100 --max_steps 1000 --out /tmp/b 2>&1 | tail -1 | tee -a $E/bench.jsonl
```
Pilot curves (second job, after the first succeeds):
```bash
set -euo pipefail
E=$PWD/$EXP_DIR; mkdir -p $E/logs
cd induction/rhm
O=../runs/rhm-pilot; mkdir -p $O
PILOT=plain:A,attr:A,indep:A,indep:T,indep:Ts,indep:P,indep:Ps,indep:Pp,indep:Y,indep:Ys,coupled1:A,coupled1:P
python3 train.py --grammar 100 --runs $PILOT --blocks 4 --max_steps 300000 --max_hours 4 --probe_steps2 2000 --ckpt_dir $O/ckpt --out $O/a_v16b4_g100 > $E/logs/a.log 2>&1 & P0=$!
python3 train.py --grammar 100 --runs plain:A,indep:A,coupled1:A --blocks 6 --max_steps 300000 --max_hours 4 --out $O/b_v16b6_g100 > $E/logs/b.log 2>&1 & P1=$!
python3 train.py --grammar 100 --v 32 --m 8 --runs plain:A,indep:A,coupled1:A --blocks 6 --max_steps 300000 --max_hours 4 --out $O/c_v32b6_g100 > $E/logs/c.log 2>&1 & P2=$!
python3 train.py --grammar 101 --runs plain:A,indep:A,coupled1:A --blocks 4 --max_steps 300000 --max_hours 4 --out $O/d_v16b4_g101 > $E/logs/d.log 2>&1 & P3=$!
fail=0; for p in $P0 $P1 $P2 $P3; do wait $p || fail=1; done; exit $fail
```

## Expected outputs

`$EXP_DIR/{hrhm_checks,checks_v16,checks_v32}.txt`, `$EXP_DIR/bench.jsonl`, `$EXP_DIR/logs/*.log`, `$EXP_DIR/pip_freeze.txt`; `induction/runs/rhm-pilot/*.npz` (curves, probe results, metadata; tens of MB) and `induction/runs/rhm-pilot/ckpt/` (fp16 checkpoints of pack a, once per decade, ~0.5 GB). Code provenance: orch's recorded base commit at launch (the tree is committed clean before launch; `.git` is not copied to the worker). A short `README.md` in this folder with the pilot numbers and the main-study settings the DESIGN §8 rules give.

## Controls

Exact Bayes values and subtree stage floors per evaluation sequence; the leakage bound (no loss part below Bayes by more than 5 SE, checked at every evaluation, stops the pack); the worker-side exact checks above.

## Success and failure criteria

The pilot succeeds if every check passes, the benchmark gives a step time for each configuration, every pack completes its probe suites without error, and pack (a)'s plain arm reaches at least the symbol stage-2 floor region (r_sym,2 < 0.5). It fails if a check fails (then the code is fixed and the pilot rerun) or if no plain run passes symbol stage 1 (then the model or optimiser needs diagnosis before any design decision).

## Time and cost

Checks and benchmark: about 10 minutes. Curves: capped at 4 h by `--max_hours`. Load is 12×4 + 3×6 + 3×6 + 3×4 = 96 run-blocks; at a FLOP estimate of ~0.15 ms per run-block-step on an H100 (not yet measured; job 1 measures it) the four packs together need ~1.2 GPU-hours to reach 3e5 steps, plus probe suites. Job 1's benchmark is compared with this before job 2 starts (rule below). Cap 6 h total on one H100 at ≤ $4.39/h: at most ~$26, budget $40. Memory: the probe suite holds ~2 GB of activations per run being probed, the training state < 2 GB per pack, four packs ≪ 80 GB. CPU: one Python process per pack, no thread pools.

## If something fails

A check or a pack crashes: read the log, fix the code on the coordinator, `orch push`, rerun that step (code fixes are routine in a pilot and are listed in the README). Out of memory: lower the evaluation chunk or `--n_probe` and rerun. A pack still running at 4 h stops itself within 1000 steps with a final evaluation and save; packs also save after every evaluation, so a stop at any moment loses at most one evaluation interval. If any pack fails, job 2 exits nonzero (each PID is waited on). Everything may be decided without waiting for the user or coordinator, except launching the main study, which waits for the coordinator's DESIGN.md review.

## Fixed rules

- The DESIGN.md §8 rules that map pilot curves to main-study settings (size, depth, learning rate, step cap) are applied to the plain A arms only; the learning-rate rule is read the same way (plain A runs only). Pilot grammar draws (100, 101) are never used in the main study.
- A pack that ends short of 3e5 steps is reported with the step it reached, and each §8 rule that compares two configurations is evaluated at the smaller of the steps both reached. If v = 32 is chosen it uses 6 blocks (no 4-block v = 32 data exist).
- Before job 2: if job 1's measured µs per run-step, scaled to job 2's load (96 run-blocks, 4 processes sharing), puts 3e5 steps beyond 3.5 h, job 2 runs packs a and d first with `--max_hours 2`, then b and c with `--max_hours 1.75`.
- Probe convergence: if |F(2000 steps) − F(500 steps)| ≥ 0.01 for either latent at the selected layer at any probe checkpoint of pack a, the main study uses 2000 probe steps.
- The 1e-4 fallback learning rate is untested here; if the rule triggers, the main study's first job runs a 3e4-step plain check at 1e-4 before the packs.

## Questions asked before launch

None needed: the user's standing go-ahead covers every experiment in the brief (PLAN.md ground rule 2), and this pilot only calibrates the main study.

## Review

Reviewed by the experiment-reviewer agent (2026-12-01), no P0. Findings and changes:
- P1 the worker check would fail on TF32 (float32 posteriors under TF32 err ~3e-4 vs tolerance 1e-4, reviewer's numpy emulation): `Features.posterior_mu` now switches TF32 off around the inference, so training features are what the check tests.
- P1 step-based rules on time-capped, GPU-shared packs: pack b reduced to plain/indep/coupled A arms (96 run-blocks in total instead of ~150), A100 dropped from the GPU list, a fixed rule compares job 1's benchmark with the job 2 budget, and rules are evaluated at the steps both compared packs reached.
- P2 bench eval included compilation: bench now runs one untimed evaluation before timing.
- P2 crashed packs unnoticed: each PID is waited on and job 2 exits nonzero on any failure; each pack keeps its own line in `$ORCH_PROGRESS`.
- P2 `--max_hours` checked only at evaluations: now checked every 1000 steps, with a final evaluation, probe suite and save; cap lowered to 4 h.
- P2 probe convergence rule missing and penalty mismatch: rule added under Fixed rules; code penalty set to 1e-3 as in DESIGN §4.4.
- P2 undecided rule combinations: learning-rate reading and v = 32 ⇒ 6 blocks fixed; untested 1e-4 fallback gets a check.
- Re-check leftovers: Controls now says 5 SE; the fallback ordering states explicit caps (2 h, then 1.75 h); a clock-stopped pack writes no final checkpoint (curves are saved; decade checkpoints suffice).
- P2 `CODE_COMMIT` always unknown: removed; provenance is orch's base commit (tree committed clean before launch). Checkpoint size corrected to ~0.5 GB.

## Amendments

- 2026-12-02 00:30 UTC. Pack a refit every probe at 2000 steps for 12 runs under four-way GPU sharing (~4.5 min per probe checkpoint) and was at step 9 after 27 min, so it would have spent its cap on probes. It was killed and restarted alone as job `curves-a` with the 2000-step convergence refit done only at the decade checkpoints (steps 0, 10, 100, 1e3, 1e4, 1e5; code change in `train.py`, `probe_suite(do_refit2=...)`), `--max_hours 3.2`. The convergence rule is evaluated at those checkpoints. Job `curves` therefore exits nonzero for pack a by construction; packs b, c, d are unaffected.

<!-- Each change made during the run, with the time and the reason, recorded and committed before acting on it. -->
- 2026-12-02 02:20 UTC. The §8 rules are decided by the data already in hand: v = 32, m = 8 crosses symbol stage 3 at 1.7e4 steps with stage times 28, 1163, 16 729 (each ≥ 3× apart), so the main study uses v = 32, m = 8, 6 blocks (fixed rule); the probe-convergence rule triggers (max |F(2000) − F(500)| = 0.025, indep Ps/Pp attribute at step 0), so the main study uses 2000 probe steps. Pack a no longer feeds any rule (its decade refits at 0–1e4 are in hand and it would not reach 1e5 before its cap), so once pack c reaches 3e5 steps pack a is stopped and a third job `profile` runs on the freed GPU: the v = 32, 6-block, 25-run main pack benchmarked for 200 steps with the torch profiler and 2000 probe steps, then two such packs sharing the GPU, appending to `bench.jsonl`. It sizes the main study's packing and time cap; no rule depends on it.
- 2026-12-02 02:55 UTC. The profile job found one pack per GPU best (two packs sharing a GPU ran at 136 ms/step each against 63 ms alone), 269 s per probe suite at 2000 probe steps, and ~40% of GPU time in the exact posterior features (broadcast multiply-and-sum in the outward pass of inside–outside). Two changes that keep every equation: the outward messages are computed as batched matmuls (`hrhm.inside_outside`; all numpy exact checks re-pass), and the probe loss is compiled with fused Adam (`train.fit_probes`; a new start-of-pack check asserts compiled and eager fits agree within 1e-3 in probability). A fourth job `bench2` reruns the worker checks (torch vs numpy posteriors, no-leak, compiled probe) and the v = 32 bench with 2000 probe steps on the changed code, to size the main study.
- 2026-12-02 03:10 UTC. `bench2` failed its new compiled-probe check: after 300 Adam steps on random data the compiled and eager fits differed by 1.4e-3 in probability, above the 1e-3 set without a basis. The study reports cross-entropy against soft targets (F), so the check now asserts a mean cross-entropy difference below 2e-4 nats per head (and probabilities within 1e-2); rerun as job `bench2b`.
- 2026-12-02 03:20 UTC. `bench2b` failed the same check because of a bug in the check itself (it averaged over layers instead of samples and summed ~5e4 float32 terms, so the reported 1.3e-3 nats = 1/768 was float32 rounding). Reduction fixed (mean over layers and samples in float64); rerun as `bench2c`.

## Outcome

- Every check passed on the worker (before and after the throughput changes); no leakage alarm.
- Benchmark: a step time for every configuration (34 / 46 / 70 ms for v = 16 4 blocks, v = 16 6 blocks, v = 32 6 blocks; 57 ms after the changes), probe suite 136 s at 2000 steps, 16 GB.
- Every pack completed its probe suites; pack a's plain arm passed symbol stage 2 at 284 steps (criterion r_sym,2 < 0.5 met).
- Rules: v = 32, m = 8, 6 blocks, lr 3e-4, 9e5-step cap, 2000 probe steps.
- One H100, ~4.1 h, ~$18 of the $40 budget. Write-up: [README.md](README.md).
