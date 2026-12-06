# Status: spread-70m / spread-llama / spread-160m

Plan: `coordination/prompt-spread.md`, approved 2026-12-06 ("if A results are solid, proceed with B and C").

**Projected project total:** about $1,706 before this work. Caps raised on 2026-12-06 16:25 UTC (relayed user
instruction): A $10, B $3, C $20, whole plan at most $33, project total under $1,750. Current projection: A $6.06, so
about $1,712, plus B (at most $3) and C (at most $20): at most $1,735.

| stage | experiment | state | spend |
|---|---|---|---|
| A | spread-70m (pythia-70m, 154 checkpoints) | done; gate passed ([README](README.md)) | $6.06 |
| B | spread-llama (Llama-3.1-8B, final weights) | run done (all checks pass), worker deleted; write-up in progress | ~$0.3 |
| C | spread-160m (pythia-160m, 154 checkpoints) | H100 (236sivc0ottx5n) from the end since 18:48, L40S (hijtmi1s236yer) from the front since 18:50 | at most $19.73 |

## Log

- 2026-12-06: `induction/spread/` written (runner, exact checks, analysis, plots); old P6 `dnorm` for check 5
  extracted to `ref_p6_dnorm.npz`. The coordinator venv has transformers 5.25.1 (Llama work); the Pythia code pins
  4.46.3, so the CPU checks run with 4.46.3 on `PYTHONPATH` from a scratch directory (the worker installs the pin).

- 2026-12-06: CPU checks at steps 0 and 1000 (32 primary and 8 distance families per cell): 49/49 pass at each
  step (`checks_cpu.json`). Direct float64 recomputation agrees to within 1.4e-11 (relative); I from the activations matches
  the logits to within 1% of the tolerance. Analysis and plots tested on that output.

- 2026-12-06 16:07 UTC: stage A launched on one A40 ($0.59/h). Timing step: 116-120 s per checkpoint (all 16
  cells), so the other 151 checkpoints take about 4.9 h, about $2.90; projected stage total about $3.10 (cap $5),
  project total about $1,709. Worker checks at steps 0, 1000, 143000 (full counts): 51/51 pass at each step; check 5
  reproduces the old P6 E||delta||^2 to within 6e-8 relative, with zeros in the same places.

- 2026-12-06 16:35 UTC: relayed instruction to speed stage A up with a faster GPU. The A40 is GPU-bound (99-100%
  utilisation at its 300 W cap, no checkpoint waits). Amendment 1: an H100 SXM worker (orch price $4.39/h, 1.25 h
  cap, worst case $5.49) runs three processes over the A40's remaining steps from the end, after the worker checks and
  a step-1000 comparison with the A40. My launch was blocked by the permission classifier; the planning session
  launched it at 16:33 UTC (worker 3wniv92cu8rsa3, 27 CPU cores). Running since 16:35.

- 16:42-16:56 UTC: the H100 saturates with one process (100% at about 620 W); three processes take 109 s each, so
  36 s per checkpoint overall, 3.2x the A40. 46 of 154 steps covered at 16:56.

- 17:36 UTC: H100 finished before its cap (91 checkpoints, about $4.0) and deleted; its step folders copied from
  `.orch/incoming/` to `induction/runs/spread-70m-h100/`. 17:41: the A40's run restarted on the 20 steps neither worker
  had done (its old run would have redone the H100's steps).

- 18:20 UTC: A40 finished and deleted; no workers left. Both sets merged into `induction/runs/spread-70m/` (154 steps,
  3.0 GB; the A40's copies used for the steps done on both, which agree to 1.1e-10). Analysis, figures and write-up
  done. **Gate passed** (all checks; both primary cells at all four sites from resid_post_3 on; 7/7 distance cells per
  filler). Stage A cost $6.06.

- 18:27 UTC: stage B launched on one A40 ($0.59/h, 2 h cap, $1.18 worst case). Logit check passed (0.060 against
  0.29). Stage C definition revised for the H100 and the $20 cap; it starts with a timing step.

- 18:34 UTC: per the user's 18:40 instruction (relayed), stage C approved and launched alongside B on an H100
  (orch price $4.39/h, 4.4 h cap, $19.32 worst case). Stage B's first cell took 376 s for 2048 families.

- 18:46 UTC: stage B done on the A40 (2 × 2048 families bf16 in about 13 min; all checks pass on all three runs);
  worker finished and deleted; the precision summary was redone on the coordinator after fixing a block-count bug
  for K = 1 runs. Stage C timing on the H100: 121-131 s per checkpoint, all checks pass, so 151 more would cost about
  $23; amendment 1 moves C to H100-from-the-end plus L40S-from-the-front, H100 finished by 22:04 UTC at the latest,
  stage worst case $19.73.

## Next

Write up B and publish. Stop C's workers when they meet (expected about 21:45-22:05 UTC), merge, analyse, write up,
publish, finish this status.
