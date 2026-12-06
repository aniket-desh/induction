# Status: spread-70m / spread-llama / spread-160m

Plan: `coordination/prompt-spread.md`, approved 2026-12-06 ("if A results are solid, proceed with B and C").
**All three stages are done, written up, committed and published. No workers are running.**

**Spend:** A $6.06, B $0.17, C $20.35 (orch estimates), $26.58 in total against the raised limits ($10, $3, $21;
whole plan at most $33). Induction project total about $1,733, under the $1,750 cap.

| stage | experiment | result | spend |
|---|---|---|---|
| A | spread-70m (pythia-70m, 154 checkpoints) | gate passed: after layer 3 at step 1000, Q at the query 2.28 [2.22, 2.33] random / 2.56 [2.52, 2.61] natural, 257x / 474x Q at q - 1; Q(0) 1.1e-7; all checks pass ([README](README.md)) | $6.06 |
| B | spread-llama (Llama-3.1-8B, final weights) | Q at the query steps up after decoder layer 2: 0.0134 / 0.0198, 74x / 94x Q at q - 1; float32 check reported ([README](../spread-llama/README.md)) | $0.17 |
| C | spread-160m (pythia-160m, 154 checkpoints) | prediction supported: jump layer 4 at step 1000 and 5 at step 143000 in both cells (32/32); natural filler unstable late (layer 8 at most late checkpoints) ([README](../spread-160m/README.md)) | $20.35 |

Publishing: `bash induction/publish.sh` pushed after each stage's commit (the dry run succeeded each time).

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

- 18:51 UTC: stage B written up, committed, published. Headline: Q at the query steps up at hidden state 3 (after
  decoder layer 2), 0.0134 [0.0129, 0.0138] random and 0.0198 [0.0188, 0.0209] natural, 74x and 94x Q at q - 1;
  float32 moves Q by 0.7% (median) and Qnull on random filler by 30% (a bfloat16 rounding floor; both reported).

- 18:55 UTC: C's L40S passes its checks (281 s per checkpoint) and agrees with the H100 at step 1000 (4.9e-5). At the
  22:04 H100 stop about 6 mid-training checkpoints may be left undone when the L40S reaches its cap; they will be
  listed. The prediction steps are already done: the jump layer is 4 at step 1000 and 5 at step 143000 in both
  primary cells (32/32 replicates), i.e. supported.

- 19:13 UTC: the user said "yeah let the L40S run past the cap" (relayed); a pod's cap can't be extended, so C's
  amendment 2 adds a second L40S (1.15 h cap, $1.25) on the steps around the expected meeting point. Stage C worst
  case $20.98; project total at most about $1,733.

- 20:16 UTC: C's second L40S did 12 middle steps and is deleted ($0.3); 71/154 steps done; the H100 and the first
  L40S restarted on the 83 left (about 1.9 h together).

- 20:46 UTC (planning-session note on thin margin): rates since the restart are H100 30/h, L40S 13/h, so the last
  steps would land about 15 min before the first L40S's cap. Decision (amendment 3): a third L40S on 30 steps around
  the expected meeting point (1.3 h cap, $1.42), and the H100 stops by 21:45 instead of 22:04. Stage worst case
  $20.83. The first launch attempt placed no pod; the retry (L40S or RTX 4090 allowed) got an L40S at 20:53.

- 21:46 UTC: 144/154 covered; H100 finished (87 steps) and deleted; the two L40S restarted on the last 10 (first
  L40S expected to finish about 22:20).

- 22:19 UTC: all 154 C checkpoints covered (H100 87, L40S 44 + 12 + 11, no duplicates); all workers finished and
  deleted; merged into `induction/runs/spread-160m/`; analysis, figures, write-up. Stage A's summary was regenerated
  with the same code (differences and raw arrays stored at q and s only, to keep C's summary under 30 MB; no number
  changes).

## Next

Nothing; the plan is complete. Not done here: no experiments beyond A, B and C, as the plan says.
