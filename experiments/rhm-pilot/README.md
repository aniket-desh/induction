# Hybrid-RHM pilot: settings for the main study

The pilot did what it was for: every exact check passes on the worker, the plain RHM descends through its subtree stage floors one at a time and reaches the exact Bayes loss, and the pre-registered rules of [DESIGN §8](../../rhm/DESIGN.md) pick **v = 32, m = 8, 6 blocks, lr 3e-4, a 9e5-step cap and 2000 probe steps** for the main study. Every number here comes from one grammar draw and one training seed per configuration, so it calibrates the main study and answers none of its questions.

Definition and amendments: [EXPERIMENT.md](EXPERIMENT.md). Pack files: `induction/runs/rhm-pilot/{a_v16b4_g100,b_v16b6_g100,c_v32b6_g100,d_v16b4_g101}.npz` (git-ignored data folder). One H100, 2026-12-01 23:47 to 2026-12-02 ~03:50 UTC, about $18.

## Checks

On the worker, for every condition: torch posteriors equal numpy to ≤ 2e-15 (`checks_v16.txt`, `checks_v32.txt`); the float32 P features equal the float64 joint posterior to 3.5e-7 and do not change when any future leaf is replaced; sampled leaf-pair attribute correlations match p^d within |z| < 4. The numpy exact checks (`hrhm_checks.txt`) pass on the worker as on the coordinator. No leakage alarm fired in any pack. After the two throughput changes below, the same checks pass again (`checks2_v32.txt`, `hrhm_checks2.txt`), and the compiled probe fit matches the eager one to 2.9e-7 nats of cross-entropy per head.

## Staged descent and the size rule

![v = 32 pilot curves](fig_rhm_curves_pilot_c.png)

*Excess loss over the exact Bayes value for the v = 32, m = 8, 6-block pack (grammar 100), symbol part above and attribute part below, with the subtree-restricted floors H^(h) − Bayes dashed. The symbol part sits on each floor in turn before dropping to the next. The `plain` attribute part is the excess over log 2, its irreducible i.i.d. bit.*

Symbol stage times t_{sym,h} (first crossing of r_{sym,h} = 0.5, in steps) for the plain A arm:

| pack | t1 | t2 | t3 | t4 | t5 | symbol excess at the end |
|---|---|---|---|---|---|---|
| a: v = 16, m = 4, 4 blocks, g100 (stopped at 3.2e4) | 10 | 284 | 1813 | 5688 | 27 153 | 0.016 |
| b: v = 16, m = 4, 6 blocks, g100 | 11 | 300 | 1918 | 5751 | 20 668 | 0.002 |
| c: v = 32, m = 8, 6 blocks, g100 | 28 | 1163 | 16 729 | 143 447 | > 3e5 | 0.047 |
| d: v = 16, m = 4, 4 blocks, g101 | 10 | 278 | 1982 | 5302 | 25 607 | 0.003 |

- **Size:** v = 32 crosses stage 3 at 1.7e4 steps, well inside 3e5, and its stage times are 42× and 14× apart, so the rule picks v = 32, m = 8. At v = 16 stages 3 and 4 are only 2.7–3.0× apart, which is why the larger grammar is the better instrument.
- **Depth:** with v = 32 chosen, the fixed rule gives 6 blocks (no 4-block v = 32 run exists).
- **Learning rate:** the largest rise in any plain run's loss between consecutive evaluations was 0.03 nats (0.20 over every pilot run, a coupled arm), far below 0.5, so it stays at 3e-4.
- **Step cap:** the v = 32 plain symbol excess was still 0.047 nats at 3e5 steps, never below 0.02, so the cap is 3 × the pilot length = 9e5 steps. Stage 5 was not reached by any v = 32 run in the pilot; h* in the main study will be set by what its A arms reach.
- **Probe steps:** refitting the probes for 2000 instead of 500 Adam steps changed F by up to 0.025 (indep Ps and Pσ attribute probes at step 0, where the shuffled feature adds noise to the residual), above the 0.01 threshold, so the main study uses 2000 probe steps.

The attribute is learned much earlier than the symbols in every pack: in `indep` (v = 32) attribute stages fall at 4, 11, 27, 130 and 6235 steps, while symbol stage 1 needs 33. A linear probe on the randomly initialised network already recovers F ≈ 0.84–0.89 of the information in the ancestor-attribute posteriors against 0.05–0.08 for the symbol posteriors; this led to the absolute-decodability addition in DESIGN §11.6, made before any main-study run.

## Throughput

One 25-run main pack (v = 32, 6 blocks) alone on an H100 trained at 70 ms per step at first. Two packs sharing one GPU ran at 136 ms per step each, so the main study runs one pack per GPU. The torch profiler showed about 40% of GPU time in the exact posterior features, where the outward pass of inside–outside formed broadcast products before summing. Rewriting those two contractions as batched matmuls (the same equations) and compiling the probe loss brought the pack to **57 ms per step** and the probe suite with 2000 probe steps from 269 s to **136 s**. One evaluation takes 1.7 s; peak memory is 16 GB per pack. That puts one main pack at about 16.5 h (`bench.jsonl`, `profile*_v32b6.txt`).

## Problems along the way

Pack a first refit every probe at 2000 steps for 12 runs under four-way GPU sharing and crawled, so it was restarted with the convergence refit only at decade checkpoints; it was stopped at 3.2e4 steps once no rule depended on it. The compiled-probe check failed twice before passing, once on an arbitrary probability tolerance and once on a reduction bug in the check itself; both are recorded in the amendments.
