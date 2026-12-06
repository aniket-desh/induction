# Pythia-70m pipeline pilot

The Track P pipeline (PLAN.md P0–P4) runs end to end on one H100, and all 74 exact checks pass. One checkpoint takes 400–430 s at the main run's family counts. The prompt manifest built here, with 40 cells and 16 384 families in each primary cell, is now the fixed manifest of every Pythia experiment, committed at [`induction/results/pythia/manifest/`](../../results/pythia/manifest/) with SHA-256 sums. No scientific claim rests on this run. Its three-checkpoint numbers below only show that the pipeline produces sensible values.

## What ran

- **Manifest.** Held-out text is `monology/pile-uncopyrighted`: unigram counts come from the first 30 M tokens of `val.jsonl.zst`, and natural filler from the first 40 000 documents of `test.jsonl.zst` (dataset commit and file hashes are in `manifest/manifest_meta.json`). The token pool is held-out frequency ranks [1000, 11000) of ids 2..50276, after dropping whitespace-only and invalid-UTF-8 tokens. That leaves 10 000 tokens, each with 267 to 2996 occurrences in the 30 M counted tokens.
- **Exact checks.** `checks.py` ran on the manifest. The log is [`checks.log`](checks.log), the results are in [`checks.json`](checks.json), and decoded families are in [`decoded_families.txt`](decoded_families.txt).
- **Checkpoints.** `run.py` processed steps 0, 1000 and 143000 with every cell, 8192 families per primary cell and 1024 per other cell. Spectra were jackknifed everywhere, and slot and every-position activations were saved at all three steps.
- **Analysis.** `analyze.py` reduced the three checkpoints to [`summary/`](summary/).

## Checks

- **P1 structure.** Every family of every cell passed. Its six prompts have the same length; match and control have identical token multisets for a given source; the filler contains none of A–G; only the source token differs between the B and C prompts; and random filler repeats no token except the designed second A. The decoded families read as intended.
- **P0, model against HF.** Each of the six blocks reproduces plain HF `GPTNeoXForCausalLM` (eager attention) when fed HF's own input, to within 2e-7 relative per position, at steps 0, 1000 and 143000. LN_f plus the unembedding is exact.
  - **End-to-end logits** differ from HF by the amounts below. HF's own SDPA and eager kernels are shown for comparison:

    | step | max rel. error per position | max \|Δlogit\| | at the query | max \|logit\| | HF SDPA vs eager |
    |---|---|---|---|---|---|
    | 0 | 1.1e-6 | 4.2e-6 | 3.3e-6 | 3.5 | 1.2e-6 |
    | 1000 | 2.3e-6 | 4.8e-5 | 4.8e-5 | 17.8 | 2.2e-6 |
    | 143000 | 2.0e-4 | 0.136 | 0.015 | 1086 | 2.6e-5 |

  - **Two corrections came out of these checks.** At first the model computed q, k and v with separate matmuls. That changed layer 3 at step 143000 by 1.2e-3 even when given HF's input, so it now uses HF's fused `query_key_value` linear. The remaining step-143000 difference comes from the network, not the code: a 2e-6 difference entering layer 3 grows to 2e-3 in its attention output, because attention there is very sharp. The P0 gate was therefore changed to per-block exactness, recorded as an amendment in [EXPERIMENT.md](EXPERIMENT.md).
- **P2.** Swapping the B and C labels leaves Δ unchanged exactly. At step 0 the mean of I is 0.000 with interval [−0.000, 0.000] on both primary cells.
- **P3.** On synthetic data with 20 equal eigenvalues, PR moves from 19.63 to 19.99 and entropy rank from 19.81 to 20.00 as N goes from 1000 to 64 000.
- **P4.** On 64 families of each primary cell at each of the three steps:
  - the source patch at layer 0 equals Δ, and the query patch at layer 6 equals Δ, both to float precision, for every condition;
  - the source patch at layer 6 and the query patch at layer 0 are 0;
  - patching every prompt with itself changes nothing (maximum difference 0.0).

## Timing and output size

The three steps took 430 s (step 0), 400 s (step 143000) and 400 s (step 1000) on one H100, at 99% GPU utilisation. Most of that went to:

- the two primary cells: about 100 s each, including patching of all 8192 families;
- the jackknifed spectra of all 40 cells: 154 s;
- each other cell: 6–8 s.

With slot and every-position saves, the output was 14 GB per checkpoint. The main run keeps only a 256-family audit sample of query activations (coordinator decision, 2026-12-02).

## Three-checkpoint numbers (random filler, primary cell, 8192 families, 95% bootstrap intervals)

| step | Δmatch | Δcontrol | Δnorepeat | I | two-way copy accuracy, match |
|---|---|---|---|---|---|
| 0 | 0.000 | 0.000 | 0.000 | −0.000 [−0.000, 0.000] | 0.500 |
| 1000 | 12.95 | 0.27 | 0.35 | 12.68 [12.53, 12.83] | 0.919 |
| 143000 | 10.32 | 0.62 | 0.64 | 9.70 [9.56, 9.84] | 0.885 |

The natural-filler primary cell gives I = 12.99 at step 1000 and 17.92 at step 143000. The source→query value patch at layer 3, the layer picked on the select split, moves m by 12.05 logits in match against 0.07 in control at step 1000. Top-1 copy accuracy is low (0.23 at step 1000) because the pool tokens are mid-frequency and the model rarely puts all of its mass on one of them; the two-way readout and the logit differences are the endpoints.

## Not checked here

Only three of the 154 checkpoints ran, so nothing here says when I rises. That is the main run's job (`pythia70m-main`).
