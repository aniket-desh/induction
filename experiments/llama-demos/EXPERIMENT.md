---
name: llama-demos
title: Single-source and conflicting in-context demonstrations: logits of the bound values in Llama-3.1-8B (inference only)
status: done
gpu: NVIDIA A40,NVIDIA RTX A6000,NVIDIA L40S,NVIDIA A100 80GB PCIe,NVIDIA A100-SXM4-80GB
count: 1
min_gpu_gb: 48
hours: 1.5
budget_usd: 3
disk_gb: 80
data:
secrets: HF_API_KEY
approved_utc: 2026-12-04T15:52:54Z
result: supported
finished_utc: 2026-12-04T16:39:34Z
writeup: induction/experiments/llama-demos/README.md
---

# Single-source and conflicting in-context demonstrations: logits of the bound values in Llama-3.1-8B (inference only)

## Question

Two questions about how Llama-3.1-8B uses earlier key–value pairs in its context, read from the next-token logits
at a repeated key A.

1. **Single source.** With one earlier `A B` and one decoy pair, how strongly does the model prefer the value that
   followed the matching key? Compare `D E … A B … A` (match) with `A E … D B … A` (control, the keys swapped, the
   same tokens in the same places) and track z_B, z_E and their difference. This is the matched design used for
   Pythia in this project (`pythia/prompts.py`), rebuilt with Llama's tokenizer.
2. **Repeated and conflicting demonstrations.** With n_B demonstrations `A B` and n_E demonstrations `A E`, and
   with which value came last counterbalanced, how much does each value win at the final A, and how much influence
   does each demonstration keep? The case of most interest is three `A B` and one `A E`: frequency favours B, and
   with `A E` last recency favours E. The rebind-logits experiment always put every `A B` before every `A E`, so it
   could not separate the two.

## Hypothesis

Exploratory; no direction is assumed. For (1), induction predicts z_S − z_E > 0 in match, < 0 in control and near 0
in norepeat. For (2), two reference behaviours bracket the outcome: in-context counting, LD = z_B − z_E ≈
log((n_B + 1)/(n_E + 1)) whatever the order, and "latest wins", where the sign of LD follows the last demonstration.

## Method

Code at the commit of this definition: `pythia/prompts.py` and `pythia/build_manifests.py` (prompt families, now
taking any tokenizer), `singlesrc/run.py` and `singlesrc/analyze.py` (question 1), `conflict/data.py`,
`conflict/run.py` and `conflict/plot.py` (question 2).

- **Model:** `meta-llama/Llama-3.1-8B` (gated, hence the secret), loaded in its stored bfloat16 and run in
  bfloat16; the final hidden state at the query is cast to float32 and multiplied by the float32 unembedding, so
  logits are not rounded to bfloat16. transformers 5.25.1. No training.
- **Token pool** (both runs): built on the coordinator with Llama's tokenizer from held-out Pile text
  (`monology/pile-uncopyrighted`, 30.3M tokens of `val`): every non-special token that doesn't decode to whitespace
  or an invalid UTF-8 fragment, ranked by count, frequency ranks 1000 to 11000 (10 000 tokens, counts 3147 to 270).
  Same rule as the Pythia manifest. Committed in `manifest/pool.npz`.
- **Run 1, single source** (`manifest/`, seed 20261201): the two primary cells of the Pythia design, random-token
  filler and natural Pile filler, decoy first, query at position 128, source 32 tokens before it, 2048 families each.
  A family is six prompts: match, control and norepeat (the earlier A replaced, so A is new), each with S = B and
  S = C. Readouts at the query: z_B, z_C, z_E, logsumexp over the vocabulary, rank of S, top-1 token.
  Endpoints, per family averaging its S = B and S = C prompts: L_SE = z_S − z_E per condition; K = L_SE(match) −
  L_SE(control); L_SE(match) − L_SE(norepeat) and L_SE(control) − L_SE(norepeat); log p(S), log p(E); top-1
  fractions; and the Pythia project's I = Δmatch − Δcontrol with Δ = m(C prompt) − m(B prompt), m = z_C − z_B.
  95% percentile bootstrap over families (10 000 resamples).
- **Run 2, conflicting demonstrations** (`conflict/data.py` docstring is the definition): 161-token prompts, BOS,
  then n_B × `A B` and n_E × `A E` (B always the value with n_B ≥ n_E) interleaved with a mirror key D carrying
  n_B × `D E` and n_E × `D B` (D's j-th demonstration has the other value from A's j-th), so B and E occur equally
  often. A's order is uniformly random conditioned on its last value, `last`; the pairs are interleaved uniformly;
  gaps of at least 2 filler tokens, a uniform composition. Query A at position 160. Grid: 1 ≤ n_B ≤ 4,
  0 ≤ n_E ≤ n_B, last ∈ {B, E} when n_E > 0: 24 cells × 200 prompts, rng `[0, n_B, n_E, last == E]`. Each prompt
  is also run with every demonstration key A replaced by a fresh pool token (`none`, the non-induction baseline) and
  with each one key replaced alone (`drop_j`). Endpoints: LD(orig) = z_B − z_E, LD(none), LD(orig) − LD(none),
  log p, top-1 fractions, and the influence of demonstration j, infl_j = [z_v − z_v̄](orig) − [z_v − z_v̄](drop_j)
  with v its value. Mean ± SE over the 200 prompts of a cell.
- **Precision check:** both runs are repeated in float32 on the first 32 families or prompts of every cell. The
  float32 and bfloat16 values of L_SE and LD are compared on the coordinator; the max and mean absolute difference
  are reported.

## Inputs

No dataset on the worker: `manifest/` (about 1.3 MB) is in this folder. The model weights (about 16 GB) are fetched
from the Hugging Face Hub on the worker; `data` is empty.

## Commands

From the project root on the worker, one step (`main`):

```bash
set -euo pipefail
E=$PWD/$EXP_DIR
cd induction
pip install -q --break-system-packages transformers==5.25.1
export HF_TOKEN=$HF_API_KEY
nvidia-smi > $E/nvidia_smi.txt; pip freeze > $E/pip_freeze.txt
M=meta-llama/Llama-3.1-8B
MAN=experiments/llama-demos/manifest
python3 -m conflict.data > $E/conflict_data_check.log
echo "single source, bfloat16" > $ORCH_PROGRESS
python3 -m singlesrc.run --model $M --manifest $MAN --out $E/singlesrc --device cuda --dtype bfloat16 --batch 16 2>&1 | grep -v --line-buffered "Loading weights" | tee $E/singlesrc_run.log
echo "conflict, bfloat16" > $ORCH_PROGRESS
python3 -m conflict.run --model $M --pool $MAN/pool.npz --out $E/conflict --device cuda --dtype bfloat16 --batch 64 2>&1 | grep -v --line-buffered "Loading weights" | tee $E/conflict_run.log
echo "float32 checks" > $ORCH_PROGRESS
python3 -m singlesrc.run --model $M --manifest $MAN --n 32 --out $E/fp32/singlesrc --device cuda --dtype float32 --batch 8 2>&1 | grep -v --line-buffered "Loading weights" | tee $E/fp32_singlesrc_run.log
python3 -m conflict.run --model $M --pool $MAN/pool.npz --n 32 --out $E/fp32/conflict --device cuda --dtype float32 --batch 16 2>&1 | grep -v --line-buffered "Loading weights" | tee $E/fp32_conflict_run.log
rm -rf $E/conflict/cells $E/fp32/conflict/cells      # per-cell resume caches (about 40 MB of token ids)
```

On the coordinator after `orch finish`, from `induction/`: `python -m singlesrc.analyze --run
experiments/llama-demos/singlesrc`, `python -m conflict.plot --run experiments/llama-demos/conflict`, and the
float32 comparison.

## Expected outputs

In this folder: `singlesrc/` (`readouts_<cell>.npz`, `config.json`; after analysis `summary.json`, `tables.md`,
`fig_singlesrc.png`), `conflict/` (`readouts.npz`, `config.json`; after plotting `summary.json`, `tables.md`,
`fig_conflict.png`, `fig_influence.png`), `fp32/` with the same raw files for the check, the run logs,
`nvidia_smi.txt`, `pip_freeze.txt`. All raw files together are under 10 MB.

## Controls

- **Run 1:** control swaps the two keys with the same tokens in the same positions, so the token histogram is
  identical to match; norepeat removes the earlier A, so the query token is new and L_SE there measures any
  preference between S and E that isn't induction. S is counterbalanced between B and C.
- **Run 2:** the mirror key D balances the counts of B and E; `none` (every demonstration key replaced) is the
  baseline for preferences from the value tokens' own positions; the key replacements keep every token count and
  position, removing only the binding. n_E = 0 cells give the influence of each demonstration by distance alone.
- **Checks in the code:** the generators' exact structural checks (`check_cell`, `conflict.data.check`, which
  recounts every bigram and variant), the gathered-and-unembedded logits against `model(ids).logits` on the first
  batch, and the float32 rerun above.
- **Validation done on the coordinator before launch:** the generalised manifest builder reproduces the original
  Pythia families and pool exactly; on the original pythia70m-main families the new single-source pipeline
  reproduces the stored step-143000 logits to within 0.02 (on logits near 1000) with identical top-1 tokens; the
  analysis's I and K equal a direct numpy recomputation; the conflict generator's checks pass on all 24 cells and
  catch planted corruptions; on GPT-2, the logits `conflict/run.py` stored for cached sequences equal a plain
  forward pass (max difference 0.0 on z_B and z_E). A GPT-2 run of all 24 cells, which also exercises
  `conflict/plot.py`, was still in progress at launch; the plotting code runs on the coordinator afterwards.

## Success and failure criteria

The run succeeds if every check in the code passes and all files are written: 2 × 2048 families for run 1, and
24 × 200 prompts (31 600 sequences) for run 2. There is no pass/fail hypothesis; the results are the tables and
figures above, reported with their intervals. If the float32 rerun differs from bfloat16 by more than 0.5 logits in
mean absolute L_SE or LD, the write-up says so and reports both, and the bfloat16 results are read with that
uncertainty.

## Time and cost

Run 1 is 3.2M tokens, run 2 is 5.1M tokens, both in bfloat16; the float32 checks are about 0.9M tokens. On the
A40 yesterday, Llama-3.1-8B in float32 read about 1000 tokens/s (rebind-logits). bfloat16 should be at least three
times faster, so about 45 minutes of inference plus 10 minutes of setup and download: roughly $0.55 on an A40
($0.59/h), at most $0.89 at the 1.5-hour cap, while both A100 types would pass $3 at the cap
($3.14 and $3.29), so the budget skips them. Peak GPU memory: 16 GB of bfloat16 weights plus activations at batch 64 × 161 tokens
(a few GB), and 32 GB of float32 weights plus a 2 GB float32 unembedding copy in the check, on one 46 GB A40. One
process at a time. If the first cell's timing projects past the cap, the float32 conflict check drops to `--n 8`.

## If something fails

- Out of GPU memory: halve `--batch` and rerun that step. The conflict run caches each finished cell and resumes.
- A check assertion fails: stop and record the printed numbers; tolerances are not loosened on the worker.
- Hub download fails: retry once, then stop.
- At the cap the worker publishes what is on disk: run 1 writes one file per cell, run 2 one file per cell in its
  cache, so finished cells survive a stop.

## Fixed rules

The prompt designs, grids, seeds, numbers of families and prompts, and the analyses in `singlesrc/analyze.py` and
`conflict/plot.py` are fixed at the commit of this definition.

## Questions asked before launch

None needed. On 2026-12-04 the user asked to "run the clean single-source version on llama" and, for the
repeated-and-conflicting demonstrations, "also try this … measure how much influence each source retains", after
being told the plan would run on one A40 for under $0.50; that is the go-ahead for both runs. The user then asked for
the work to continue in tmux; this definition was written by that session.

## Review

skipped: an inference-only measurement with no pass/fail hypothesis, a worst-case cost under $1 on the first-choice
GPU, and pipelines validated end to end on the coordinator (see Controls).

## Amendments

1. **2026-12-04 16:00 UTC, the single-source logit check compared different batch shapes.** The first `main` run
   stopped at `check_logits` on the natural cell's first batch, before writing any result: max |z − ref| = 0.464
   against the tolerance 0.292 (1e-3 + 2 bfloat16 ulps of the largest logit, 18.6). `z` was taken from a batch of 96
   prompts and `ref = model(ids[:6]).logits` from those six prompts alone, and in bfloat16 the same prompts round
   differently through every layer depending on the batch shape. A diagnostic on the worker
   (`diag_logit_check.py`, output `diag_logit_check.json`) gives, for those six prompts: inside the batch against
   alone, 0.463; the float32 unembedding against the model's own logits on identical inputs, 0.060 (natural) and
   0.031 (random), well inside the unchanged tolerance; each bfloat16 path against a float32 forward, 0.39 to 0.42.
   Over the batch's 96 prompts, bfloat16 moves z_S − z_E by 0.064 on average and 0.34 at most (natural cell; random
   cell 0.035 and 0.11). The check now recomputes the unembedding on the same six prompts alone, which is what it was
   meant to test (the right position and the final norm), with the tolerance unchanged. The float32 rerun already in
   the commands measures the precision effect on every cell. No change to the method or the analysis.

## Outcome

- Run criteria: met. All checks in the code pass (after amendment 1); 2 × 2048 single-source families and 24 × 200
  conflict prompts (31 600 sequences) were written.
- Precision: float32 against bfloat16 on the first 32 families or prompts per cell moves z_S − z_E by 0.059 and 0.031
  on average (at most 0.35) and LD by 0.034 (at most 0.25), well under the 0.5 threshold.
- Single source: K = 18.98 [18.78, 19.19] (natural filler), 8.72 [8.55, 8.90] (random filler); top-1 is the
  source in 71% and 20% of match prompts.
- Conflict: frequency beats recency in every unbalanced cell. Three `A B` and a final `A E`: LD = 2.39 ± 0.12, top-1
  B in 95%; with `A B` last, 4.18 ± 0.17. The `none` baseline is not neutral (up to 3.02 logits), see the write-up.
- Cost and time: about $0.43 (orch estimate) on one A40, against a $3 budget and a 1.5-hour cap.
- Write-up: [README.md](README.md).
