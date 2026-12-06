---
name: spread-llama
title: Key-dependent spread of a source-token swap through Llama-3.1-8B hidden states (final weights, inference only)
status: done
gpu: NVIDIA A40,NVIDIA RTX A6000,NVIDIA L40S
count: 1
min_gpu_gb: 44
hours: 2
budget_usd: 3
disk_gb: 80
data:
secrets: HF_API_KEY
approved_utc: 2026-12-06T18:27:20Z
result: supported
finished_utc: 2026-12-06T18:51:24Z
writeup: induction/experiments/spread-llama/README.md
---

# Key-dependent spread of a source-token swap through Llama-3.1-8B hidden states (final weights, inference only)

## Question

Stage B of `coordination/prompt-spread.md`, run because stage A (`experiments/spread-70m`) passed its gate. In a
trained 8B model, does swapping the source token reach the final query position in a way that depends on whether the
key before the source matches the query, and at which layers? Same observables as stage A, measured at every hidden
state and position of Llama-3.1-8B's final weights.

## Hypothesis

Exploratory; no direction is fixed. If Llama copies the source's identity to the query only when the key matches, Q at
the query exceeds Qnull from some middle layer on, and D_m exceeds D_c at the query. Q at the source position is not a
test (key mixing makes delta_m and delta_c differ there without induction). There is no step 0 here, so Qnull is the
only baseline.

## Method

Code: `induction/spread/llama.py` (runner and summary), `spread/checks.py` (checks 1-3), `spread/plot.py --llama`,
with `spread.run.SpreadMoments` and `spread.analyze.cell_quantities` unchanged from stage A.

- **Model:** `meta-llama/Llama-3.1-8B` (gated; `HF_API_KEY` as `HF_TOKEN`), loaded as in llama-demos
  (`dtype="auto"`, then cast), run in bfloat16; transformers 5.25.1. The 33 hidden states HF returns:
  hs_0 = token embedding, hs_l = output of decoder layer l − 1 (l = 1..31), hs_32 = the final RMSNorm of layer 31's
  output (HF does not return layer 31's un-normed output).
- **Prompts:** `experiments/llama-demos/manifest/` (built with Llama's tokenizer, seed 20261201): the two primary cells,
  random and natural filler, decoy first, q = 128, d = 32, 2048 families each, six prompts per family
  (match/control/norepeat × S = B, C).
- **Observables and storage:** as stage A (`spread.run` docstring): D_g, Q, Qnull, V_g at every hidden state and all
  129 positions, N = D_g at hs_0, position s; I from the logits per family; per-block sums over K = 32 blocks (block =
  family index · 32 // 2048). Logits of B and C: the final hidden state, cast to float32, times the float32
  unembedding rows.
- **Batching:** one family (its six prompts) per batch, so the B and C prompts of a pair and the six prompts of a
  family go through the model together; check 1 is computed on exactly these activations (in bfloat16 a prompt's
  activations depend on its batch, llama-demos amendment 1).
- **Precision comparison:** the first 32 families of each cell are run again, in bfloat16 and in float32, both with
  K = 1 and the same one-family batches. With one family per batch, the bfloat16 small run is the same computation
  as the main run's first 32 families (checked on the coordinator: identical logits). Reported per cell: the maximum
  and median relative difference, and the maximum absolute difference, of D_m, D_c, D_n, Q, Qnull at the query over
  hidden states 1-32 (normalisation N), and I in both precisions (`precision.json`).
- **Summary** (`spread.llama summarize`): per cell, position × hidden-state maps of [D_m, D_c, D_n, Q, Qnull] under
  both normalisations (N and 2V), with 95% jackknife intervals; Q − Qnull and D_m − D_c jackknifed on paired
  replicates; N and I.
- **Figures:** position × layer maps of D_m, D_c, Q (`fig_llama_maps`); Q and Qnull at the query against layer,
  both normalisations (`fig_llama_query`).

## Inputs

`experiments/llama-demos/manifest/` (in the code tree, 1.3 MB) and the model weights (about 16 GB) from the Hub.

## Commands

From the project root on the worker, one step (`main`):

```bash
set -euo pipefail
E=$PWD/$EXP_DIR
cd induction
pip install -q --break-system-packages transformers==5.25.1
export HF_TOKEN=$HF_API_KEY
nvidia-smi > $E/nvidia_smi.txt; pip freeze > $E/pip_freeze.txt
sha256sum spread/*.py patch/p6.py > $E/code_sha256.txt
R=runs/spread-llama
echo "bfloat16, 2 x 2048 families" > $ORCH_PROGRESS
python3 -m spread.llama run --out $R/bf16 --dtype bfloat16 2>&1 | grep -v --line-buffered "Loading weights" | tee $E/run_bf16.log
echo "precision comparison" > $ORCH_PROGRESS
python3 -m spread.llama run --out $R/bf16_n32 --n 32 --K 1 --dtype bfloat16 2>&1 | grep -v --line-buffered "Loading weights" | tee $E/run_bf16_n32.log
python3 -m spread.llama run --out $R/fp32_n32 --n 32 --K 1 --dtype float32 2>&1 | grep -v --line-buffered "Loading weights" | tee $E/run_fp32_n32.log
python3 -m spread.checks --run $R --steps bf16,bf16_n32,fp32_n32 --out $E/checks.json 2>&1 | tee $E/checks.log
python3 -m spread.llama summarize --run $R/bf16 --out $E/summary --fp32 $R/fp32_n32 --bf16_small $R/bf16_n32 2>&1 | tee $E/summarize.log
du -sh $R $E/summary > $E/output_size.txt
```

On the coordinator after `orch finish`, from `induction/`: `python -m spread.plot --llama --summary
experiments/spread-llama/summary --out experiments/spread-llama/figures --model Llama-3.1-8B`, the identity check of
the bfloat16 small run against the main run's first 32 families, and the write-up.

## Expected outputs

This folder: `run_*.log`, `checks.{json,log}`, `summary/` (`summary.npz` about 1 MB, `precision.json`),
`figures/`, `README.md`. `induction/runs/spread-llama/{bf16,bf16_n32,fp32_n32}/` (`spread.npz`, `info.json`,
`DONE`), about 30 MB, a data folder.

## Controls

- **Qnull** (control vs norepeat) at the same hidden state and position is the baseline for Q; there is no step 0.
- **Exact checks** (`spread/checks.py`, tolerances fixed there, the same as stage A) on all three runs:
  1. delta_g = 0 exactly before the source at every hidden state (on the bfloat16 activations as run);
  2. at hs_0, D_g identical for g = m, c, n at the source and 0 elsewhere, Q = Qnull = 0;
  3. at hs_32, query, (delta_m − delta_c)·(u_C − u_B) equals I from the logits.
  Also, as in llama-demos, the unembedding of the first family's final hidden states against the model's own logits
  (`singlesrc.run.check_logits`, right position and final norm). Check 4 (direct recomputation) and 5 (old P6
  reference) are stage-A checks of the same accumulation code; they are not repeated.
- **Float32 rerun** of the first 32 families per cell (above).

## Success and failure criteria

The run succeeds if every check passes and all files are written (2 × 2048 families, plus 2 × 32 in each
precision run). If a check fails, the run stops and the failure is written up; tolerances are not loosened.
Readings (descriptive, no pass/fail hypothesis): at which hidden states Q at the query exceeds Qnull with the 95%
jackknife interval of Q − Qnull excluding 0, in each cell; D_m − D_c at the query; how Q at the query compares with
I. If the float32 run moves Q or Qnull at the query by more than 10% (median over hidden states 1-32), the write-up
says so and reports both precisions.

## Time and cost

Not measured for this code. Estimate on an A40: the bfloat16 forward of one family (774 tokens) is about 12 TFLOP,
0.1-0.2 s; the float64 accumulation per family is a few hundred MB of elementwise work, about 0.1 s; so 4096
families take 15-25 min, the precision runs a few minutes, the 16 GB download and load about 10 min: about 45 min,
about $0.45. Cap 2 h: $1.18 (A40), $1.38 (RTX A6000), $2.18 (L40S), under $3. Peak GPU memory: bfloat16 run 16 GB
weights + 13.4 GB float64 per-block sums (3 × 32 × 33 × 129 × 4096) + about 3 GB of activations and temporaries,
about 33 GB; float32 run 32 GB weights + 0.4 GB sums (K = 1) + temporaries, about 36 GB; one process on a 46-48 GB
card (`min_gpu_gb: 44`).

## If something fails

- Out of memory in the float32 run: drop it to `--n 16` (an amendment) and say so.
- A check fails: stop, record the printed numbers, write it up.
- Hub download fails: retry once, then stop.
- At the cap the worker publishes what is on disk: each run writes its `spread.npz` only at the end (about 25 min
  for the main run), so a stop loses the run in progress.

## Fixed rules

The manifest, cells, family counts, one family per batch, bfloat16 main run, the check tolerances, the observables
and the budget ($3).

## Questions asked before launch

None needed. The user approved the staged plan in `coordination/prompt-spread.md` on 2026-12-06 with "if A results
are solid, proceed with B and C"; stage A passed its gate (`experiments/spread-70m/summary/gate.json`).

## Review

skipped: an inference-only measurement whose design was fixed by the user in the approved plan, reusing the stage-A
code that passed every exact check, with a worst-case cost of $2.18.

## Amendments

1. **2026-12-06 18:50 UTC, the precision summary redone on the coordinator.** The worker's `spread.llama summarize`
   wrote `summary.npz` and then stopped at the precision comparison: `spread.analyze.cell_quantities` assumed 32
   blocks for I, and the precision runs use K = 1. The block count now comes from the stored sums; the summary and
   `precision.json` were regenerated on the coordinator from the collected raw sums. The summary also gained
   Q(q)/Q(q-1) per hidden state, the second baseline added to stage A at the planning session's request. Nothing
   in the measurement changes.

## Outcome

- Run: succeeded. 2 × 2048 families in bfloat16, plus 2 × 32 in bfloat16 and in float32; all files written.
- Checks: 1-3 pass on all three runs; the logit check passes (0.060 against 0.29 in bfloat16). The bfloat16 small
  run reproduces the main run's first 32 families exactly.
- Readings: Q − Qnull at the query has an interval above 0 from hidden state 2 on in both cells; the step is at
  hidden state 3 (after decoder layer 2): Q = 0.0134 [0.0129, 0.0138] (random), 0.0198 [0.0188, 0.0209] (natural),
  74 and 94 times Q at q − 1. I = 8.45 and 18.6 logits.
- Precision: float32 moves Q by a median 0.7% and Qnull by 0.8% (natural) and 30% (random, a bfloat16 rounding
  floor on a small quantity); both reported, as the pre-set rule requires.
- Cost: $0.17 (orch estimate) against $3; 19 min.
- Write-up: [README.md](README.md).
