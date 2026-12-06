---
name: rebind-logits
title: Logits of the old and new value when an in-context key is rebound (Llama-3.1-8B, inference only)
status: done
gpu: NVIDIA A40,NVIDIA RTX A6000,NVIDIA L40,NVIDIA RTX 6000 Ada Generation,NVIDIA A100 80GB PCIe,NVIDIA A100-SXM4-80GB
count: 1
min_gpu_gb: 48
hours: 1
budget_usd: 3
disk_gb: 80
data:
secrets: HF_API_KEY
approved_utc: 2026-12-03T19:48:05Z
result: supported
finished_utc: 2026-12-03T20:12:06Z
writeup: induction/experiments/rebind-logits/README.md
---

# Logits of the old and new value when an in-context key is rebound (Llama-3.1-8B, inference only)

## Question

In a token stream where a key A is followed by B for n1 occurrences and then by E, how do the next-token logits of
B and E at A evolve, and how many A E examples does it take before the model prefers E, as a function of n1? The
same script already ran on CPU for pythia-70m, which puts about 0.5% of its probability on the two values, so its
curves describe a small shift under a language prior. Llama-3.1-8B is the first model here expected to do the task.

## Hypothesis

Exploratory; no direction is assumed. Two reference behaviours bracket the outcome: "latest binding wins" (the new
value is preferred from one new example, e* = 1 for every n1) and in-context counting (logit difference
log((e+1)/(a+1)), crossing 0 at e* = n1).

## Method

Code: `induction/rebind/data.py` (prompts, exact checks), `induction/rebind/run.py` (model, readouts, inline
checks) and `induction/rebind/plot.py` (figures, tables), at the commit of this definition.

- **Model:** `meta-llama/Llama-3.1-8B` (gated, hence the secret), loaded in its stored dtype and cast to float32 on
  the GPU, transformers 5.25.1. No training. The Hub commit is recorded in `config.json`.
- **Prompts:** per prompt four distinct tokens, keys A, D and values B, E, in a stream of filler tokens drawn
  without replacement. Phase 1: n1 pairs (A B) and n1 pairs (D E) in random order. Phase 2: n2 pairs (A E) and n2
  pairs (D B) in random order. Then one final key (A or D, probability 1/2). Every pair and the final key is
  preceded by Uniform{2..6} filler tokens. D mirrors A, so B and E each occur n1 + n2 times and are interleaved in
  both phases: a preference between them at a key cannot come from token frequency or recency.
- **Token pool:** ids that decode to a leading space plus at least 4 lowercase ASCII letters, minus the 1000 lowest
  ids (22 218 ids for this tokenizer, checked on the coordinator).
- **Design:** n1 in {1, 2, 4, 8, 16}, n2 = 16, 300 prompts per n1, seeds `default_rng([0, n1])`; 68 100 readout rows.
- **Readout:** at every key occurrence, the logits of the key's old value (its phase-1 value) and new value, the
  log-normaliser over the vocabulary, the mean and max logit, and whether the top-1 token is old, new or other.
  Rows are indexed by a and e, the numbers of earlier old- and new-binding examples of that key.
- **Analysis (fixed in `plot.py`):** a quantity is averaged within a prompt first, then mean and SE across the 300
  prompts. Crossover e*(n1): the linearly interpolated e at which mean logit_new - logit_old first becomes positive.

## Inputs

No dataset. The model weights are fetched from the Hugging Face Hub on the worker (about 16 GB); `data` is empty.

## Commands

From the project root on the worker, one step (`main`):

```bash
set -euo pipefail
E=$PWD/$EXP_DIR/llama-3.1-8b
mkdir -p $E
cd induction
pip install -q --break-system-packages transformers==5.25.1
export HF_TOKEN=$HF_API_KEY
nvidia-smi > $E/nvidia_smi.txt; pip freeze > $E/pip_freeze.txt
python3 -m rebind.data
python3 -m rebind.run --model meta-llama/Llama-3.1-8B --device cuda --dtype float32 --batch 8 --out $E 2>&1 | grep -v --line-buffered "Loading weights" | tee $E/run.log
```

On the coordinator after `orch finish`, from `induction/`:
`../.venv/bin/python -m rebind.plot --run experiments/rebind-logits/llama-3.1-8b`.

## Expected outputs

In `induction/experiments/rebind-logits/llama-3.1-8b/`: `readouts.npz` (about 2 MB), `config.json`, `run.log`,
`nvidia_smi.txt`, `pip_freeze.txt`; after plotting `fig_trajectory.png`, `fig_switch.png`, `summary.json`,
`tables.md`. The folders `pythia-70m/`, `pythia-160m/` and `gpt2/` hold the same files from CPU runs.

## Controls

- **Token balance:** the mirrored key D, as above; `data.check` recounts a, e and every token count by brute force.
- **Readout:** the gathered-and-unembedded logits are compared with `model(ids).logits`, and a prompt run alone
  with the same prompt inside a padded batch (both asserted in `run.py`).
- **Symmetry null:** at the first key of a prompt neither value has been seen, so mean logit_new - logit_old must
  be 0 within its standard error (|z| < 4 asserted, n = 1500).
- **No-switch reference:** phase 1 of the n1 = 16 prompts gives the old value's trajectory over 16 examples with no
  switch, which is what a change after the switch is read against.

## Success and failure criteria

The run succeeds if all four checks pass and `readouts.npz` holds 68 100 rows. There is no pass/fail hypothesis:
the result is the table of logit differences by (n1, e) and e*(n1), reported with the share of probability on the
two values so a reader can tell a confident prediction from a small shift. If the two values together hold less
than 5% of the probability at a = n1, e = 0 for every n1, the report says the model does not do the task in this
format and no crossover is interpreted.

## Time and cost

About 10 minutes of setup and download plus under 5 minutes of inference (about 450 000 tokens in sequences of at
most 430 tokens); yesterday's Llama-3.1-8B run on an A100 took 11 minutes in all. Expected cost $0.15 to $0.50, at
most $2.19 at the one-hour cap on the dearest GPU listed. Peak GPU memory about 34 GB (32 GB of float32 weights
plus activations at batch 8), one process, hence `min_gpu_gb: 48`. Host RAM peak is the 16 GB bf16 checkpoint.

## If something fails

- Out of GPU memory: rerun with `--batch 4`. Out of host memory or a load error: stop and report.
- A check assertion fails: stop and report with the printed numbers; do not loosen a tolerance on the worker.
- Hub download fails: retry once, then stop.
- The run writes its results once, at the end (it lasts minutes), so a stop mid-run loses that run only.

## Fixed rules

The design (n1 values, n2, 300 prompts, seed 0, gap 2..6) and the analysis in `plot.py` are the ones used for the
CPU models and are not changed for this run.

## Questions asked before launch

None needed. The user approved the design as run on pythia-70m and said "go ahead with llama-3.1-8b on the gpu"
(2026-12-03) after seeing the estimate of roughly $0.50.

## Review

skipped: a rerun, on a different model, of a script that already ran end to end on CPU with all checks passing
(pythia-70m), for an exploratory measurement with no pass/fail criterion and a worst-case cost of $2.19.

## Amendments

- 2026-12-03 20:05 UTC. The first `main` run measured all 68 100 rows and saved `readouts.npz` (checks 1 to 4 passed),
  then stopped before writing `config.json`: the Hub commit lookup used `snapshot_download(local_files_only=True)`,
  which refuses a snapshot that holds only the files transformers fetched. `run.py` now reads the commit from the
  cached `config.json` path. No change to the method. The run step is repeated on the same worker (about 8 minutes,
  $0.08) so that `config.json` comes from the code and not from a hand-written file; the prompts and seeds are the same.

## Outcome

- Run criteria: met. All four checks pass and `readouts.npz` holds 68 100 rows. The symmetry null is
  -0.154 +/- 0.067 (z = -2.30, n = 1500), inside the |z| < 4 threshold and noted in the write-up.
- The 5% rule: the two values hold 84% (n1 = 4) to 93% (n1 = 16) of the probability at the switch, so the
  crossover is interpreted.
- Finding: e*(n1) = 0.88, 1.78, 2.62, 2.09, 2.02 for n1 = 1, 2, 4, 8, 16. It stops growing with n1, unlike GPT-2
  (0.67 to 10.71) on the same prompts.
- Cost and time: about $0.22 (orch estimate) on one A40 for 22 minutes, against a $3 budget and a one-hour cap.
  The run step was done twice (see Amendments).
- Write-up: [README.md](README.md).
