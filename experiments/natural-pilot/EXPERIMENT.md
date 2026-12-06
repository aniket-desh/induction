---
name: natural-pilot
title: Pilot: natural-text induction events on Pythia-70M (install, data, mining, three checkpoints)
status: done
gpu: NVIDIA H100 80GB HBM3,NVIDIA H200,NVIDIA A100-SXM4-80GB
count: 1
min_gpu_gb:
hours: 2
budget_usd: 10
disk_gb: 100
data:
secrets:
approved_utc: 2026-12-01T23:21:30Z
result: supported
finished_utc: 2026-12-01T23:43:06Z
writeup: induction/experiments/natural-pilot/README.md
---

# Pilot: natural-text induction events on Pythia-70M (install, data, mining, three checkpoints)

## Question

Does the Track N pipeline (PLAN.md) work end to end on a worker, and how long does each part take? Concretely:
does the install work, how long do the two held-out Pile files take to download, how fast is mining at context
lengths 96 and 512 and how many documents does it scan, do the mining checks pass on real text, do the hook sites
agree with HF `output_hidden_states` and the full-model logits, and how many seconds does one checkpoint take.
The answers set the process count, time cap and budget of the full 154-checkpoint run.

## Hypothesis

None scientific. Expected: mining takes minutes, one checkpoint well under a minute, hook checks agree to float
precision (differences below 1e-4 relative to the activation scale).

## Method

Code in `induction/natural/` (each file's docstring states its definitions):
- `fetch.py`: downloads `val.jsonl.zst` and `test.jsonl.zst` of `monology/pile-uncopyrighted` (pinned dataset
  commit) and the `EleutherAI/pythia-70m` tokenizer (revision step143000), to container disk outside the project.
- `mine.py`: repeated-trigram events, random non-repeat and identical-target non-repeat controls, one event per
  document, documents in file order (val then test), truncated to the first `max_doc_tokens` tokens. Settings:
  context 96 with 16384 documents and `max_doc_tokens` 1024; context 512 with 8192 documents and `max_doc_tokens`
  2048; seed 0; 32 jackknife blocks of documents fixed in the manifest. These are the sizes planned for the full
  run, so the pilot's manifests are the full run's manifests (mining is deterministic; the full run re-mines and
  must reproduce the manifest hash).
- `check_mine.py`: synthetic brute-force comparison, then on the first 300 selected documents of each manifest a
  brute-force classification of every site, re-derivation of every manifest row, and decoded examples.
- `run_ckpts.py`: steps 0, 1000 and 143000 of `EleutherAI/pythia-70m`, float32, TF32 off; hook-consistency checks
  at all three steps; per-position target log-probability, rank, top-1 and entropy; spectra at 8 sites (emb,
  resid_post_0..5, ln_final) with 32-block jackknife replicates; PR against sample count; float16 activations saved
  at steps 0, 1000 and 143000.
- `analyze.py` on the three checkpoints with 2000 bootstrap resamples (the full run uses 10000), to exercise it.

## Inputs

`monology/pile-uncopyrighted` held-out files (338 MB each, compressed); `EleutherAI/pythia-70m` at revisions
step0, step1000, step143000 (exact commits recorded in `revisions.json`). Nothing from the global volume.

## Commands

```bash
set -euo pipefail
E=/workspace/persistence/$EXP_DIR
cd /workspace/persistence/induction/natural
R=/workspace/persistence/induction/runs/natural-pilot; mkdir -p $R
export HF_HUB_ENABLE_HF_TRANSFER=1
pip install -q --break-system-packages -r requirements.txt
pip freeze > $E/pip-freeze.txt
( time python3 fetch.py --out /root/natdata ) 2>&1 | tee $E/fetch.log
F="/root/natdata/val.jsonl.zst /root/natdata/test.jsonl.zst"; TOK=/root/natdata/tokenizer.json
( time python3 mine.py --files $F --tokenizer $TOK --ctx 96 --n_docs 16384 --max_doc_tokens 1024 --out $R/L96 ) 2>&1 | tee $E/mine_L96.log
( time python3 mine.py --files $F --tokenizer $TOK --ctx 512 --n_docs 8192 --max_doc_tokens 2048 --out $R/L512 ) 2>&1 | tee $E/mine_L512.log
cp $R/L96.json $R/L512.json $E/
python3 check_mine.py --synthetic --manifest $R/L96 --files $F --tokenizer $TOK --n_check 300 --n_show 6 2>&1 | tee $E/check_L96.log
python3 check_mine.py --manifest $R/L512 --files $F --tokenizer $TOK --n_check 300 --n_show 3 2>&1 | tee $E/check_L512.log
( time python3 run_ckpts.py --manifests $R/L96 $R/L512 --steps 0,1000,143000 --out $R/ckpts --save_acts 0,1000,143000 ) 2>&1 | tee $E/run.log
cp $R/ckpts/revisions.json $E/
python3 analyze.py --run_dir $R/ckpts --tags L96 L512 --out $E/summary --n_boot 2000 2>&1 | tail -5
```

## Expected outputs

`$EXP_DIR/`: `pip-freeze.txt`, logs with timings, mining statistics (`L96.json`, `L512.json`), check logs with
decoded examples, `revisions.json`, `summary/summary_L{96,512}.{npz,json}` (a few MB).
`induction/runs/natural-pilot/`: manifests (`L96.npz` ~10 MB, `L512.npz` ~25 MB), per-checkpoint files
(`ckpts/step*.npz`, ~10 MB each), activations at three steps (~2 GB in total).

## Controls

The checks themselves: synthetic and real-text brute-force agreement on site classes (must be 0 mismatches), every
manifest row re-derived from its document, hook sites against `output_hidden_states` and logits.

## Success and failure criteria

Success: all mining checks report 0 mismatches; hook checks agree to float precision, with
`hs_last_vs_ln_final` ~0 and `hs_last_vs_resid_post_last` clearly nonzero (confirming the HF last entry is after
the final norm); the revision list has 154 step branches; every command finishes; per-checkpoint time measured.
Failure: any mismatch or crash, which is diagnosed and fixed before the full run is defined.

## Time and cost

Not measured yet (that is the point). Rough guess: install 2 min, download 1–3 min, mining 5–20 min per setting
on one core, checkpoints under 2 min each, analysis a minute. Total under 1 h on one H100 (~$3/h), so the 2 h cap
and $10 budget leave room. GPU memory: activations for the context-96 manifest are 3 × 16384 × 8 × 512 float32
≈ 0.8 GB, the 512 manifest half that; one process. A100 is listed because float64 eigendecomposition needs a
data-centre GPU; consumer cards have little float64 throughput.

## If something fails

A step erroring: read the log, fix the code on the coordinator, `orch push`, rerun from that step (earlier
outputs are on disk; mining writes its manifest only at the end, so an interrupted mine is rerun). Mining slower
than 30 min per setting: stop it, reduce nothing in the pilot, and parallelise mining in the full run. Out of
memory: lower `--batch`. Nothing here waits for the user. Per-checkpoint files are written as each finishes.

## Fixed rules

None: no claim rests on the pilot. The mining definitions and sizes it fixes are carried into the full run's
definition, which is reviewed.

## Questions asked before launch

None needed: the user's brief gives a standing go-ahead for the experiments in it with no compute cap; the
plan asks each track to pilot first.

## Review

skipped: infrastructure pilot that only measures timing and runs the checks; no claim rests on it. The full run's
definition is reviewed.

## Amendments

- 2026-12-01 23:30 UTC. First attempt failed at install: the worker's system Python is externally managed (PEP 668), and `$EXP_DIR` is relative to the project root, so it broke after `cd`. Commands now use `pip install --break-system-packages` (disposable worker) and `E=/workspace/persistence/$EXP_DIR`. No other change.

## Outcome

Run 2026-12-01, ~20 min on one H100 (~$1.5 of $10). Write-up: [README.md](README.md).
- All mining checks 0 mismatches; hook checks exact; 154 step branches; every command finished after two fixes
  (install flag and path, recorded above; `embed_out` renamed in transformers 5.25).
- Timing: mining 30 s / 71 s, one checkpoint 40–48 s.
