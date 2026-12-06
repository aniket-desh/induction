---
name: dense-pilot
title: Pilot: Pythia-70M dense replica — data access, recipe checks, throughput, 64 steps vs released
status: done
gpu: NVIDIA H100 80GB HBM3,NVIDIA H200,NVIDIA A100-SXM4-80GB
count: 4
min_gpu_gb: 80
hours: 2
budget_usd: 60
disk_gb: 150
data:
secrets:
approved_utc: 2026-12-02T00:21:40Z
result: supported
finished_utc: 2026-12-02T01:28:49Z
writeup: induction/experiments/dense-pilot/README.md
---

# Pilot: Pythia-70M dense replica — data access, recipe checks, throughput, 64 steps vs released

## Question

PLAN.md stage P8 repeats the first ~4000 training steps of `EleutherAI/pythia-70m` from its released step-0
weights on its published data order, with a checkpoint every 16 steps, so that changes inside the released gap
between steps 512 and 1000 (where induction appears) can be ordered. Before the full runs are defined this pilot
answers five practical questions:

1. Can the published data order be read: is `EleutherAI/pile-standard-pythia-preshuffled` laid out as
   146 432 000 rows of 2049 uint16 tokens, so that the rows of update u are a byte range of shard 0 that can be
   fetched directly, and how long does the 17 GB prefix for 4200 updates take?
2. Do the released checkpoints agree with the recipe as reconstructed in `induction/dense/RECIPE.md` where it can
   be checked without training: released step1 identical to step0 (the first update uses lr = 0), the
   initialisation scales of step0 equal to Pythia's init formulas, and the step-to-rows mapping (the batch a
   released checkpoint trained on last has a lower loss under it than neighbouring unseen batches)?
3. Tokens per second per GPU of the trainer under DDP on 8 GPUs, with and without `torch.compile`, which sets the
   pod size and time cap of a 4096-step run.
4. Over 64 training steps from the released step0 weights, how close does the replica stay to released steps
   1–64 in parameters and held-out loss?
5. Is that closeness specific to the published data order and the step-to-rows mapping: do 64-step runs on the
   published order shifted by one update (an off-by-one mapping) and by 2000 updates (other data) end up clearly
   further from the released checkpoints, measured against the distance between two replicas that differ only in
   floating-point summation order?

## Hypothesis

From the recipe: step1 == step0 exactly; step0 per-tensor std within a few percent of small_init sqrt(2/(5·512))
= 0.0280 (embedding, QKV, MLP-in, unembedding) and wang_init 2/(6·sqrt 512) = 0.0147 (attention-out, MLP-out),
biases 0, LayerNorm weight 1 and bias 0. Replica at step 64: much closer to released step 64 in parameters than
either shifted-data run, and within a small factor of the replica-to-replica distance. What would count against
the recipe: step1 ≠ step0 (the first update had nonzero lr, so the schedule is shifted by one), init scales off by
more than ~5% (a different init scheme), the off-by-one run as close as or closer than the published-order run
(mapping offset), or the published-order run no closer than the 2000-update shift (data order not reproduced).

## Method

Code in `induction/dense/` (docstrings state every definition; `RECIPE.md` gives the recipe with sources):

- `common.py` recipe constants, learning-rate schedule lr(a) = 1e-3·a/1430 for a ≤ 1430 applied updates, then the
  gpt-neox v1.0 cosine; checkpoint schedule; mapping update u → rows [(u−1)·1024, u·1024); DeepSpeed-style dynamic
  loss scaler (init 2^12, window 1000, hysteresis 2). Exact checks run first (`python3 dense/common.py`).
- `fetch.py data`: reads the header and first/last entries of `document.idx` by HTTP range (asserts magic, uint16
  dtype code 8, 146 432 000 rows, row sizes 2049, pointers 4098·i), then downloads bytes [0, 4200·1024·4098) of
  `document-00000-of-00020.bin` (17.6 GB) with parallel range requests to container disk; records dataset
  commit and SHA-256. `fetch.py val`: first 512 rows of 2049 tokens of the pile-uncopyrighted validation file,
  documents joined by the end-of-document token as in training (held-out loss set). `fetch.py released`: released
  checkpoints at steps 0, 1, 2, 4, …, 64, 128, 256, 512, 1000, 2000, 3000, 4000 to the global volume, with commits.
- `validate.py weights` (question 2a, b; also the fraction of released weights exactly representable in fp16,
  since the released `model.safetensors` files are float32 next to a float16 `pytorch_model.bin`, so whether they
  hold true fp32 master weights or upcast fp16 values must be read from the values).
- `validate.py order` on released steps N = 1000, 2000, 3000 (question 2c), paired across checkpoints so batch
  content cancels: for the batches of updates N−4 … N+4 and 8 later unseen batches, d_u = mean over the first
  512 rows of loss under step N minus loss under step N+1000 (float32). The batches u ≤ N were just trained on
  under step N, the batches u > N not yet, and all are ~1000 updates old under step N+1000, so d_u should step
  down at u = N. The reading is fixed in `validate.py`'s docstring (confirmed if z < −3 against the 12 unseen
  batches and d_N below all of them; otherwise inconclusive) and is descriptive: the mapping decision comes from
  the replica runs below.
- `train.py` (torchrun, 8 GPUs, DDP, fp16 autocast with dynamic loss scaling, AdamW with gpt-neox's weight-decay
  groups, checkpoints saved in float32 like the released safetensors): 64 updates from released step0, checkpoints
  at 0, 1, 2, 3, 4, 8, 16, 32, 48, 64, in four runs: (a) published order, 16 rows per micro-batch; (b) published
  order, 8 rows per micro-batch (same gradients up to summation order: the numerical noise floor); (c) `offset:1`,
  the published order shifted by one update; (d) `offset:2000`, rows of updates 2001–2064. Then a 24-update timing
  run with `torch.compile` saving nothing.
- `validate.py compare` at steps 0, 1, 2, 4, 8, 16, 32, 64 for (a), (b), (c), (d) against released, and (a) against
  (b): relative parameter distance param_rel = ‖θ_x − θ_y‖/‖θ_y − θ_0‖ overall and per tensor, cosine between
  the two updates θ − θ_0, and the paired held-out loss difference per val row with a bootstrap interval over the
  512 rows (descriptive). Steps 2–8 are dominated by tiny learning rates (cumulative lr 7e-7 at step 2, 2e-5 at
  step 8), so decisions are read at step 64 only.

## Inputs

Downloaded by the job from the Hub (public): `EleutherAI/pile-standard-pythia-preshuffled` (17.6 GB prefix of
shard 0 and ~100 bytes of `document.idx`), `monology/pile-uncopyrighted` `val.jsonl.zst` (streamed until 512 rows),
`EleutherAI/pythia-70m` at 15 revisions (282 MB float32 safetensors each). Everything is written to container
disk (`/root/dense`) and copied at the end to `/workspace-global/induction-dense/` (1.0 PB free) with plain writes
and marker files last, because the global volume refuses renames and in-place overwrites; the full runs reuse it.

## Commands

```bash
set -euo pipefail
E=/workspace/persistence/$EXP_DIR
G=/workspace-global/induction-dense
W=/root/dense
cd /workspace/persistence/induction
export TOKENIZERS_PARALLELISM=false
pip install -q --break-system-packages -r dense/requirements.txt
pip freeze > $E/pip_freeze.txt; nvidia-smi > $E/nvidia_smi.txt
python3 dense/common.py | tee $E/common_check.log
( time python3 -m dense.fetch data --out $W/data --updates 4200 ) 2>&1 | tee $E/fetch_data.log
( time python3 -m dense.fetch val --out $W/data --rows 512 ) 2>&1 | tee $E/fetch_val.log
( time python3 -m dense.fetch released --out $W/released --steps 0,1,2,4,8,16,32,64,128,256,512,1000,2000,3000,4000 ) 2>&1 | tee $E/fetch_released.log
cp $W/data/*.json $E/
python3 -m dense.validate weights --released $W/released --out $E/weights.json 2>&1 | tee $E/weights.log
python3 -m dense.validate order --released $W/released --data $W/data/train_rows_u4200.bin --steps 1000,2000,3000 --out $E/order.json 2>&1 | tee $E/order.log
NG=$(nvidia-smi -L | wc -l)
export OMP_NUM_THREADS=$(( ${ORCH_CPUS:-8} / NG > 0 ? ${ORCH_CPUS:-8} / NG : 1 ))
T="torchrun --standalone --nproc_per_node $NG -m dense.train --data $W/data/train_rows_u4200.bin --init released:$W/released/step0 --updates 64 --save 0,1,2,3,4,8,16,32,48,64"
( time $T --micro 16 --order pythia      --out $W/runs/pilot-pythia ) 2>&1 | tee $E/train_pythia.log
( time $T --micro 8  --order pythia      --out $W/runs/pilot-pythia-micro8 ) 2>&1 | tee $E/train_pythia_micro8.log
( time $T --micro 16 --order offset:1    --out $W/runs/pilot-offset1 ) 2>&1 | tee $E/train_offset1.log
( time $T --micro 16 --order offset:2000 --out $W/runs/pilot-offset2000 ) 2>&1 | tee $E/train_offset2000.log
( time torchrun --standalone --nproc_per_node $NG -m dense.train --data $W/data/train_rows_u4200.bin --init released:$W/released/step0 --micro 16 --order pythia --updates 24 --compile 1 --no_save_after -1 --out /root/timing-compile ) 2>&1 | tee $E/train_compile.log || echo "compile run failed" | tee -a $E/train_compile.log
for r in pythia pythia-micro8 offset1 offset2000; do cp $W/runs/pilot-$r/train_log.jsonl $E/train_log_$r.jsonl; done
cp /root/timing-compile/train_log.jsonl $E/train_log_compile.jsonl || true
C="python3 -m dense.validate compare --val $W/data/val_rows_512.npy --steps 0,1,2,4,8,16,32,64"
for r in pythia pythia-micro8 offset1 offset2000; do
  $C --replica $W/runs/pilot-$r --released $W/released --out $E/compare_$r.json 2>&1 | tee $E/compare_$r.log
done
$C --replica $W/runs/pilot-pythia --released $W/runs/pilot-pythia-micro8 --out $E/compare_pythia_vs_micro8.json 2>&1 | tee $E/compare_pythia_vs_micro8.log
python3 -m dense.fetch copy $W/data --out $G/data
python3 -m dense.fetch copy $W/released --out $G/released
python3 -m dense.fetch copy $W/runs --out $G/runs
du -sh $G/* > $E/global_sizes.txt
```

## Expected outputs

`$EXP_DIR/`: logs with timings, `pip_freeze.txt`, data records (`train_rows_u4200.bin.json`,
`val_rows_512.npy.json`), `weights.json`, `order.json`, `train_log_*.jsonl`, `compare_*.json` (all small).
`/workspace-global/induction-dense/`: `data/` (17.6 GB training-row prefix, 2 MB val rows), `released/` (15
checkpoints, 4.2 GB), `runs/pilot-*/` (4 runs × 10 checkpoints × 282 MB, 11 GB; resume files not copied).

## Controls

- Runs (c) `offset:1` and (d) `offset:2000`: same init and recipe, data shifted by one update and by 2000. They
  show how far a replica gets from the released checkpoints when the mapping is off by one or the data differ.
- Run (b), micro-batch 8: the distance between two replicas that differ only in summation order is the scale on
  which "close" is read.
- The data-order check is paired across checkpoints (each batch's loss under step N minus under step N+1000).
- Compare at step 0 must give a replica update norm of exactly 0 (the save/load path is lossless in float32).

## Success and failure criteria

Pilot success: every command finishes; the idx assertions pass; tokens/s/GPU measured. Recipe findings, each with a
fixed consequence:

- step1 ≠ step0 → the schedule offset is revised (first update at lr 1e-3/1430) and runs (a)–(d) repeated before
  the full run is defined.
- step0 per-tensor std off its formula by > 5% → the seed-init runs draw each tensor with the measured std instead
  (recorded in RECIPE.md).
- **Data order and mapping (the decision), at step 64:** let D_x = param_rel(run x, released). The published order
  and mapping are reproduced if D_a < 0.5 · min(D_c, D_d), both overall and for `gpt_neox.embed_in.weight` (whose
  rows for tokens absent from a batch get no gradient, so it carries the data order most directly). If instead
  D_c < 0.5 · min(D_a, D_d) on both, the mapping is off by one: the full run uses `offset:1` (an amendment). If
  neither holds, the full run is not defined; the status file says so and the recipe is investigated.
- **Closeness, descriptive:** the ratio D_a / param_rel(a, b) at step 64. Up to about 3 is read as "as close as
  floating-point differences allow"; larger means part of the residual comes from the recipe or the precision
  regime, which is investigated (per-tensor breakdown) and reported but does not by itself block the full run when
  the decision above passes.
- Held-out loss differences are descriptive only: at step 64 every run, including the shifted ones, is expected
  within a few hundredths of a nat of released, so loss can't separate them.
- The paired order check is descriptive, read as fixed in `validate.py`; an inconclusive result is reported as such.

## Time and cost

Not measured yet. Estimate: install 2 min; data 17.6 GB at 100–300 MB/s = 1–3 min (10 min if slow); released
checkpoints 2 min; order check 3 × 17 batches × 2 checkpoints × 1 M tokens in float32, about 5 min; a 70M model on 2.1 M tokens per
update should take about 1 s per update on 8 H100s, so
four 64-update runs and a 24-update compile run at a minute or two each including start-up; compare 5 × 8
checkpoint pairs, 3 min; copies to the global volume 25 GB, 5 min. About 45 min in total; cap 2 h. 8 × H100 at about $4.4/h each is
$35/h, worst case at the cap with H200 under $95.

## If something fails

- A download fails after its retries: rerun the command (`data` resumes only whole-file, so a partial `.part` is
  redone; it is under 20 GB). If range requests are refused, download the whole shard 0 (30 GB) with
  `hf_hub_download` (an amendment).
- `torch.compile` fails: record it and use eager (no consequence beyond timing).
- Out of GPU memory at micro-batch 16: use 8 (an amendment).
- SDPA attention unavailable for GPT-NeoX in transformers 4.46.3: the trainer fails at load; switch to eager
  attention, measure, record.
- Nothing here waits for the user; each step's output is on disk as soon as it finishes.

## Fixed rules

None: no scientific claim rests on the pilot. Its consequences for the full runs are fixed above under
"Success and failure criteria".

## Questions asked before launch

None: the user's brief gives a standing go-ahead for every experiment in it with no compute cap (PLAN.md ground
rule 2), and the worker prompt asks for this pilot first.

## Review

Experiment-reviewer, 2026-12-02, first pass ("needs revision"); all findings fixed:
- P0 outputs written straight to the global volume, which refuses renames (the data `.part` rename, the
  `snapshot_download` move, `resume.pt.tmp`): everything now goes to `/root/dense` and is copied at the end with
  `fetch.py copy` (plain writes, files already present skipped, DONE markers last, resume files not copied).
- P1 order check compared different batches, so batch content would swamp a one-update effect, and its rule could
  adopt a chance minimum as an offset: now paired across checkpoints (step N minus step N+1000 on the same rows),
  window N−4 … N+4, fixed z rule with an "inconclusive" outcome, and descriptive only.
- P1 no noise reference or numeric criterion for "closer": added a micro-batch-8 replica (numerical floor) and an
  off-by-one run; the decision is now numeric at step 64 (D_a < 0.5 · min(D_c, D_d), overall and for the
  embedding), with a fixed consequence for each outcome.
- P1 held-out loss target not a criterion: loss is now descriptive only.
- Re-check, 2026-12-02: no P0/P1 left. P2s fixed: replica weights rounded through fp16 for the parameter metrics
  against released when released step0 is fp16-exact (`compare` decides and records it); a failing compile run no
  longer aborts the job; `copy_tree` writes every marker after all other files, deepest folders first; stale text.
- P2: decisions read at step 64 only (steps 2–8 are rounding-dominated); released safetensors are float32, so the
  weights check now reports the fraction of values exactly representable in fp16 and replica checkpoints are saved
  in float32; step 0 added to compare; compile-run log copied; sizes corrected. Idle GPUs during downloads accepted
  (no compute cap).

## Amendments

- 2026-12-02, before the first launch. No 8-GPU H100/H200/A100/B200 node was in stock (Runpod capacity: all
  unavailable at 8 GPUs; H100, H200 and A100-SXM4 "Low" at 4). The pilot now asks for 4 GPUs (H100, H200, then
  A100-SXM4-80GB) and runs torchrun with one process per GPU found; the global batch (1024 rows) and every other
  setting are unchanged, only the accumulation count doubles. Throughput is measured per GPU, so the full run can
  still be sized for 8. Budget lowered to $60 (4 × H200 at $5.29/h for the 2 h cap is $42).

- 2026-12-02 00:30 UTC. First attempt stopped in `fetch.py released`: `snapshot_download` inside a thread pool hit
  a tqdm thread-safety error. Downloads made sequential; the whole script was rerun (data and val were already
  on disk and skipped). No other change.
- 2026-12-02 00:45 UTC. **The step-64 decision failed as written.** D_a = 0.0357 (published order), D_c = 0.0378
  (offset:1), D_d = 0.173 (offset:2000); D_a < 0.5·min(D_c, D_d) fails overall, passes for the embedding
  (0.0073 vs 0.0277 vs 0.370). Per the fixed consequence the full run was not defined and the recipe was
  investigated. Per-tensor distances showed the overall norm dominated by tensors equally far from released in
  all three runs (embed_out 0.042, layer-4 QKV bias 0.63, layer-4 QKV weight 0.078), pointing at numerics, not
  data. Hypothesis: the replica back-propagated (mean loss / 8 accumulation steps) × loss scale, so its fp16
  activation gradients were 8× smaller than the original's (each original GPU back-propagated its own 32-sequence
  mean × loss scale) and small ones underflowed. `investigate.sh` added `--match_grad_scale` (each micro-batch
  back-propagates its own mean × loss scale; unscaled by scale × accumulation steps) and ran it with micro-batch
  32: D = 0.0066 overall (embed_out 0.0056, layer-4 QKV bias 0.021), against 0.0357 for micro-batch 32 without
  it, so the scale and not the micro-batch size was the cause. The replica-vs-replica floor, rerun with consistent
  rounding (the first version rounded only one side through fp16, which inflated it to 0.0074), is 0.0002.
  `investigate2.sh` reran the two controls in the new setting: D_c = 0.0144, D_d = 0.169, embedding 0.0070 vs
  0.0277 vs 0.370, and micro-batch 16 with matched scale gives 0.0066 too. With all runs in the same setting the
  rule passes (0.0066 < 0.0072 overall; 0.0070 < 0.0139 embedding). The pass is narrow overall and came after a
  change chosen to reduce this very distance, so it is reported as exploratory; the off-by-one control shares 63
  of its 64 batches with the published order, which limits how far any step-64 distance can separate them. The
  full runs use `--micro 32 --match_grad_scale 1` and are validated on their own pre-registered criteria.
- 2026-12-02 01:05 UTC. `smoke_measure.sh` added (pythia.run `--ckpt_root` on two released and two replica steps,
  then `dense.agree` and `dense.order`) to test the full run's measurement chain and time it. Its first attempt
  failed because the worker's code copy predated ind-core's manifest commit; `induction/pythia` and the manifest
  were pushed and it was rerun.
- torch.compile timing run crashed with "CUDA error: an illegal memory access"; eager SDPA is used (no
  consequence beyond timing).

## Outcome

Run 2026-12-02 00:23–01:20 UTC on 4 × H100, about $17 of $60. Write-up: [README.md](README.md).
- Data/idx assertions passed; tokens/s/GPU measured (450–505 k, eager; compile crashed).
- step1 == step0: holds (bit-identical). Init stds within 0.3% of the formulas: holds.
- Data-order check (descriptive): confirmed at steps 2000 and 3000 (z = −9.9, −11.8), inconclusive at 1000 (z = −2.2).
- Step-64 decision: **failed as written** (0.0357 vs 0.0378 off-by-one); after the recipe investigation and the
  adopted matched fp16 gradient scale, passes narrowly with all runs in that setting (0.0066 < 0.0072; embedding
  0.0070 < 0.0139); exploratory.
- Closeness (descriptive): ratio to the summation-order floor about 37, above the "about 3" reading, so part of the
  residual is attributed to the precision regime (untested).
