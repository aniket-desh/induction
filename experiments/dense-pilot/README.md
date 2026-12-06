# Pilot: a dense-checkpoint replica of Pythia-70M's training can be built, and over 64 steps it stays close to the released checkpoints

The recipe reconstructed in [`induction/dense/RECIPE.md`](../../dense/RECIPE.md) reproduces the released Pythia-70M
run over its first 64 training steps closely enough to be used: in the setting adopted for the full runs, the
replica's step-64 weights are 0.0066 from the released step-64 weights (distance relative to the released update
from step 0) and its held-out loss is 0.001 nats away. The same distance is 0.0144 for a run whose data is shifted by
one update and 0.169 for a run on data 2000 updates later. The pre-registered step-64 decision rule failed as first
written, though, and passes only narrowly after a precision fix chosen while looking at this same distance, so the
full runs carry their own validation (`dense-main`). The paired data-order check confirms the step-to-rows mapping
at released steps 2000 and 3000 and is inconclusive at step 1000.

## The evidence

**Replica against released step 64** (512 validation rows × 2048 tokens of pile-uncopyrighted for loss; parameter
distance ‖θ_x − θ_released‖ / ‖θ_released − θ_0‖ with the replica rounded through fp16 like the released files):

| Run (64 updates from released step 0) | Parameter distance | Embedding only | Loss − released (nats) |
|---|---|---|---|
| Published order, adopted setting (`--micro 32 --match_grad_scale 1`) | **0.0066** | 0.0070 | −0.0010 [−0.0010, −0.0009] |
| Same, micro-batch 16 with matched scale | 0.0066 | 0.0071 | −0.0010 |
| Data shifted by one update, adopted setting | 0.0144 | 0.0277 | −0.0011 |
| Data shifted by 2000 updates, adopted setting | 0.169 | 0.370 | +0.0009 [−0.0005, +0.0021] |
| Published order, first setting (gradients scaled down by accumulation) | 0.0357 | 0.0073 | −0.0011 |
| Two replicas differing only in summation order (micro-batch 16 vs 8, first setting) | 0.0002 | 0.0003 | 0.0000 |

Brackets are 95% bootstrap intervals over the 512 rows. All loss differences are within 0.0012 nats of released at
step 64, and loss doesn't distinguish the published order from the off-by-one or first-setting runs; the parameter
distance does.

**Recipe checks from the released checkpoints alone:**

- Released `step1` is bit-identical to `step0` (all 70 426 624 values), as gpt-neox v1.0's scheduler implies: the
  first update runs at learning rate 0 and only fills Adam's moments.
- Released step 0 matches Pythia's initialisation formulas: per-tensor std 0.02791–0.02798 against small_init's
  0.02795 (embedding, QKV, MLP-in, unembedding) and 0.01470–0.01475 against wang_init's 0.01473 (attention-out,
  MLP-out); every bias exactly 0, every LayerNorm weight 1 and bias 0. Every value of the 15 released checkpoints
  checked (steps 0, 1, 2, 4, …, 512, 1000, 2000, 3000, 4000) is exactly representable in fp16, although the files
  are float32.
- The preshuffled data is 146 432 000 rows of 2049 uint16 tokens (`document.idx` header), so the rows of update u
  are a byte range of shard 0; the first 4200 updates (17.6 GB) were fetched by byte range (the first attempt's
  timing log was overwritten by the rerun, which found the file on disk).
- Step-to-rows mapping, checked by memorisation. For each batch u near a released step N, d_u is the mean loss of
  its first 512 rows under step N minus under step N+1000; batches step N has just trained on should have lower d.

  | N | d for updates N−1, N, N+1 | Mean d of 12 unseen batches | z at the expected boundary |
  |---|---|---|---|
  | 2000 | 0.1015, **0.1267**, 0.1398 | 0.1430 | −9.9 |
  | 3000 | 0.0432, **0.0678**, 0.0827 | 0.0842 | −11.8 |
  | 1000 | 0.4134, **0.4348**, 0.4429 | 0.4438 | −2.2 (−6.3 one update earlier) |

  At steps 2000 and 3000 the batch of update N lies below all 12 unseen batches (z = −9.9, −11.8), which the
  fixed rule reads as confirming the mapping; d rises over the last few trained updates rather than in one step,
  with the largest rise between updates N−1 and N. At step 1000 the check is inconclusive under the fixed rule
  (z = −2.2): the batch of update 1000 is below the unseen batches by about half as much as at 2000 and 3000, and
  the largest rise in d is again between updates 999 and 1000.

**Throughput:** 450–505 thousand tokens/s per H100 under DDP with eager SDPA attention, 78–85 s for 64 updates on
4 GPUs including start-up (78–81 s at micro-batch 16 and 32, 85 s at micro-batch 8), so a 4096-step run takes about 80 min on 4 GPUs. `torch.compile` crashed with a CUDA
illegal memory access and is not used. ind-core's P2–P4 pipeline on a local checkpoint takes about 3 min per
checkpoint per GPU for the two primary cells at 8192 families.

## How it was done

`induction/dense/train.py` trains HF `GPTNeoXForCausalLM` with plain PyTorch DDP on 4 H100s from the released step-0
weights: AdamW (β 0.9, 0.95; ε 1e-8; weight decay 0.1 except biases and LayerNorm), learning rate 1e-3·a/1430 for an
update preceded by a applied updates (so the first runs at 0), then gpt-neox v1.0's cosine after 1430, gradient clipping 1.0, 1024 × 2048 tokens per update, fp16 autocast with a reimplementation of
DeepSpeed's dynamic loss scaler, update u on rows [(u−1)·1024, u·1024). The definition is
[EXPERIMENT.md](EXPERIMENT.md); its Amendments record every change. `run_pilot.sh`, `investigate.sh`,
`investigate2.sh` and `smoke_measure.sh` are the exact commands; `compare_*.json` hold per-tensor numbers.

## How it was checked

- A fact-check pass against the logs and JSON files corrected fourteen statements in a first draft, the main
  ones: a claimed fp16-overflow skip at iteration 1000 (the same signature appears at 2000 and 3000, and the
  timing conflicts with the loss scaler, so it was dropped), the ratio to the summation-order floor (37, not 33),
  and the download timing (not in any surviving log).

- The data-format assertions (idx magic, dtype, row count, row sizes, pointers) passed before any download.
- Identity checks: compare at step 0 gives a replica update norm of exactly 0 and loss difference 0 for every run;
  two replicas that differ only in micro-batch size are 0.0002 apart, so summation order and any run-to-run
  nondeterminism together move the step-64 weights by 0.0002 (measured in the first setting).
- **The step-64 decision rule failed as first written and changed the recipe.** With gradients back-propagated as
  (mean loss / accumulation steps) × loss scale, the published-order run was 0.0357 from released and the
  off-by-one run 0.0378, so the rule (published < 0.5 × both controls, overall and on the embedding) failed
  overall while passing on the embedding. Per tensor, the unembedding (0.042), the layer-4 QKV bias (0.63) and QKV
  weight (0.078) were equally far from released in the published and off-by-one runs and only somewhat further in
  the 2000-update shift (0.099, 0.66, 0.112), which pointed at numerics rather than data. The original
  back-propagated each 32-sequence micro-batch's own mean × loss scale; dividing by the accumulation count (16 at
  micro-batch 16, 8 at micro-batch 32) made each sequence's fp16 activation gradients 8× smaller than the
  original's, and small ones underflowed.
  Back-propagating each micro-batch's own mean × scale (and unscaling by scale × steps) cut the distance to 0.0066
  (unembedding 0.0056, layer-4 QKV bias 0.021); micro-batch 32 without it stayed at 0.0357. With the controls rerun
  in the same setting, the rule passes: 0.0066 < 0.5 × 0.0144 overall and 0.0070 < 0.5 × 0.0277 on the embedding.
- The measurement chain the full runs use (`pythia.run --ckpt_root`, then `dense/agree.py` and `dense/order.py`)
  ran cleanly on two released and two replica checkpoints (the first-setting replica, which is fine for a
  pipeline check); I is 0.000 at steps 0 and 64 for both, as expected
  before induction exists.
- The first version of the replica-against-replica comparison rounded only one side through fp16, which inflated
  the floor to 0.0074; fixed, it is 0.0002.

## Not yet checked

- Whether the replica keeps tracking beyond step 64. Chaotic divergence grows with training, so closeness at step
  64 says little about step 1000; `dense-main` tests this at every released step up to 4000 with criteria fixed in
  advance, including a comparison with runs from a different data order and different initial weights.
- The remaining 0.0066 is about 37 times the summation-order floor (measured in the first setting). The pilot's
  pre-registered descriptive reading called a ratio up to about 3 "as close as floating-point differences allow",
  so by that reading part of the residual comes from the recipe or the precision regime. It is attributed to
  autocast (fp32 residual stream, LayerNorm and softmax in fp32) against the original's all-fp16 model, but no
  all-fp16 emulation was tried.
- Why the order check is weaker at step 1000 than at 2000 and 3000 is not known.

## Judgement calls

- **Adopting the matched gradient scale after seeing the failure.** The setting was chosen to reduce the very
  distance the rule reads, so the narrow pass (0.0066 against a threshold of 0.0072) is exploratory. It was adopted
  anyway because it has a mechanism (it reproduces the original's per-micro-batch fp16 gradient magnitudes) and
  because the full runs are judged on their own pre-registered criteria, not on this rule.
- **The off-by-one control is weak by construction.** It shares 63 of its 64 batches with the published order, so
  no step-64 distance can separate them by much. The direct evidence for the mapping is the memorisation check at
  steps 2000 and 3000. A stronger control would compare at step 1 or 2, but there the released weights are
  dominated by fp16 rounding (cumulative learning rate 7e-7 at step 2 against an fp16 spacing of 1.5e-5 at
  |w| ≈ 0.028).
- **4 GPUs instead of 8**, because no 8-GPU node was in stock; only the accumulation count changes.

## What this means

The data layout, initialisation and schedule match the released checkpoints, and the data order is confirmed at
steps 2000 and 3000 (inconclusive at 1000). The trainer ends 64 steps 0.0066 from the released run, about 37 times
its own summation-order floor; by the pilot's descriptive criterion part of that residual comes from the recipe or
the precision regime, attributed to autocast but not tested. The full replica run
(`dense-main`) and three variability runs (`dense-seed1`, `dense-seed2`, `dense-perm`) use this setting. Their
inputs (training rows, validation rows, released checkpoints) are on `/workspace-global/induction-dense/`.
