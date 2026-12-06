# Pythia-70M training recipe, as reconstructed for the dense replica

This is what the replica in `induction/dense/` implements and where each value comes from. Pythia-70M was trained
with gpt-neox (tag v1.0, the version the Pythia README tells users to check out) under DeepSpeed; the replica uses
plain PyTorch and HF `GPTNeoXForCausalLM`, so a few things can only be matched approximately. Those are listed at
the end with what was assumed. Items marked *checked in the pilot* are tested against the released checkpoints in
`experiments/dense-pilot/` before any full run.

Sources (read 2026-12-02):

- [C] the 70M config, `models/70M/pythia-70m.yml` in github.com/EleutherAI/pythia (main).
- [R] the Pythia README, same repository; [V] its `utils/batch_viewer.py`.
- [P] Biderman et al. 2023, "Pythia", arXiv 2304.01373, §2.4 and Appendix E (Table 6).
- [N] gpt-neox v1.0: `megatron/learning_rates.py`, `megatron/training.py`, `megatron/data/gpt2_dataset.py`,
  `megatron/data/data_utils.py`, `megatron/model/init_functions.py`, `megatron/model/transformer.py`,
  `megatron/model/gpt2_model.py`, `megatron/neox_arguments/neox_args.py`; `megatron/model/utils.py` from main.
- [I] pythia issue #132 (maintainer reply on weight decay).
- [H] the Hub: file listing of `EleutherAI/pile-standard-pythia-preshuffled`, `EleutherAI/pythia-70m` revisions.

## Model

6 layers, d_model 512, 8 heads, sequence length 2048, rotary embeddings on 25% of each head's dimensions, untied
embedding and unembedding, parallel attention and MLP (`gpt-j-residual`), no dropout (hidden and attention dropout
0) [C]. The HF config of `EleutherAI/pythia-70m` encodes the same architecture, and the replica loads it from the
released step-0 folder.

## Optimiser and schedule

| Setting | Value | Source |
|---|---|---|
| Optimiser | Adam, `apex.optimizers.FusedAdam` (falls back to DeepSpeed's FusedAdam) | [C] `"type": "Adam"`; [N] `get_optimizer` |
| Betas, eps | (0.9, 0.95), 1e-8 | [C] |
| Weight decay | 0.1 on all weights except biases and LayerNorm parameters | [C] `"weight-decay": 0.1`; [I] "this is an error in the paper ... we used 0.1"; groups from [N] `get_params_for_weight_decay_optimization` (main) |
| Peak lr, min lr | 1e-3, 1e-4 | [C]; [R] table |
| Warmup | 0.01 × 143000 = 1430 iterations, linear from 0 | [C] `"warmup": 0.01`; [N] `warmup_iter = neox_args.warmup * num_iters` with num_iters = lr-decay-iters = 143000 |
| Decay | v1.0 cosine: lr = 1e-3/2 · (cos(π (a − 1430)/143000) + 1), floored at 1e-4 | [N] `AnnealingLR.get_lr` (v1.0) |
| Batch | 1024 sequences of 2048 tokens (2 097 152 tokens) per update; 32 GPUs × micro-batch 32, no accumulation | [C], [P] §2.4, [R] |
| Gradient clipping | global norm 1.0 | [C] |
| Precision | fp16 mixed precision, dynamic loss scale: initial 2^12, window 1000, hysteresis 2, minimum 1 | [C] `fp16` block; [R] "fp16 for all models except" 1B |
| Steps | 143000 updates | [C] |

**First update at lr 0.** `AnnealingLR.__init__` calls `step(0)`, so the lr before the first update is
1e-3 · 0/1430 = 0, and v1.0's warmup uses the plain iteration count (main later changed it to `max(1, n)`) [N].
DeepSpeed steps the scheduler after each applied update. So update u (1-based) runs at lr 1e-3 · (a/1430), where a is
the number of updates applied before it, and the first update only fills Adam's moment estimates. The prediction
that released `step1` is bit-identical to `step0` was *checked in the pilot and holds* (all 70 426 624 values equal).

**Overflow skips.** Under DeepSpeed's fp16 engine an update whose gradient overflows is skipped and the lr scheduler
is not stepped, but gpt-neox's iteration counter still advances ([N] `train`: `iteration += 1` after every
`train_step`; `skipped_iter` is only logged). The replica does the same, so its checkpoint `step{N}` is after N
iterations, some of which may be skipped updates. Whether the original run skipped any early updates is not known
(its logs were not read); the replica logs its own skips.

**Loss.** Mean next-token cross-entropy over all 2048 positions of each sequence; `eod_mask_loss` defaults to False
in v1.0 [N] and the config doesn't set it. No attention reset at document boundaries (no such option set in [C]).

## Initialisation

`small_init` N(0, 2/(5·d)), std 0.02795 for d = 512, on the embedding, the fused QKV projection, the MLP input
projection and the untied unembedding; `wang_init` N(0, (2/(L·√d))²), std 0.01473, on the attention output and MLP
output projections [N] `init_functions.py`, `transformer.py`, `gpt2_model.py`. Bias and LayerNorm initialisation are
not in the v1.0 files read; Megatron's standard (biases 0, LayerNorm weight 1 and bias 0) is assumed. *Checked in
the pilot*: released step0 has every bias exactly 0, every LayerNorm weight exactly 1 and bias 0, and per-tensor
stds within 0.3% of the formulas (e.g. 0.02795 and 0.01472–0.01475 against 0.02795 and 0.01473). The main replica doesn't depend on this,
because it starts from the released step-0 weights; the two seed-variability runs do.

## Data and data order

`EleutherAI/pile-standard-pythia-preshuffled` is the standard (non-deduplicated) Pile tokenized with the 20B
tokenizer and stored in the order Pythia saw it, "in order to guarantee preservation of the data order seen by the
Pythia models" [R]. It is one Megatron mmap dataset, `document.bin` split byte-wise into 21 shards
(`document-000NN-of-00020.bin`, 30 GB each and a 78 MB tail) plus `document.idx` [H]; the README merges them with
`unshard_memmap.py` [R]. Sequences are 2049 tokens ("a model of sequence length 2048 requires 2049 length
sequences") [R], and the batch viewer reads the sequences of iteration i as `dataset[i*1024 : (i+1)*1024]` [V].

The file sizes pin the layout down: the shards total 600 078 336 000 bytes = 146 432 000 × 2049 × 2, and 146 432 000
= 143 000 × 1024 [H]; `document.idx` is 1 757 184 042 bytes = 34-byte header + 12 × 146 432 000 (an int32 size and
an int64 pointer per sequence) + 8 bytes (a one-entry document index). So every row is a whole 2049-token
sequence, row i starts at byte 4098·i of the merged file, and the rows of update u are a contiguous byte range of
shard 0 for u ≤ 7149. `fetch.py` asserts the header (magic, uint16 dtype code, row count, first and last sizes,
first pointers) and downloads that byte range directly, without merging the 600 GB.

Mapping to checkpoints: gpt-neox increments `iteration` after each `train_step` and saves when the new value is in
`save_iters` [N], so `stepN` is the state after N iterations, and iteration u (1-based) reads batch u − 1 of the
viewer, rows [(u−1)·1024, u·1024). One thing in [N] doesn't fit on its face: v1.0's `GPT2Dataset` shuffles documents
and samples with a seeded RNG whenever it is built, with no visible switch, while the batch viewer reads raw rows.
The README's claim, and the fact that the stored rows are whole 2049-token samples, suggest the preshuffled file is
the output of that shuffle, so reading it in order reproduces training. This was *checked in the pilot* from the
released checkpoints alone: under released step N, the batches of updates ≤ N have a lower loss (relative to the
same rows under step N+1000) than the batches after N: at N = 2000 and 3000 the batch of update N is below all 12
unseen batches (z = −9.9 and −11.8), with the largest rise between updates N−1 and N; at N = 1000 the same shape
is about half as strong and the fixed rule calls it inconclusive (z = −2.2).

## Where the replica differs, and what was assumed

- **Precision.** gpt-neox ran the whole model in fp16 under DeepSpeed's fp16 engine with fp32 master weights and
  fused kernels (flash attention, fused masked softmax, fused bias-GeLU). The replica keeps fp32 weights and runs
  under `torch.autocast(float16)` with PyTorch SDPA attention: matmuls in fp16, LayerNorm, softmax and loss in fp32.
  Loss scaling reimplements DeepSpeed's `DynamicLossScaler` (`common.LossScaler`). Rounding differs, so trajectories
  can't be bit-identical.
- **Gradient magnitudes inside the fp16 backward (found in the pilot, adopted).** Each original GPU ran one
  micro-batch of 32 sequences and back-propagated (its own mean loss) × loss scale. A replica that accumulates
  micro-batches by back-propagating (mean loss / accumulation steps) × loss scale has fp16 activation gradients
  that many times smaller, and small ones underflow. In the pilot that made the unembedding, the QKV biases and
  the last layers drift from the released run: parameter distance to released step 64 was 0.036 (relative to the
  released update) against 0.0066 with `--micro 32 --match_grad_scale 1`, which back-propagates each micro-batch's
  own mean loss × loss scale and divides by (scale × accumulation steps) when unscaling, so per-micro-batch
  gradients have the original's magnitudes. Two replicas differing only in summation order are 0.0002 apart, so the
  remaining 0.0066 is the residual difference between autocast and the all-fp16 original. The full runs use this
  setting.
- **Adam variant.** apex and DeepSpeed FusedAdam default to `adam_w_mode=True` (decoupled weight decay, AdamW) with
  bias correction; [N] passes no override, so the replica uses `torch.optim.AdamW`. This is from the libraries'
  defaults, not read in this session.
- **Parallel layout.** The original split each batch over 32 GPUs (micro-batch 32, no accumulation, ZeRO stage 1);
  the replica uses 4 (or 8) GPUs × 8 (or 4) accumulated micro-batches of 32, with the per-micro-batch gradient scale
  described below. The gradient is the same mean over the same 1024 sequences; only summation order differs (two
  replicas with different micro-batch sizes are 0.0002 apart at step 64, relative to the update).
- **Starting weights.** The released `step0` is what the main replica starts from. Its `model.safetensors` is float32
  but every value is fp16-exact (checked in the pilot, as for every released step ≤ 4000), so the original fp32
  master weights are known only to fp16 rounding, a relative perturbation of up to about 5e-4 per weight.
- **Random initialisations** for the variability runs draw the formulas above with torch generators seeded 1 and 2.
  The original's seed 1234 [N] can't be reused meaningfully, since gpt-neox draws through Megatron's model-parallel
  RNG tracker.
- **Different data order** for the variability run: the same rows as the first 4096 updates, permuted at random
  (`common.row_order('perm:SEED')`), so by any step the run has seen a random subset of the same pool in a
  different order.
