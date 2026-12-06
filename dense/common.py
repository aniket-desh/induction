"""Torch-free pieces of the dense replica: the Pythia-70M recipe constants, the learning-rate schedule, the checkpoint
schedule and the mapping from training update to rows of the preshuffled data. Sources for every constant are in
RECIPE.md.

Data. `EleutherAI/pile-standard-pythia-preshuffled` is one Megatron mmap dataset (`document.bin` split byte-wise into
21 shards, plus `document.idx`) of 146 432 000 = 143 000 x 1024 rows, each row 2049 uint16 token IDs (2048 inputs and
one extra target). Row i starts at byte 4098 * i of the concatenated `.bin`. Pythia's batch viewer reads the rows of
training iteration i (0-based) as `dataset[i*1024 : (i+1)*1024]`, so

    update u (1-based, the u-th call of train_step)  reads rows  [(u-1)*1024, u*1024)
    checkpoint `step{N}` is saved after N updates (gpt-neox v1.0 `train`: iteration += 1, then save).

Learning rate (gpt-neox v1.0 AnnealingLR, stepped by DeepSpeed after every applied update, not after an fp16
overflow skip). With a = number of updates applied before the current one (a = 0 on the very first update):

    W = 0.01 * 143000 = 1430 warmup iterations
    lr(a) = 1e-3 * a / W                                         a <= W
    lr(a) = max(1e-4, 1e-3 / 2 * (cos(pi * (a - W) / 143000) + 1))   a > W

so the first update uses lr = 0 (it only fills Adam's moment estimates), and released `step1` should equal `step0`.
"""
from __future__ import annotations

import math

import numpy as np

# ---------------------------------------------------------------- recipe (models/70M/pythia-70m.yml, gpt-neox v1.0)
LR_MAX = 1e-3
LR_MIN = 1e-4
TRAIN_ITERS = 143_000           # lr-decay-iters
WARMUP_ITERS = 0.01 * TRAIN_ITERS
BETAS = (0.9, 0.95)
EPS = 1e-8
WEIGHT_DECAY = 0.1              # yml value; the paper's 0.01 is a typo (pythia issue #132)
GRAD_CLIP = 1.0
BATCH_ROWS = 1024               # 32 GPUs x micro-batch 32, gas 1
SEQ = 2048
ROW = SEQ + 1
VOCAB_USED = 50277              # tokenizer size; the embedding has 50304 rows (padded)
# fp16 dynamic loss scaling (DeepSpeed DynamicLossScaler)
LS_INIT = 2.0 ** 12
LS_WINDOW = 1000
LS_HYSTERESIS = 2
LS_MIN = 1.0

DATA_REPO = "EleutherAI/pile-standard-pythia-preshuffled"
N_ROWS_TOTAL = TRAIN_ITERS * BATCH_ROWS
RELEASED_STEPS = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512] + list(range(1000, TRAIN_ITERS + 1, 1000))


def lr_at(applied_before: int) -> float:
    """Learning rate of an update preceded by `applied_before` applied (non-skipped) updates."""
    a = applied_before
    if a <= WARMUP_ITERS:
        return LR_MAX * a / WARMUP_ITERS
    return max(LR_MIN, LR_MAX / 2.0 * (math.cos(math.pi * (a - WARMUP_ITERS) / TRAIN_ITERS) + 1.0))


def save_steps(last: int = 4096) -> list[int]:
    """Every 16 steps through 2048, every 64 after that through `last`, plus every released step <= last."""
    s = set(range(0, min(last, 2048) + 1, 16)) | set(range(2048, last + 1, 64))
    s |= {r for r in RELEASED_STEPS if r <= last}
    return sorted(s)


def row_order(kind: str, n_updates: int) -> np.ndarray | None:
    """Row indices read by updates 1..n_updates, flattened (update u reads entries [(u-1)*1024, u*1024)).

    'pythia'      the published order: rows 0 .. n*1024-1 (returns None, meaning identity)
    'perm:SEED'   the same rows, randomly permuted with numpy's PCG64 seeded by SEED (a different data order)
    'offset:K'    the published order shifted by K updates (a control that reads other data)
    """
    n = n_updates * BATCH_ROWS
    if kind == "pythia":
        return None
    name, arg = kind.split(":")
    if name == "perm":
        return np.random.default_rng(int(arg)).permutation(n).astype(np.int64)
    if name == "offset":
        return np.arange(n, dtype=np.int64) + int(arg) * BATCH_ROWS
    raise ValueError(kind)


class RowReader:
    """Rows of the preshuffled data from a local copy of the first bytes of `document.bin` (shard 0 prefix)."""

    def __init__(self, path: str):
        self.mm = np.memmap(path, dtype=np.uint16, mode="r")
        assert self.mm.size % ROW == 0, "prefix file is not a whole number of rows"
        self.n = self.mm.size // ROW
        self.mm = self.mm.reshape(self.n, ROW)

    def rows(self, idx) -> np.ndarray:
        idx = np.asarray(idx, dtype=np.int64)
        assert idx.max() < self.n, f"row {idx.max()} beyond the local prefix ({self.n} rows)"
        if idx.size and np.all(np.diff(idx) == 1):
            return np.array(self.mm[idx[0]: idx[-1] + 1])
        return np.array(self.mm[np.sort(idx)])[np.argsort(np.argsort(idx))]


class LossScaler:
    """DeepSpeed's DynamicLossScaler (fp16 'loss_scale': 0 = dynamic) with hysteresis, consecutive_hysteresis=False:
    on overflow the update is skipped; the scale halves only once `hysteresis` overflows have used up the delay;
    after `window` iterations since the last overflow the scale doubles and the hysteresis budget refills."""

    def __init__(self, init=LS_INIT, window=LS_WINDOW, hysteresis=LS_HYSTERESIS, min_scale=LS_MIN):
        self.scale, self.window, self.delayed_shift, self.min_scale = init, window, hysteresis, min_scale
        self.cur_hysteresis = hysteresis
        self.cur_iter = 0
        self.last_overflow_iter = -1

    def update(self, overflow: bool):
        if overflow:
            if self.delayed_shift == 1 or self.cur_hysteresis == 1:
                self.scale = max(self.scale / 2.0, self.min_scale)
            else:
                self.cur_hysteresis -= 1
            self.last_overflow_iter = self.cur_iter
        elif (self.cur_iter - self.last_overflow_iter) % self.window == 0:
            self.cur_hysteresis = self.delayed_shift
            self.scale *= 2.0
        self.cur_iter += 1

    def state(self):
        return dict(scale=self.scale, cur_hysteresis=self.cur_hysteresis, cur_iter=self.cur_iter,
                    last_overflow_iter=self.last_overflow_iter)

    def load(self, s):
        self.scale, self.cur_hysteresis = s["scale"], s["cur_hysteresis"]
        self.cur_iter, self.last_overflow_iter = s["cur_iter"], s["last_overflow_iter"]


if __name__ == "__main__":       # exact checks of the schedule (numpy only)
    assert lr_at(0) == 0.0 and abs(lr_at(1) - 1e-3 / 1430) < 1e-15 and lr_at(1430) == 1e-3
    assert abs(lr_at(1431) - 1e-3 / 2 * (math.cos(math.pi / 143000) + 1)) < 1e-15
    assert lr_at(10 ** 9) == LR_MIN
    ss = save_steps(4096)
    assert {0, 1, 2, 4, 8, 16, 512, 1000, 2000, 3000, 4000, 2048, 2112, 4096} <= set(ss)
    assert 2064 not in ss and 1008 in ss
    p = row_order("perm:1", 3)
    assert sorted(p.tolist()) == list(range(3072))
    ls = LossScaler(window=4)
    ls.update(True); assert ls.scale == 4096 and ls.cur_hysteresis == 1     # first overflow: delay only
    ls.update(True); assert ls.scale == 2048                                 # second: halve
    for _ in range(4):
        ls.update(False)
    assert ls.scale == 4096, ls.state()                                      # window after last overflow: double
    print(f"ok: {len(ss)} save steps through 4096; lr(4000) = {lr_at(3999):.6g}")
