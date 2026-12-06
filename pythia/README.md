# `induction/pythia/`: Pythia library for brief §1–§4

Code for the matched induction intervention on Pythia checkpoints (PLAN.md Track P). Everything that touches a
model runs on a GPU worker; `common.py`, `prompts.py`, `analyze.py` and `plot_fig1.py` import no torch and run on
the coordinator. Each module's docstring holds its equations and definitions; this file documents the interfaces
that other workers build on.

| Module | What it does |
|---|---|
| `model.py` | GPT-NeoX forward pass over the HF state dict with named hook sites; `load(model_name, step)` |
| `prompts.py` | prompt-family design (cells), generation, rendering to token IDs, structural checks, manifest I/O |
| `build_manifests.py` | token pool from held-out Pile counts and all families of the P1 design (run once) |
| `measure.py` | behaviour readouts and light patching (P4) on one batch of families |
| `spectra.py` | per-block covariance accumulation on GPU and spectra with a delete-one-block jackknife |
| `run.py` | P2 + P3 + P4 at a list of checkpoints, one folder per step |
| `analyze.py` | bootstrap / jackknife summaries and the onset rule → small files for plotting |
| `plot_fig1.py` | figure 1 and the patching heatmaps from the summaries |
| `checks.py` | the exact checks of P0–P4 (run on a worker) |
| `common.py` | torch-free helpers: `site_names`, `checkpoint_steps`, `jackknife`, unbiased moment estimators |

## Loading a checkpoint and hook sites

```python
from pythia.model import load, Pythia
model, info = load("EleutherAI/pythia-70m", step=1000)    # info: model, revision 'step1000', step, commit (Hub hash)
logits = model.forward(tokens, readout_pos=q, hooks=None, cache=None)   # tokens (b, t) int64 on cuda; q (b,)
```

Local checkpoints (for example a dense-checkpoint replica): `load(name, step, ckpt_root=ROOT)` reads
`ROOT/step{N}/`, a folder written by HF `save_pretrained`; `info` then has `commit=None`, `path` and
`weights_sha256` (SHA-256 of each weight file). `run.py --ckpt_root ROOT` does the same for a whole run and records
the path and hashes in each `info.json` (and `analyze.py` in `revisions.json`).

`Pythia.forward(tokens=None, readout_pos=None, hooks=None, cache=None, resid=None, start_layer=0)` returns logits
`(b, V)` at `readout_pos`, or `(b, t, V)` if it is None. Pass `resid` = `resid_pre.{l}` (b, t, d) with
`start_layer=l` to resume mid-network (exact, since nothing before layer l depends on a patch at or after it).
Float32, TF32 disabled by the runners. Prompts start with `<|endoftext|>` (id 0).

Hook names (a hook is `fn(x, ctx) -> x | None`; `ctx` has the block's already-computed `v`, `pattern`, `z` and
`layer`; `cache` is a dict whose keys name the sites to store, filled in place):

| Hook | Shape | Meaning |
|---|---|---|
| `resid_pre.{l}`, l = 0..L | (b, t, d) | residual entering block l; `resid_pre.0` = token embedding (rotary model: no position embedding); `resid_pre.L` = after the last block, **before** the final LayerNorm |
| `v.{l}` | (b, nh, t, hs) | value vectors |
| `pattern.{l}` | (b, nh, tq, tk) | attention probabilities |
| `z.{l}` | (b, nh, t, hs) | per-head `pattern @ v`, before W_O |
| `attn_out.{l}`, `mlp_out.{l}` | (b, t, d) | block outputs (parallel residual: x_{l+1} = x_l + attn_out + mlp_out) |
| `ln_final` | (b, d) | final LayerNorm output at `readout_pos` only |

Plan site names used in all saved files: `resid_pre_0` = `resid_pre.0`, `resid_post_l` = `resid_pre.{l+1}`,
`ln_final`. `common.site_names(L)` gives them in storage order (S = L + 2 sites; 8 for pythia-70m). HF's
`output_hidden_states[L]` is after the final LayerNorm, i.e. it equals LN_f(`resid_post_{L-1}`), not
`resid_post_{L-1}`; `checks.py` verifies both relations.

## Prompt manifests

The manifest is a directory with `families_random.npz`, `families_natural.npz`, `pool.npz` and
`manifest_meta.json` (seed, dataset commit and file SHA-256, pool band and size). **Use the committed copy at
`induction/results/pythia/manifest/`** (built once by `pythia70m-pilot`; `SHA256SUMS` there pins each file) for
every Pythia run, so all experiments see exactly the same prompts.

```python
from pythia import prompts as P
cells, fams, meta = P.load_manifest(DIR)                  # list[Cell], {cell.name: arrays}, dict
toks, pos = P.render(cell, fams[cell.name], idx)          # toks (n, 6, T) int64; pos: dict of (n,) arrays
sel, ev = P.split(n_used)                                 # select = first 25% of the families used, eval = rest
```

- A `Cell` has `filler` (`random`|`natural`), `order` (`decoy-first`|`source-first`), `q` (query index, T = q + 1),
  `d` (source–query distance), `n` (families generated). `cell.name` = `f"{filler}_{order}_q{q}_d{d}"`.
  Primary cells: `random_decoy-first_q128_d32`, `natural_decoy-first_q128_d32` (16 384 families generated;
  pythia-70m uses the first 8192). Every other cell: 1024.
- Per cell arrays: `tok` (n, 6) uint16 = token IDs of [A, B, C, D, E, G]; `filler` (n, W) uint16 with
  W = q − 5; `dk` (n,) decoy key position; `doc`, `off` (n,) source document index and offset into
  `test.jsonl.zst` for natural filler (−1 for random).
- The six prompts of a family, in `P.CONDITIONS` order: `match-B, match-C, control-B, control-C, norepeat-B,
  norepeat-C`. Prompt index `ci`: condition `ci // 2` (match, control, norepeat), source token B if `ci` even.
- Positions in `pos`: `dk` decoy key, `dv` decoy value (always E), `sk` source key, `s` source value, `mid` a filler
  position between source and query, `q` query.

## Per-checkpoint outputs of `run.py`

`bash pythia/run_shards.sh MODEL OUT NPROC LOGDIR [run.py args]` (from `induction/`) starts one `run.py` process per
GPU. With `--claim` (which the script passes) each process takes the next checkpoint without `DONE` by creating
`step<N>/CLAIM` exclusively (`common.claim_next`), in the order: steps ≤ 4000 and 143000, then the rest coarse to
fine. A slow GPU therefore does fewer checkpoints instead of holding up its fixed share. The script deletes leftover
`CLAIM` files before each pass, so a rerun retries crashed or failed steps. Without `--claim`, `--shard i/k` takes
every k-th step (runs before 2026-12-02 09:30 UTC used this split).

`<out>/step<N>/` (written when the step finishes; `DONE` last):

| File | Content |
|---|---|
| `info.json` | model, revision, Hub `commit`, step, code commit, family counts, sites, timings, GPU |
| `behaviour.npz` | `<cell>/<k>` (F, 6) for k in `logit_B, logit_C, logit_E, lp_B, lp_C, lp_E, rank_S, top1` at the query |
| `spectra.npz` | `<cell>/eig` (G, d) float32 eigenvalues (descending) of the full-sample covariance; `<cell>/<stat>` (R, G) for stat in `pr, erank, totvar, top1, top5, top10` with R rows = [all families, 32 delete-one-block replicates, first 1/8, 1/4, 1/2 of families] (R = 1 when not jackknifed); `<cell>/pr_unb` (G,) primary cells. G index = `site * 3 + condition` |
| `patch.npz` | `<cell>` (F, 6, 3, L+1) float32 signed patch effect per recipient prompt, kinds [src, query, edge], layer l = 0..L (edge defined for l < L); primary cells, all families |
| `act_q_<cell>.npy` | (n_actq, 6, S, d) float16 query activations at the S sites for the first `n_actq` = 256 families of each primary cell, every step (an audit sample; spectra use all families, in memory) |
| `slots_<cell>.npy` | (F, 6, 6, S, d) float16 activations at positions [dk, dv, sk, s, mid, q]; decoy-first q = 128 cells, only at `--slot_steps` (none by default; the pilot saved them at its three steps) |
| `allpos_<cell>.npy` | (n_allpos, 6, T, L+1, d) float16 every position, sites `resid_pre_0, resid_post_0..L-1`; first `n_allpos` (64) families of the same cells, only at `--slot_steps` |

F is the number of families used in the cell (8192 primary, 1024 otherwise for pythia-70m). Spectra rows pool the
B and C prompts of a condition (2F rows), centred over examples. Patch effects are signed so positive means
"moved toward the donor's source token"; the donor of prompt `ci` is prompt `ci ^ 1` of the same family.

Bulk activations are not kept (coordinator decision, 2026-12-02): regenerate any of them on a GPU from `load` +
`render` (with `cache={...}` naming the hook sites), which takes seconds per cell and checkpoint.

## Summary files of `analyze.py`

`behaviour.npz` (`mean, lo, hi` of shape (steps, cells, stats), names in `stats`, `cells`, `steps`; bootstrap
replicates of the key statistics go to `--boot_out`), `patch.npz` (`<cell>/<select|eval>` of shape (steps, kind,
layer, comp, [mean, lo, hi]) with comps [match, control, norepeat, match−control, match−norepeat]; `lstar`),
`spectra.npz` (`<cell>` (steps, site, comp, stat, [est, se, lo, hi]) with comps [match, control, norepeat, m−c, m−n,
rel m−c, rel m−n], primary cells; `<cell>/samplesize`; `<cell>/pr_unb`; `<cell>/rel_change_since_step0`),
`spectra_other.npz` (other cells: est and se of pr, erank, totvar), `onsets.json` (onset intervals, flatness numbers,
primary and secondary rank readouts), `revisions.json`.
