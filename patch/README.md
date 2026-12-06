# `induction/patch/`: full patching (P5) and lag versus source alignment (P6)

Code for PLAN.md stages P5 and P6 (brief §3 and §4), built on the shared Pythia library in `../pythia/` (imported,
not modified). Everything that touches a model runs on a GPU worker; `analyze_p5.py` (without `--gpu`),
`analyze_p6.py` and the plotting import no torch. Each module's docstring holds its definitions and equations.

| Module | What it does |
|---|---|
| `ckpt.py` | checkpoint source: a Hub repo (branch `step{N}`) or a local root of HF `step{N}/` folders |
| `p5.py` | every P5 patch group on one batch of families |
| `p6.py` | per-block moments for the position-centred autocorrelation, source-aligned and paired-difference dot products; the held-out ridge decoder |
| `run.py` | `--what p5|p6` at a list of checkpoints, one folder per step, `DONE` last |
| `checks.py` | the exact checks (self-patch, source patch at layer 0 = Δ, pre-source nulls, synthetic autocorrelation and decoder, label shuffle) |
| `analyze_p5.py` | paired bootstrap over families, candidate heads and the layer ℓ* chosen on `select` |
| `analyze_p6.py` | delete-one-block jackknife series per distance cell, distance band and primary cell |

## Running on other checkpoints

`--source` is either a Hub repo or a local directory holding `step{N}/` folders written by `save_pretrained`
(for example the dense-checkpoint replica under `/workspace-global/induction-dense/`). With a local source,
`--steps default` means every step folder present (P6) or the plan's P5 steps that exist (P5), and each
`info.json` records the path and the SHA-256 of the weight files instead of a Hub commit. A larger Pythia model
works unchanged (`--n_primary 16384` for d_model > 1024, per PLAN.md P1).

## Patch groups (P5)

Every prompt is a recipient once. `R`, `Rshuf`, `HQ`, `HV` use the B↔C partner (or another family) as donor and
are signed so positive means "toward the donor's source token"; `HK` is an edge knockout; `KEY`, `KEYsk`, `KZS`,
`KES` take the donor from the other key condition (match↔control, same source token) and test what the source
position must know about the token before it. See `p5.py` for the exact hook of each group and
`analyze_p5.py` for how per-family effects and the transfer K are formed.
