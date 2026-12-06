---
name: patch-dense-pilot
title: Dense P5/P6 pipeline pilot: reduced-spec identity against patch70m-main, timing per configuration, replica checkpoint loading
status: done
gpu: NVIDIA H100 80GB HBM3
count: 1
min_gpu_gb: 80
hours: 1.5
budget_usd: 10
disk_gb: 100
data:
secrets:
approved_utc: 2026-12-02T05:18:36Z
result: supported
finished_utc: 2026-12-02T05:56:41Z
writeup: induction/experiments/patch-dense-pilot/README.md
---

# Dense P5/P6 pipeline pilot: reduced-spec identity against patch70m-main, timing per configuration, replica checkpoint loading

## Question

The follow-up `patch-dense` reruns P5 (patching) and P6 (lag versus source alignment) on the dense-replica
checkpoints. To fit about 4 hours on 8 GPUs, P5 runs a reduced set of groups and layers (`patch.run.SPECS`), and the
other three replicas run on half the families. This pilot answers three questions before that definition is fixed:

1. Does the reduced P5 spec reproduce `patch70m-main`'s raw values exactly, at the layers it computes?
2. How long does each configuration take per checkpoint? The configurations are: reduced P5 on 8192 families,
   reduced P5 on every second family, the step-4096 head-selection spec on `select`, and P6 without the
   distance-cell light patches.
3. Do the replica checkpoints (`/workspace-global/induction-dense/runs/<run>/step{N}/`) load and run through the same
   code?

It runs on **released** checkpoints, plus replica `main` at step 0, which is the released step-0 weights. So no dense
patching output is seen before `patch-dense` is defined.

## Hypothesis

None scientific. Expected: identity to float precision; reduced P5 at about 28% of the full-spec time (about 6 min
per primary cell at 8192 families on one H100); P6 without light patches somewhat under the 195 s per checkpoint of
`patch70m-main`.

## Method

Code: `induction/patch/` with two changes since `patch70m-main`. First, `p5.run_batch(..., spec=)` computes only the
listed groups and layers; `spec=None` keeps every group, so the old path is unchanged. Second, `run.py` gains
`--p5_spec`, `--p5_cells`, `--p5_select_only`, `--fam_stride` (keeping the original family indices in `fam_idx`)
and `--p6_light`. The pythia library is imported unchanged; manifest `results/pythia/manifest`; float32, TF32 off.

Checkpoints:
- `/workspace-global/induction-dense/released/step1000`: the released step-1000 weights, as fp32 safetensors.
- `/workspace-global/induction-dense/runs/main/step0`: replica `main` at step 0, which ind-dense's validation showed
  equals the released step-0 weights.

Configurations, all on one H100, sequential so the timings are clean:

| tag | checkpoint | command options |
|---|---|---|
| p5_dense | released 1000 | `--what p5 --p5_spec dense --p5_cells primary` (8192 families) |
| p5_dense_s2 | released 1000 | same, `--fam_stride 2` |
| p5_sel | released 1000 | `--what p5 --p5_spec dense_sel --p5_cells primary --p5_select_only 1` |
| p6_nolight | released 1000 | `--what p6 --p6_light 0` |
| rep_p5 | main step 0 | `--what p5 --p5_spec dense --p5_cells primary --fam_stride 2` |
| rep_p6 | main step 0 | `--what p6 --p6_light 0` |

## Inputs

Manifest `induction/results/pythia/manifest/` (committed); the checkpoints above on the global volume (mounted on
every worker). For the identity check (on the coordinator, after the pilot): `induction/runs/patch70m-main/p5/step1000/`
and `p6/step1000/` (raw `patch70m-main` outputs on the coordinator's volume).

## Commands

```
orch exec <pod> --wait --name pilot -- 'bash $EXP_DIR/pilot.sh'
```

`pilot.sh` (in this folder) installs `pythia/requirements.txt`, runs the six configurations with `/usr/bin/time`,
and writes `timings.txt` and `pip_freeze.txt` here. Outputs go to `induction/runs/patch-dense-pilot/<tag>/`.

## Expected outputs

`timings.txt`; `induction/runs/patch-dense-pilot/<tag>/step{N}/` (`p5_<cell>.npz` or `p6.npz`, `info.json`,
`DONE`); `identity.json` from `identity.py` on the coordinator.

## Controls

These are the identity checks, computed by `identity.py` on the coordinator:
- **P5:** p5_dense against `patch70m-main` step 1000, both primary cells, all 8192 families. Groups HV and HK at
  layers 2–5 (all 9 columns), KEY at layers 1–5 and KZS at layers 0–2 must agree within max |diff| ≤ 1e-4 logits
  (same operations and batches, so 0 is expected). Unlisted layers must be NaN, and unlisted groups absent.
- **P5 stride:** p5_dense_s2 equals p5_dense on the families it holds (`fam_idx` = 0, 2, 4, …), within the same
  tolerance. This only holds if batch composition does not change the values; the model has no cross-family
  operations, so it should.
- **P5 head selection:** p5_sel equals p5_dense on families 0–2047 for the shared groups, and its HQ equals
  `patch70m-main`'s HQ on those families.
- **P6:** p6_nolight against `patch70m-main`'s p6 step 1000 for every key except the dist cells' `patch`. The
  moments, decoder and readouts must agree within max |diff| ≤ 1e-5 relative to each array's scale.
- **Replica loading:** rep_p5 and rep_p6 finish and record the replica path and weight hash in `info.json`. Their
  values are not inspected beyond being finite, and step 0 is uninformative for the scientific questions.

## Success and failure criteria

Succeeds if all identity checks pass and every configuration finishes. The timings then set `patch-dense`'s
checkpoint sets. If an identity check fails, the spec or stride code is wrong: fix it, and repeat the pilot's
failing part before `patch-dense` is approved.

## Time and cost

About 40 minutes on one H100 (2 × 6 + 2 × 3 + 3 + 3 + 6 + 3 minutes, plus setup). Cap 1.5 h, budget $10.

## If something fails

A configuration that crashes is fixed and rerun in the same pod. The pod is finished as soon as the outputs are
collected.

## Fixed rules

The tolerances above. Nothing from a replica checkpoint other than step 0 is run.

## Questions asked before launch

None.

## Review

Author check only: this pilot makes no scientific reading, and its pass/fail rules are identities with
fixed tolerances. The `patch-dense` definition is reviewed independently before approval.

## Amendments

None.

## Outcome

Supported: all identity checks pass exactly ([identity.json](identity.json)).

- **Reduced P5 vs `patch70m-main` (step 1000, both cells, 8192 families):** HV and HK at layers 2–5, KEY at 1–5,
  KZS at 0–2 and m0 all agree with difference 0.0. Unlisted layers are NaN and unlisted groups absent.
- **Subsets:** the stride-2 and select-only runs equal the full run on their families (0.0), and HQ on `select`
  equals `patch70m-main`'s (0.0).
- **P6 without light patches:** every key equals `patch70m-main` at step 1000 (max relative difference 0).
- **Replica `main` step 0** (the released step-0 weights) reproduces `patch70m-main`'s step-0 P5 and P6 bit for
  bit, NaN pattern included; the NaNs are structural, at unused lags and seen tokens. Its P5 clean margin equals
  `meas`'s margin exactly (dense_curves check), and the reducer and `dense_order` run on these outputs.

Timings on one H100, both primary cells:

| configuration | time |
|---|---|
| reduced P5, 8192 families | 761 s |
| reduced P5, stride 2 | 383 s |
| `dense_sel` on `select` | 292 s |
| P6 without light patches | 57 s (195 s with them in `patch70m-main`) |
| replica P5, stride 2 | 386 s |
| replica P6 | 57 s |

Replica checkpoints load from the global volume at the same speed as the released ones. Reading `meas` takes about
0.6 s per checkpoint. Raw outputs: `induction/runs/patch-dense-pilot/`.

Cost: about 40 min on one H100.
