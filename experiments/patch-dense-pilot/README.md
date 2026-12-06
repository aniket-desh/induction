# patch-dense-pilot: reduced P5 spec and replica loading

The reduced P5 spec and the P6 run without light patches reproduce `patch70m-main` exactly, and the dense-replica
checkpoints load through the same code. On the released step-1000 checkpoint, every patch group the reduced spec
computes (per-head value patch and knockout at layers 2–5, key transfer at layers 1–5, per-head output at the source
at layers 0–2) matches `patch70m-main`'s raw values with difference 0.0, as do the stride-2 and select-only family
subsets and every P6 array. Replica `main` at step 0, which has the released step-0 weights, reproduces
`patch70m-main`'s step-0 outputs bit for bit, and its clean margins equal the replica's `meas` margins exactly.

The pilot ran only on released checkpoints and replica step 0, so no dense patching output was seen before
`patch-dense` was defined. Its timings on one H100 set that run's size: reduced P5 takes 761 s per checkpoint for
both primary cells at 8192 families and 383 s at every second family, and P6 without the distance-cell light
patches takes 57 s instead of 195 s.

Definition and identity rules: [EXPERIMENT.md](EXPERIMENT.md); results: [identity.json](identity.json),
[timings.txt](timings.txt). Raw outputs: `induction/runs/patch-dense-pilot/` (not committed).
