# patch-pilot: P5/P6 pipeline pilot

The pipeline for full patching (P5) and lag versus source alignment (P6) runs end to end on one H100, and all 127
exact checks pass (after correcting one wrong analytic reference and setting a float32 tolerance for an identity
that holds to 5e-7 in float64). It set the size of `patch70m-main`: P6 takes about 195 s per checkpoint, P5 about
49 min per checkpoint at the full family counts.

The pilot used 1024 families of each primary cell, all inside the `select` split of the full run, so its numbers
are for development only; the definition, checks log and timings are in [EXPERIMENT.md](EXPERIMENT.md),
[checks.log](checks.log), [p5.log](p5.log) and [p6.log](p6.log), and its summaries in [summary/](summary/).
Raw outputs: `induction/runs/patch-pilot/`.
