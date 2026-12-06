---
name: natural-replicate
title: Post-jump divergence of repeated-trigram activations: pre-registered test on Pythia seeds 1-3, 70m-deduped and 160m
status: done
gpu: NVIDIA H100 80GB HBM3,NVIDIA H200,NVIDIA A100-SXM4-80GB
count: 3
min_gpu_gb:
hours: 5
budget_usd: 90
disk_gb: 200
data:
secrets:
approved_utc: 2026-12-02T02:54:48Z
result: supported
finished_utc: 2026-12-02T05:55:35Z
writeup: induction/experiments/natural-replicate/README.md
---

# Post-jump divergence of repeated-trigram activations: pre-registered test on Pythia seeds 1-3, 70m-deduped and 160m

## Question

In `natural-pythia70m`, after Pythia-70M's accuracy on repeated trigrams had jumped (steps 512 → 1000), the
final-layer activations at those positions became lower-dimensional than at the first occurrence of the same
trigram. The relative PR difference was +0.6% at step 0 and +1.1% at step 512, and −14% at step 10000. That run
reported this as an observation found after looking at the figures. Does the same pattern hold in training runs
that haven't been looked at: three other seeds of the same model, the model trained on the deduplicated Pile, and the
next size up? The pattern tested has four parts. There is no change from step 0 to the start of the jump. There is no
drop in PR across the jump. The value is lower late in training. And that late drop goes beyond what a placebo pair
with no in-context copy shows over the same steps. The test doesn't tie the late drop to the jump's timing more
closely than that. On pythia-70m the late value is about the same wherever the window is placed between steps 1000
and 140000, and any model whose jump falls between the released steps 512 and 1000 gets the same window.
A second, smaller question comes from the coordinator's review: how much of the difference between my PR curves and
the collaborator's (768 documents) is due to sample size.

## Hypothesis

Fixed from the pythia-70m numbers only (`natural-pythia70m`, context 96, `ln_final`, n = 10201 documents with a
first occurrence; computed by `replicate.py` on that run's checkpoints):

- the relative PR difference repeat − first occurrence barely moves from step 0 to the start of the model's
  behavioural half-rise interval: A = +0.5 points, 95% interval [+0.0, +1.0];
- across the half-rise interval it rises rather than falls: J = rel(t_b) − rel(t_a) = +6.9 [+6.0, +7.8];
- averaged over the late window [5·t_b, 20·t_b] (t_b = end of the half-rise interval; steps 5000–20000 for
  pythia-70m), it lies well below its step-0 value: L = −15.1 points [−16.1, −14.1];
- the late drop goes beyond that of the placebo pair identical target − first occurrence (same documents, no earlier
  copy on either side). Both are measured from t_a, because PR collapses to about 16 and recovers between steps 0
  and 512, which makes step 0 an unstable baseline for the placebo. The difference-in-differences is
  P = −15.4 [−16.7, −14.1], and the placebo alone moves −0.2 [−1.4, +1.0];
- the entropy effective rank shows the same pattern, except that it already falls across the jump:
  A = −0.1 [−0.4, +0.1], J = −4.4 [−4.8, −4.1], L = −12.2 [−12.7, −11.8], P = −12.9 [−13.5, −12.3].

The prediction is that each of the five other runs shows the same pattern, at its own half-rise interval.

## Method

Code: `induction/natural/` (`run_ckpts.py`, `analyze.py`, `replicate.py`, `plot_replicate.py`, `subsample_pr.py`);
`replicate.py`'s docstring has the exact definitions.

**Models.** `EleutherAI/pythia-70m-seed1`, `-seed2`, `-seed3`, `EleutherAI/pythia-70m-deduped` and
`EleutherAI/pythia-160m`.
- The seed runs belong to the PolyPythias suite (van der Wal et al., ICLR 2025). Per their model card, they differ
  from the original pythia-70m (seed 1234) in the random seed, which sets both the weight initialisation and the
  data order (a separate pre-shuffled order per seed). Model and training configuration are otherwise the same,
  with 300B tokens of the Pile.
- `pythia-70m-deduped` has the original architecture and seed but trains on the deduplicated Pile (about 1.5 epochs
  to reach the same token count).
- `pythia-160m` has 12 layers and width 768, with the original data and seed.
- All use the same tokenizer as pythia-70m, so the manifests' token ids are valid for every model.
- The job lists each model's `step*` branches (`revisions.json` per model), and steps without a branch are logged
  and skipped.

**Data and groups.** These are exactly the `natural-pythia70m` manifests, re-mined on the worker, with hashes checked
against the pilot's (`576040be…` at context 96, `129b9e00…` at context 512).

**Checkpoints.** Every released step up to 20000 (step 0, 1, 2, 4, …, 512, then 1000 to 20000 every 1000: 31
steps), then every 10000th to 140000, and 143000: 44 per model.

**Sites and statistics.** These are as in `natural-pythia70m`: every hook site (emb, resid_post_l for every block,
ln_final), with behaviour, PR, entropy effective rank and the other statistics. There are 32-block jackknife
intervals, the same-document subset, and the first-occurrence control with spectra of all four groups.
`analyze.py` runs per model with 10 000 bootstrap resamples, which gives each model's half-rise interval (PLAN.md P2
rule at 0.5·x_max on the accuracy difference repeat − identical target).

**Sample-size row.** pythia-70m is also run at steps 0, 1000 and 4000, saving activations, so that the PR at
`ln_final` can be recomputed on the coordinator (`subsample_pr.py`, numpy, memory-mapped) on 100 random subsets of
768 documents, for the comparison table in the `natural-pythia70m` write-up. Steps 0 and 1000 are already computed
from that run's saved activations. The rerun also checks reproducibility: its full-sample statistics at the three
steps are compared with `natural-pythia70m`'s.

## Inputs

As in Method. Data and checkpoints come from the Hugging Face Hub (about 5 × 44 × 170 MB for the 70m-size models
plus 44 × 375 MB for 160m, about 54 GB in the HF cache).

## Commands

One job on one pod with 4 GPUs. Each model's 44 steps are split across the GPUs (one process per GPU, `--proc k
--nprocs 4`), with models run one after another. Three resuming passes per model.
```bash
set -euo pipefail
E=/workspace/persistence/$EXP_DIR
cd /workspace/persistence/induction/natural
R=/workspace/persistence/induction/runs/natural-replicate; mkdir -p $R $E/summary $E/decisions
pip install -q --break-system-packages -r requirements.txt
pip freeze > $E/pip-freeze.txt
nvidia-smi -L > $E/gpus.txt
python3 fetch.py --out /root/natdata > $E/fetch.log 2>&1
F="/root/natdata/val.jsonl.zst /root/natdata/test.jsonl.zst"; TOK=/root/natdata/tokenizer.json
python3 mine.py --files $F --tokenizer $TOK --ctx 96 --n_docs 16384 --max_doc_tokens 1024 --out $R/L96 > $E/mine_L96.log 2>&1
python3 mine.py --files $F --tokenizer $TOK --ctx 512 --n_docs 8192 --max_doc_tokens 2048 --out $R/L512 > $E/mine_L512.log 2>&1
python3 -c "
import json
for t in ('L96', 'L512'):
    a = json.load(open('$R/' + t + '.json'))['manifest_sha256']; b = json.load(open('../experiments/natural-pilot/' + t + '.json'))['manifest_sha256']
    print(t, a, 'matches pilot' if a == b else 'DIFFERS FROM PILOT ' + b); assert a == b
" | tee $E/manifest_hash.log
GRID=$(python3 -c "print(','.join(map(str, [0] + [2**k for k in range(10)] + list(range(1000, 20001, 1000)) + list(range(30000, 140001, 10000)) + [143000])))")
NG=$(nvidia-smi -L | wc -l)
run_model() {  # name, steps, save_acts
  for pass in 1 2 3; do
    for k in $(seq 0 $((NG - 1))); do
      CUDA_VISIBLE_DEVICES=$k OMP_NUM_THREADS=4 python3 run_ckpts.py --model EleutherAI/$1 --manifests $R/L96 $R/L512 \
        --out $R/$1/ckpts --steps $2 --save_acts "$3" --pr_vs_n "" --check_steps 0,1000 --proc $k --nprocs $NG \
        >> $E/run_$1_$k.log 2>&1 &
    done
    wait
  done
  python3 check_run.py --ckpts $R/$1/ckpts --steps $2 >> $E/checks.log 2>&1 || echo "$1 CHECK FAILED" >> $E/checks.log
}
analyse_model() {  # name; runs in the background while the next model's checkpoints run
  cp $R/$1/ckpts/revisions.json $E/revisions_$1.json
  OMP_NUM_THREADS=4 python3 analyze.py --run_dir $R/$1/ckpts --tags L96 L512 --out $E/summary/$1 --n_boot 10000 \
    --manifest_dir $R > $E/analyze_$1.log 2>&1
  for t in L96 L512; do
    OMP_NUM_THREADS=4 python3 replicate.py --run_dir $R/$1/ckpts --summary $E/summary/$1 --tag $t --out $E/decisions/${1}_$t.json > /dev/null
  done
}
run_model pythia-70m 0,1000,4000 0,1000,4000
for m in pythia-70m-seed1 pythia-70m-seed2 pythia-70m-seed3 pythia-70m-deduped pythia-160m; do
  run_model $m $GRID ""
  analyse_model $m &
done
wait
cat $E/checks.log
if grep -q "CHECK FAILED" $E/checks.log; then exit 1; fi
ls $E/decisions/*.json | wc -l | tee $E/n_decisions.txt
test "$(ls $E/decisions/*.json | wc -l)" -eq 10
```
`check_run.py` checks that every expected checkpoint exists and that the exact hook checks (steps 0 and 1000, every
model) are within tolerance. The job fails at the end if either check failed for any model, after every model's
analysis has run. On the coordinator:
- reproducibility: the pythia-70m rerun's full-sample statistics (every site, group and statistic) at steps 0, 1000
  and 4000 must match `natural-pythia70m`'s per-checkpoint files to a relative difference of 1e-4. If they don't,
  that is reported, and the decision stands only if the differences are below 1e-2 at `ln_final`;
- the figure:
`python3 plot_replicate.py --models pythia-70m=../experiments/natural-pythia70m/summary seed1=../experiments/natural-replicate/summary/pythia-70m-seed1 … --tag L96 --out ../figures/fig_natural_replicate`
(and `--tag L512`). The sample-size row comes from
`python3 subsample_pr.py --acts ../runs/natural-replicate/pythia-70m/ckpts/acts/L96_step00{0000,1000,4000}.npy`.

## Expected outputs

- `induction/runs/natural-replicate/`: manifests, `<model>/ckpts/step*.npz` (44 per model, about 10 MB each, about
  20 MB for 160m), and pythia-70m activations at steps 0, 1000 and 4000 (about 1.8 GB).
- `$EXP_DIR/`: logs, `revisions_<model>.json`, `summary/<model>/summary_L{96,512}.{npz,json}`, and
  `decisions/<model>_L{96,512}.json`.

## Controls

- First occurrence of the same trigram: same final bigram, same target, no earlier copy in context. Its step-0
  difference from the event is near zero (+0.6% PR in pythia-70m), so a later change can't be an input effect.
- Each model's own step 0 as the baseline of every contrast, and its own half-rise interval as the time reference.
  A model that learns induction at a different step is compared at its own steps.
- Identical-target and random non-repeat controls, reported as in `natural-pythia70m`.
- Exact hook checks at steps 0 and 1000 for every model (160m is the first model with 12 layers, so the hook-to-
  `hidden_states` correspondence is checked again).
- Reproducibility of the pythia-70m rerun against `natural-pythia70m` at steps 0, 1000 and 4000.

## Success and failure criteria

The run succeeds if every listed checkpoint finishes for every model and the checks pass.

**Primary test** (context 96, `ln_final`, PR, repeat − first occurrence), per model, with A, J, L and P as defined
in `replicate.py`:
- *replicates*: A's 95% interval lies inside ±3 points; J's interval lies above −3 points (J.lo > −3); and the
  intervals of L and P both lie entirely below −5 points;
- *contradicts*: the interval of L or of P includes 0 or lies above it; or A's interval lies entirely outside ±3
  points; or J's interval lies entirely below −3 points (the divergence starts during the jump);
- *ambiguous*: anything else;
- *not evaluable*: the model's half-rise interval is undefined, 20·t_b exceeds step 143000, or the late window holds
  fewer than 3 checkpoints. A model that is not evaluable counts as not replicating.

The margins were chosen from pythia-70m: ±3 points is about six times its A interval's half-width. −5 points is a
third of its L and P, a level that a change much smaller than pythia-70m's would still pass. pythia-70m itself reads
"replicates" for PR and entropy rank at both context lengths. The late window mixes the 1000-step grid up to 20000
with the 10000-step grid after it, so for t_b ≥ 2000 the mean weights the dense part more; it is used as stated.

**Overall verdict** over the five models, given only when all five have run:
- **replicated** if at least 4 of 5 replicate;
- **failed replication** if at most 2 replicate, or if 2 or more contradict;
- **partial** otherwise (3 replicate and at most 1 contradicts).

**Secondary, decided now and reported with the same rules:** the entropy effective rank at context 96, where J is
reported but is not a condition (it already fell in pythia-70m); and PR and entropy rank at context 512 (pythia-70m
PR: A = +0.3 [−0.4, +0.9], J = +8.1 [+6.9, +9.3], L = −7.6 [−9.6, −5.5], P = −8.4 [−10.9, −5.8], which only just
passes).

## Time and cost

From `natural-pythia70m` (one H100), a 70m checkpoint with both manifests, every site and the first-occurrence
spectra took about 60 s when it had the GPU to itself. 44 checkpoints over 4 GPUs is then about 11 minutes per
70m-size model, or 45 minutes for the four. For 160m, the eigendecompositions are roughly 6 times the work (width
768, 14 sites), and download and forward pass about 2.5 times. That's about 250 s per checkpoint, or about 45
minutes over 4 GPUs. Setup and mining take about 5 minutes, and the analysis a few minutes per model in parallel.
Expect about 1 h 45 min, about $31 at 4 × $4.39/h. The cap is 4 h and the budget $90, enough for 4 × H200 at
$5.29/h for the full cap. Four GPUs are used to save wall time, not money. In `natural-pythia70m`, four processes
sharing one H100 delivered a checkpoint about every 40–55 s, against 57 s for one process alone, so one GPU would
take roughly three times as long for a similar cost. The 160m estimate has no timing step, but 160m runs last, and
the four 70m-size models are analysed as each one finishes.
Memory: one process per GPU, each a few GB of GPU memory, under 2 GB of host memory. Threads: 4 processes × 4 threads.

## If something fails

- Manifest hash differs from the pilot's: stop and report.
- A checkpoint fails to download: the next pass resumes it; the job fails at the count check if any is still missing.
  Then rerun `run_model` for that model as a short job and continue with the analysis.
- A model lacks some grid steps on the Hub: they are skipped and listed in `n_checkpoints.txt`. The decision uses the
  checkpoints that exist; if step 0, t_a or the late window is affected, the model is "not evaluable" as defined above.
- Out of memory: rerun with `--batch 256`.
- At the cap with models missing: finish, and report the complete models' decisions (they are analysed as each
  finishes). The missing ones are run on a new worker before any overall verdict is given.

## Fixed rules

- Manifests, sites, statistics, jackknife blocks and bootstrap settings are those of `natural-pythia70m`.
- The primary test (A, J, L, P and their margins), the late window and the overall verdict are as stated above and
  are not changed after launch.
- Any analysis chosen after seeing these results is recorded as an amendment and labelled exploratory.

## Questions asked before launch

None. The coordinator asked for this test (`induction/coordination/natural-note-001.md`) and the brief gives a
standing go-ahead for its experiments.

## Review

experiment-reviewer, 2026-12-02 (no P0):
- [P1] L alone can pass on drift. The placebo pair identical target − first occurrence also falls 9.7 points below
  its step-0 value at context 96. Changed: added P, a difference-in-differences against that placebo measured from
  t_a, which must also lie below −5 points. pythia-70m gives P = −15.4, with the placebo alone at −0.2.
- [P1] The late window carries little timing information, and nothing constrained the jump itself. Changed: the
  question now says what the rule tests, and the change across the jump, J, is a condition for PR. J isn't a
  condition for entropy rank, because pythia-70m's entropy rank already fell across the jump (−4.4), so a J
  condition would have failed the reference run itself.
- [P2] Changed: the overall verdict waits for all five models; hook checks and file counts are asserted per model
  by `check_run.py`, and the rerun's reproducibility tolerance is stated; analysis threads are set; each model is
  analysed right after its checkpoints, and the job fails only at the end; the budget was raised to $90 so that
  4 × H200 fits the cap; the uneven late-window weighting is stated. The reviewer suggested one GPU would cost a
  quarter as much. Not adopted: four processes on one GPU gave about a 1.4× speedup over one process, so a single
  GPU would cost about the same and take about three times as long.
- Re-check: approved. Its one note was fixed: `check_run.py` now fails if steps 0 or 1000 lack a hook-check record.

## Amendments

- 2026-12-02 02:55 UTC (operational, before launch). The first launch could not place 4 GPUs: the account's limit is
  48 concurrent GPUs and 45 were in use. Changed to `count: 3` and a 5 h cap (3 × $5.29/h × 5 h = $79, within the
  $90 budget). The job takes the GPU count from `nvidia-smi`, so the commands are unchanged, and the expected time
  rises to about 2 h 20 min. Method, analysis and rules are unchanged.

## Outcome

Ran 2026-12-02 02:57 to 05:47 UTC on 3 × A100 (2 h 50 min, about $18.57 of a $90 budget). All 44 steps for every new
model, hook checks exact, manifests matching the pilot, and the pythia-70m rerun reproducing `natural-pythia70m` to a
relative difference of 1.4e-7 in the spectral statistics (tolerance 1e-4). Every model's half-rise interval is
[512, 1000]. All 10 decisions (5 models × 2 contexts) read **replicates** for both PR and entropy rank, so the
overall verdict is **replicated** (5 of 5). At context 96, PR: L runs from −13.7 to −25.4 points and P from −15.7 to −26.0.
Exploratory, after the window: from about step 50000 the divergence weakens in all 70m-size runs, and at context 512
their point estimates turn positive. pythia-160m keeps it through 143000. Step-4000 768-document subsample PR:
84 ± 3 / 108 ± 3 / 104 ± 3. Write-up: [README.md](README.md).
