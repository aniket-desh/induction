---
name: natural-pythia70m
title: Natural-text replication: repeated-trigram events vs matched non-repeat controls, Pythia-70M, all 154 checkpoints
status: done
gpu: NVIDIA H100 80GB HBM3,NVIDIA H200,NVIDIA A100-SXM4-80GB
count: 1
min_gpu_gb:
hours: 5
budget_usd: 30
disk_gb: 150
data:
secrets:
approved_utc: 2026-12-01T23:53:13Z
result: inconclusive
finished_utc: 2026-12-02T02:40:31Z
writeup: induction/experiments/natural-pythia70m/README.md
---

# Natural-text replication: repeated-trigram events vs matched non-repeat controls, Pythia-70M, all 154 checkpoints

## Question

On held-out Pile text, while Pythia-70M's next-token accuracy on repeated-trigram (induction) positions rises
sharply during training, does the effective dimensionality of the activations at those positions differ from
matched non-repeat positions? This replicates the collaborator's plot
(`induction/motivation/3_pythia70m_rank_vs_induction.png`: 768 positions per group from the same 768 documents,
96 tokens of context, 8 checkpoints, no intervals), which reported that accuracy on repeated trigrams jumps
between steps 512 and 1000 while the participation-ratio curves of the three groups stay together. This run adds
matched controls with a fixed definition, all 154 checkpoints, 21× more documents at context 96, a second
context length (512), every residual-stream site, and document-clustered intervals, so that "the curves stay
together" can be replaced by a range of differences compatible with the data. It is brief §2's natural-text
replication and is kept separate from the synthetic intervention (Track P).

## Hypothesis

From the collaborator's plot: the behavioural difference (accuracy, log-probability) between repeated-trigram
and non-repeat positions emerges in the 512–1000 checkpoint interval; the paired relative PR difference at the
last-layer site stays small across that interval. Either outcome of the spectral comparison is informative; a
clear spectral difference that appears with the behavioural onset would count against the collaborator's reading.

## Method

Code: `induction/natural/` (definitions are in each file's docstring; all of it ran in the pilot
`natural-pilot`).

**Data.** `val.jsonl.zst` then `test.jsonl.zst` of `monology/pile-uncopyrighted` (the Pile's held-out splits with
the Books3, BookCorpus2, OpenSubtitles, YTSubtitles and OWT2 subsets removed), dataset commit and file SHA-256 in
the manifest JSON; tokenizer of `EleutherAI/pythia-70m` (step143000). Documents in file order, truncated to their
first 1024 tokens (context 96) or 2048 tokens (context 512).

**Groups** (`mine.py`). A site is a target index i in a document t; the model reads `<|endoftext|>` followed by
the L tokens t[i−L:i] and predicts t[i] at its last position. With (a, b) = (t[i−2], t[i−1]) and
O(i) = {j : i−L ≤ j ≤ i−3, (t[j], t[j+1]) = (a, b)}:
- *repeated trigram*: O(i) contains some j ≤ i−4 (a complete earlier trigram in the context, not overlapping the
  final bigram) and every j in O(i) has t[j+2] = t[i] (unambiguous continuation);
- *random non-repeat*: O(i) empty, chosen uniformly in the same document;
- *non-repeat with identical target*: O(i) empty and t[i] equal to the event's target c, uniformly from the same
  document when one exists, otherwise from a later "pool" document (each used once, flagged
  `ident_other_doc`); events with no such site in 100 000 pool documents are dropped and counted.
One uniformly random event per document. All three groups sit at the same model position (index L) with the same
context length; they come from different offsets in the same document.
- *first occurrence* (secondary control, added after review): the site f = j0 + 2 of the earliest earlier
  occurrence j0 of the event's trigram in the same document, kept when f ≥ L and f is itself a non-repeat site. It
  has the event's final bigram and target but no earlier copy in its context, so repeat − first occurrence
  separates in-context copying from how predictable c is from (a, b), which the identical-target control does not
  match. It uses no random draw and is stored in separate manifest arrays, so the three primary groups and their
  hash are unchanged. Available for a subset of documents (counted in the mining statistics).

**Sizes.** Context 96: the first 16384 qualifying documents (19104 scanned; 1888 identical-target controls, 11.5%,
from another document). Context 512: the first 8192 qualifying documents (20348 scanned), of which one was dropped
for lack of an identical-target site in 100 000 pool documents, so N = 8191 (1777 controls, 21.7%, from another
document). These are the pilot's manifests, re-mined here deterministically; the manifest hashes must equal the
pilot's (`576040be…` and `129b9e00…`, in `natural-pilot/L96.json` and `L512.json`).

**Model and sites** (`run_ckpts.py`). `EleutherAI/pythia-70m` (non-deduplicated), all 154 `step*` branches, exact
commit per branch in `revisions.json`; float32, TF32 off. Activations at the last position, by forward hooks:
`emb` (embed_in output), `resid_post_l` for l = 0..5 (block outputs, before the final LayerNorm) and `ln_final`
(final LayerNorm output = HF `hidden_states[-1]`). `ln_final` is the site matching Li et al. §2 ("the final token
at the last layer"; the paper does not say whether this is before or after the final norm, and the usual HF
route, `hidden_states[-1]`, is after it in GPT-NeoX); `resid_post_5` is the same state before the norm and is
reported beside it.

**Behaviour.** Per position: target log-probability, rank among all 50304 output logits, top-1 correctness,
predictive entropy.

**Spectra** (`spectra.py`). Per checkpoint, site and group, covariance across documents (float64, population
normalisation): participation ratio, entropy effective rank (RankMe), total variance, top-1/5/10 eigenvalue
fractions; full-sample estimate with a delete-one-block jackknife over 32 fixed blocks of documents (an
identical-target control from another document belongs to its event's block). Paired contrasts repeat −
random non-repeat and repeat − identical target, absolute and relative ((repeat − x)/x), computed per jackknife
replicate. PR against sample count (N/8, N/4, N/2, N; plug-in and unbiased trace-moment estimate) at steps 0, 512,
1000 and 143000. For the first-occurrence control: its behaviour, and the spectra of all four groups restricted to
the documents where it exists. Sensitivity subsets, fixed before the run and reported as secondary: (i) only documents whose
identical-target control is from the same document (spectra and behaviour), (ii) events that are not token runs
(a ≠ b and b ≠ c in the trigram; behaviour only).

**Inference** (`analyze.py`). Accuracy and log-probability by group and their paired differences: document
bootstrap, 10 000 resamples shared across checkpoints, percentile 95% intervals. PLAN.md P2's onset rule (onset
interval at 0.1·x_max, half-rise at 0.5·x_max) applied to accuracy, to log-probability gain from step 0, and to the
paired differences. Spectra as P3 requires: the interval at every checkpoint, the largest |relative difference|
over training (a maximum over 154 checkpoints), and the change of the relative difference across the behavioural
windows with its jackknife interval. The primary window is the half-rise interval of the primary behavioural
series; onset and onset-start-to-half-rise-end are secondary. Each window's change D is also computed over the two
adjacent windows with the same number of checkpoint gaps, and as an excess E = D − mean(D over adjacent windows),
a placebo for drift of the contrast that has nothing to do with the behavioural change.

**Figures** (`plot.py`, on the coordinator): `induction/figures/fig_natural_pythia70m.{png,pdf}` (context 96)
and `fig_natural_pythia70m_L512.*`, plus every-site and PR-against-N supplements.

## Inputs

As in Method. Nothing from the global volume: data and checkpoints come from the Hugging Face Hub (~25 GB of
checkpoints at ~166 MB each).

## Commands

One job. The first checkpoint (step 512, alone) is the timing step; the remaining 153 run as four processes
sharing the GPU (resumable: a process skips checkpoints whose file exists).
```bash
set -euo pipefail
E=/workspace/persistence/$EXP_DIR
cd /workspace/persistence/induction/natural
R=/workspace/persistence/induction/runs/natural-pythia70m; mkdir -p $R
pip install -q --break-system-packages -r requirements.txt
pip freeze > $E/pip-freeze.txt
python3 fetch.py --out /root/natdata > $E/fetch.log 2>&1
F="/root/natdata/val.jsonl.zst /root/natdata/test.jsonl.zst"; TOK=/root/natdata/tokenizer.json
python3 mine.py --files $F --tokenizer $TOK --ctx 96 --n_docs 16384 --max_doc_tokens 1024 --out $R/L96 > $E/mine_L96.log 2>&1
python3 mine.py --files $F --tokenizer $TOK --ctx 512 --n_docs 8192 --max_doc_tokens 2048 --out $R/L512 > $E/mine_L512.log 2>&1
cp $R/L96.json $R/L512.json $E/
python3 -c "
import json, sys
for t in ('L96', 'L512'):
    a = json.load(open('$R/' + t + '.json'))['manifest_sha256']; b = json.load(open('../experiments/natural-pilot/' + t + '.json'))['manifest_sha256']
    print(t, a, 'matches pilot' if a == b else 'DIFFERS FROM PILOT ' + b); assert a == b
" | tee $E/manifest_hash.log
python3 check_mine.py --synthetic --manifest $R/L96 --files $F --tokenizer $TOK --n_check 300 --n_show 6 > $E/check_L96.log 2>&1
python3 check_mine.py --manifest $R/L512 --files $F --tokenizer $TOK --n_check 300 --n_show 3 > $E/check_L512.log 2>&1
A="--manifests $R/L96 $R/L512 --out $R/ckpts --save_acts 0,512,1000,2000,143000 --pr_vs_n 0,512,1000,143000 --check_steps 0,512,1000,143000"
( time python3 run_ckpts.py $A --steps 512 ) > $E/timing.log 2>&1
for pass in 1 2 3; do
  for k in 0 1 2 3; do OMP_NUM_THREADS=4 python3 run_ckpts.py $A --proc $k --nprocs 4 >> $E/run_$k.log 2>&1 & done; wait
done
ls $R/ckpts/step*.npz | wc -l | tee $E/n_checkpoints.txt
test "$(ls $R/ckpts/step*.npz | wc -l)" -eq 154
cp $R/ckpts/revisions.json $E/
python3 analyze.py --run_dir $R/ckpts --tags L96 L512 --out $E/summary --n_boot 10000 --manifest_dir $R > $E/analyze.log 2>&1
```
A process that fails (each checkpoint load retries five times with backoff) is restarted by the next pass, which
skips finished checkpoints; the job fails loudly at the `test` if any of the 154 is still missing, rather than
analysing a gappy grid. Figures are made on the coordinator after collection:
`python3 plot.py --summary ../experiments/natural-pythia70m/summary --tag L96 --out ../figures/fig_natural_pythia70m`
(and `--tag L512 --out ../figures/fig_natural_pythia70m_L512`); the summaries are copied to
`induction/results/natural/`.

## Expected outputs

`induction/runs/natural-pythia70m/`: manifests, `ckpts/step*.npz` (154 files, ~10 MB each), float16 activations at
steps 0, 512, 1000, 2000 and 143000 (~3 GB). `$EXP_DIR/`: pip freeze, logs, mining statistics, check logs,
`revisions.json`. `induction/results/natural/summary_L{96,512}.{npz,json}` (committed, a few MB).

## Controls

- Random non-repeat positions from the same documents at the same model position and context length (controls
  document, position, length).
- Non-repeat positions with the identical target token (controls the target's identity and frequency).
- Step 0 as the untrained floor for every contrast; accuracy floor ~1/50304.
- PR against sample count, to show the finite-sample bias that equal group sizes cancel in the paired contrasts.
- First occurrence of the same trigram (same bigram, same target, no earlier copy): controls n-gram
  predictability, on the documents where it exists.
- Adjacent-window placebo for the spectral change.
- Exact checks (pilot and repeated here): brute-force site classification, manifest re-derivation (including
  first-occurrence rows), hook sites against `output_hidden_states` and logits.

## Success and failure criteria

The run succeeds if all 154 checkpoints finish at both context lengths and every check passes. Scientific
readings, decided now, at context 96 and the primary site `ln_final` (all other sites and context 512 reported as
secondary), for the paired relative PR difference repeat − identical target:
- **Behaviour replicates** if the half-rise interval of the accuracy difference repeat − identical target lies
  within steps 256–2000 (its start ≥ 256 and its end ≤ 2000), the region where the collaborator saw the jump.
  Otherwise the replication of the behavioural premise is reported as not met, with the interval found.
The pilot showed that the groups' PRs already differ at step 0 (relative PR, repeat − identical target at
`ln_final`, context 96: −23%, interval −25% to −20%), because repeated-trigram contexts are more repetitive text and
even a random network maps them to lower-dimensional activations. A raw difference after the onset is therefore
not evidence of anything the model learned; the test is the *change* of the relative difference across the
behavioural half-rise interval (t_a, t_b), D = rel(t_b) − rel(t_a), with its jackknife interval. (The onset
interval, at 0.1·x_max, is not primary: a numpy estimate on the pilot manifests by the reviewer gave a trigram
model fit on other documents a repeat − identical-target accuracy gap of ~5 points at context 96, above the ~4.4
point onset threshold, so the 0.1 onset can fire on n-gram learning rather than copying.) With n = 16384 that
interval is a few percent wide, so "excludes 0" alone would flag trivial changes; the readings use a margin of
±5 percentage points of relative PR, fixed now (over training PR moves by more than 100%, and the collaborator's
curves differ by up to ~25% at step 1000):
- **Spectra distinguish the events** if D's 95% interval and the excess E's 95% interval both lie entirely
  outside ±5 points, on the same side.
- **Spectra track the controls** if D's 95% interval lies inside ±5 points.
- **Small detectable change** if D's interval excludes 0 but neither of the above holds; **inconclusive**
  otherwise.
D is also reported across the onset interval and from the onset interval's start to the half-rise interval's end,
and beside it each group's own PR change across the same interval, so the reader can compare the contrast with how
much PR moves anyway. The same readings are given, as secondary, for repeat − first occurrence.
The same three readings are reported for repeat − random non-repeat and for entropy effective rank, as secondary.

## Time and cost

Measured in the pilot on one H100 (AP-IN-1): install and download under 1 min, mining 30 s (context 96) and 71 s
(context 512), mining checks ~3 min, one checkpoint 40–48 s in one process (both manifests, including 7–10 s of
checkpoint download, the same-document subset spectra and saved activations). 154 checkpoints in one process would
be ~2 h; four processes should take 40–60 min if the GPU and network are not saturated, the analysis with 10 000
resamples a few minutes. The first-occurrence spectra add ~1.7× the eigendecomposition work the pilot timed, so expect ~1–2 h, ~$5–9 at
$3–4.4/h. Cap 5 h, budget $30 (H200 at $5.29/h fits).
Memory per process: ~1.2 GB of activations for the context-96 manifest plus the model and covariance batches,
a few GB; four processes on one 80 GB GPU. Threads: four processes × 4 threads within the ~23-core quota.
The step-512 run is the timing step; no rule acts on it automatically (the run is unattended). The cap leaves
room for 154 × 70 s even single-process, and each process works in increasing step order and saves every
checkpoint as it finishes, so a stop at the cap loses only late checkpoints.

## If something fails

- Manifest hash differs from the pilot's: stop and report (Fixed rules).
- A mining check fails: stop and report.
- A checkpoint fails to download (Hub error, rate limit): rerun the loop; it resumes. Results are written one file
  per checkpoint as soon as it finishes, so a stop at the cap loses at most the four checkpoints in progress.
- Out of memory: rerun with `--batch 256` or with two processes.
- Fewer than 154 checkpoints at the cap: the per-checkpoint files are collected and the analysis is run as a short
  job on a new worker (it needs ~0.5 GB of memory, more than the coordinator rule allows), and the write-up reports
  the missing steps. Nothing here waits for the user.

## Fixed rules

- The event and control definitions, sizes, truncation lengths, seeds and jackknife blocks are those of the
  pilot manifests; the manifest hashes must match, otherwise stop and report.
- Primary behavioural series: accuracy difference repeat − identical target. Primary spectral quantity: change of the
  relative PR difference repeat − identical target at `ln_final`, context 96, across the half-rise interval of the
  primary behavioural series, read together with its excess over the adjacent windows. Margin ±5 percentage points.
- Onset rule exactly as PLAN.md P2; jackknife over 32 blocks; bootstrap 10 000 resamples.
- Any analysis chosen after seeing results (subsets such as same-document controls only, excluding token runs,
  per-subset breakdowns) is recorded as an amendment and labelled exploratory in the write-up.

## Questions asked before launch

None needed: the user's brief gives a standing go-ahead for the experiments in it with no compute cap, and
PLAN.md Track N fixes the design.

## Review

experiment-reviewer, 2026-12-02 (findings and changes):
- [P0] The 0.1·x_max onset of repeat − identical-target accuracy can fire on n-gram learning (a trigram model fit
  on other documents gives a ~5-point gap, above the ~4.4-point threshold), so the primary window could measure
  the n-gram stage. Changed: the half-rise interval is the primary window; "behaviour replicates" now requires the
  half-rise interval within steps 256–2000; and the reviewer's optional fourth group, the first occurrence of the
  same trigram, was added as a secondary control (mining and runner changed; three-group manifest hash unchanged,
  checked with a stub tokenizer).
- [P1] No placebo for drift of the contrast (it moves ~20 points over early training for input reasons). Changed:
  D is computed over the adjacent windows and as an excess E; "distinguish" needs both D and E outside the margin.
- [P1] A failed process would leave a gappy grid with the job reporting success. Changed: retries around each
  checkpoint load, three resuming passes, and a hard `test` for 154 files before the analysis.
- [P2] Timing rule not implemented: removed (saving per checkpoint already bounds the loss at the cap).
- [P2] Fallback analysis on the coordinator exceeds the memory rule: fallback now runs on a worker; bootstrap
  replicates stored as float32 in chunks of 250.
- [P2] Progress file overwritten by four processes: it now reports the count of finished checkpoint files.
- Re-check: approved. Two P2s fixed: cap raised from 3 h to 5 h (budget $30) for the added first-occurrence
  spectra; first-occurrence count added to the mining statistics.

## Amendments

- 2026-12-02 00:20 UTC (operational, no change to method or analysis). In pass 1, process 0 of 4 ran out of GPU
  memory at its first checkpoint (the other three hold ~22 GB each with `--batch 512` at context 512). Rather than
  wait for pass 2 to rerun its 39 checkpoints alone, process 0 was started at once as a separate job with
  `--batch 128` and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Batch size does not change any result
  (each sequence is scored independently); the runner skips checkpoints whose file exists.
- 2026-12-02 02:30 UTC (operational, recorded after the run). The separate process-0 job (`run_0b.log`) and process 1
  of pass 1 (`run_1.log`) also ran out of GPU memory partway through. Passes 2 and 3 of the main job resumed their
  missing checkpoints as designed; all 154 files existed before the `test` and the analysis. No other change.

- 2026-12-02 (analysis after seeing results, exploratory). The time course of the paired contrasts after the
  half-rise window, in particular repeat − first occurrence from step 1000 to 20000 and repeat − identical target from
  1000 to 2000, is described in the write-up as an observation found after looking at the figures. It is not a
  pre-registered reading; the [1000, 2000] window entered the plan only as a placebo for D.

## Outcome

Ran 2026-12-01 23:54 to 2026-12-02 02:24 UTC on one H100 ($11.46, 2 h 37 min of pod time); 154 checkpoints, all checks exact. Behaviour
replicates (half-rise [512, 1000]). Primary reading: **small detectable change**, D = +4.6 [+3.6, +5.6] points,
E = +13.6 [+12.4, +14.9]. Secondary readings: context 512 tracks the controls (+1.1 [−0.3, +2.4]); repeat − first
occurrence distinguishes (+6.9 [+6.0, +7.8]). Write-up: [README.md](README.md).
