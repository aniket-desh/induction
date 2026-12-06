# Plan

The contract is [BRIEF.md](BRIEF.md). This file turns it into work packages, fixes the analysis choices that must not be made after seeing results, and says who owns which files. The coordinator (a Fable session in tmux session `induction`) keeps it current; workers read it and propose changes through their status files.

## Ground rules for every worker

1. **The coordinator has 2 CPUs and 8 GB of RAM, shared with other projects' sessions, and it has been OOM-killed before.** Never load a model or import torch on it. Anything that touches a network, activations or more than about 500 MB of data runs on a GPU worker through `orch`. Pure-numpy unit checks and plotting from small summary files are fine, one process at a time, with `OMP_NUM_THREADS=1`.
2. **GPU work goes through `orch`.** Read `/workspace/runpod-research/skills/{experiment,workers,writeup}/SKILL.md` before the first launch and follow them. Each experiment has a definition in `induction/experiments/<name>/EXPERIMENT.md`. The user gave a standing go-ahead for the experiments in the brief with no compute cap, so record that under "Questions asked before launch", run the experiment-reviewer agent (`/workspace/runpod-research/agents/experiment-reviewer.md`) on the definition, fix its P0/P1 findings, then approve and launch without waiting. Give every definition a real time cap and budget anyway, and `orch finish` each pod as soon as its jobs end.
3. **Dependencies.** `worker.setup` in `orch.toml` only checks torch and numpy. Each track keeps its own `requirements.txt` and its experiment commands begin with `pip install -q -r <that file>`; write `pip freeze` into the experiment folder on every run. Don't edit `orch.toml`.
4. **Files.** Each track owns the paths listed for it below and edits nothing else. Large outputs go under `induction/runs/<experiment>/` (git-ignored, returned as data). Small summaries that figures and the report read go under `induction/results/<track>/` and are committed. Commit often, only your own paths (`git add <paths>; git commit <paths>`, never `git add -A`); if git reports a lock, wait and retry.
5. **Reproducibility.** Every result file records the config, the seed, the model name and exact revision (branch name and commit hash from the Hub), and the code commit. Prompt manifests are saved as token IDs. Evaluation examples are generated once and reused at every checkpoint.
6. **Status.** Keep `induction/status/<session>.md` current: what is done, what is running (pod id, job), what you found, and lines starting `NEEDS-COORDINATOR:` for anything you want decided. The coordinator reads these on a timer and can't be reached any other way. Don't wait for an answer unless the plan says a step is gated.
7. **Research standards.** Follow the user's `~/.claude/CLAUDE.md` and the `research-code` skill: smallest transparent implementation, equations visible, one cheap exact check per new measurement (examples are named below). Preserve nulls. An analysis choice made after seeing results is recorded as an amendment in the experiment definition and marked exploratory in the write-up.
8. **Sessions.** Don't start other tmux sessions and don't touch sessions or pods you didn't create. Subagents inside your own session are fine.

## Layout

```
induction/
  BRIEF.md  PLAN.md  HANDOFF.md  README.md (final report)
  motivation/   refs/   coordination/ (worker prompts)   status/
  pythia/       shared library and runners for brief §1–§4        owner: ind-core (ind-patch adds patching/lag modules)
  natural/      natural-text replication, brief §2                owner: ind-natural
  dense/        dense-checkpoint replica of early training (P8)   owner: ind-dense
  rhm/          hybrid Random Hierarchy Model, brief §5           owner: ind-rhm
  experiments/<name>/   orch definitions, run scripts, per-experiment write-ups
  runs/         large outputs (git-ignored)
  results/<track>/   small committed summaries
  figures/
```

## Track P: Pythia (brief §1–§4)

### P0. Model access

Pythia checkpoints are Hub branches `step0, step1, step2, 4, …, 512, step1000, step2000, …, step143000` (154 per model, confirmed for 70m, 70m-deduped, 160m, 410m, 1b and 70m-seed1 on 2026-12-01). Spacing is a factor of 2 up to 512 and 1000 steps afterwards, so an event between steps 512 and 1000, where the motivating plot puts the rise in induction accuracy, can't be resolved more finely than that interval. The report must say so wherever it applies.

Use one loader for everything. TransformerLens without weight processing (`from_pretrained_no_processing`, `checkpoint_value=step`) is the suggested route because §3 needs per-head `z`, `v` and attention-pattern hooks; a hand-written hook layer over HF `GPTNeoXForCausalLM` is acceptable. Either way:

- **Exact check:** logits from the loader match plain HF logits for the same revision to within float tolerance, at steps 0, 1000 and 143000, on 16 prompts.
- **Hook sites, fixed here:** `resid_pre_0` (token embedding; Pythia has rotary positions and no learned position embedding), `resid_post_l` for every block l (the residual stream after block l, before the final LayerNorm), and `ln_final` (after the final LayerNorm, the input to the unembedding). Note that HF `output_hidden_states` returns the last entry after the final LayerNorm, not `resid_post_{L-1}`; don't mix the two. The report states the site for every spectral number.
- Prepend `<|endoftext|>` (id 0) as the first token of every prompt.

### P1. Prompt families (brief §1)

A family is one draw of five distinct tokens A, B, C, D, E plus filler and positions, rendered as six prompts of identical length:

```
match-S     [bos] f … D E … f … A S … f … A        S in {B, C}
control-S   [bos] f … A E … f … D S … f … A
norepeat-S  [bos] f … G E … f … D S … f … A        G: a sixth token, so the query A is new in context
```

The final A is the query (prediction site), S's position is the source, the earlier pair is the decoy slot. Match and control swap the two keys, so their token histograms are identical for a given S.

**Why norepeat exists.** In a control prompt the query A still has an earlier occurrence, followed by E, so a model with induction predicts E there: the control is itself an induction example with a different source. That is right for the behavioural endpoint, which only reads the B/C margin, but it means a match-versus-control comparison of activation spectra compares two induction events. Norepeat is the prompt with no earlier occurrence of the query token. Spectra are reported for all three conditions, the match − control difference the brief asks for and match − norepeat beside it. Norepeat also gives the recency/unigram control for behaviour: Δnorepeat is how much an in-context B or C moves the margin when nothing matches the query.

Factors:

- **Filler:** `random` (tokens drawn without replacement from the pool, none of A–G) and `natural` (a contiguous window of held-out Pile text containing none of A–G, with the five special tokens inserted so the text around them stays contiguous).
- **Slot order:** `decoy-first` (decoy pair before the source pair, as drawn above) and `source-first` (source pair early, decoy pair between source and query).
- **Distance sweep at fixed position:** query index 128, source–query distance d ∈ {2, 4, 8, 16, 32, 64, 120}.
- **Position sweep at fixed distance:** d = 16, query index ∈ {32, 64, 128, 256, 512}.
- **Token pool:** token IDs in a middle band of unigram frequency measured on held-out Pile text (exclude special tokens and tokens that almost never occur; record the band and pool size). A–G are drawn uniformly from the pool, so B and C are exchangeable. Δ is invariant to swapping the B and C labels, and a unigram preference for one of them cancels in Δ; report I split by which of B/C is more frequent as a check.
- **Primary cells, fixed now:** d = 32, query index 128, decoy-first, one cell per filler type, with random filler the primary and natural filler the replication. 8192 families each for d_model ≤ 1024, 16384 above. Every other cell has 1024 families.
- **Splits, fixed now:** each cell's families are divided by family index into `select` (first 25%) and `eval` (the rest). Anything chosen by looking at data (a layer, a head, a decoder hyperparameter) is chosen on `select` and reported on `eval`.
- Held-out text: the validation and test files of `monology/pile-uncopyrighted` (the Pile's own held-out splits minus the copyright-removed subsets). Record file hashes and say in the report how this differs from the full Pile.

### P2. Behaviour (brief §1)

At the query, m(x) = logit_C(x) − logit_B(x). Per family and checkpoint:

    Δmatch = m(match-C) − m(match-B),  Δcontrol = m(control-C) − m(control-B),  Δnorepeat likewise,
    I = Δmatch − Δcontrol   (primary endpoint; evidence of key-dependent copying, not of a specific circuit).

Also save, per prompt: the logits and log-probabilities of B, C and E, the rank of S, and the top-1 token. Copy accuracy is reported two ways for each condition: top-1 over the vocabulary equals S, and the two-way version sign(m) agrees with S (chance 0.5).

Inference: paired bootstrap over families (10 000 resamples) for means and differences. **Onset rule, fixed now and applied identically to every measurement in the report:** with x_max the largest checkpoint mean over training, the onset interval is (last checkpoint at which the 95% interval includes 0 or the mean is below 0.1·x_max, first later checkpoint at which the mean is at least 0.1·x_max with an interval excluding 0), and the half-rise interval is the same with 0.5·x_max. Both are reported as checkpoint intervals, never as single steps.

- **Exact checks:** a hand-built family whose six prompts are printed as decoded text and verified position by position (same length, same histogram for match and control, filler free of A–G); swapping the B and C labels leaves Δ unchanged to float precision; at step 0 the mean of I is within its interval of 0.

### P3. Marginal spectra on the same examples (brief §2)

For each checkpoint, site and condition (match, control, norepeat; the B and C prompts pooled, equal counts), from activations at the query centred over examples: participation ratio (Σλ)²/Σλ², entropy effective rank exp(−Σ p ln p), total variance Σλ, and the top-1, top-5 and top-10 eigenvalue fractions. Use float64 for the covariance.

Uncertainty: delete-one-block jackknife over 32 blocks of families (a bootstrap duplicates rows and biases a covariance spectrum; the jackknife doesn't). Report each condition's value, match − control and match − norepeat, with intervals, as raw and relative differences. Also report PR against sample count (N/8, N/4, N/2, N) at three checkpoints so the reader sees the finite-sample bias; `/workspace/participation-ratios/prt/spectra.py` has the user's own PR code and an unbiased tr C, tr C² estimator worth reusing.

**Panel C site, fixed 2026-12-02 after the three-checkpoint pilot and before the full curves:** `ln_final` is primary, with `resid_post_3` beside it. At late checkpoints the pre-norm residual has PR of 2–4 at several sites because a few very large directions dominate it, so the top-eigenvalue fractions are reported next to PR.

**Raw activations are not kept** beyond a small audit sample (first 256 families of each primary cell); later analyses recompute them on a GPU from the manifests.

"Flat" is never asserted bare. The report gives, for the relative difference (PR_match − PR_x)/PR_x: its interval at every checkpoint, the largest absolute value over training, and the change across the behavioural onset interval (difference in differences) with its interval.

- **Exact check:** PR and entropy rank of a synthetic sample with a known spectrum (for example k equal eigenvalues gives both equal to k in the large-sample limit, and the estimate approaches it as N grows).

### P4. Light patching at every checkpoint (for the first figure and the heatmap)

On the primary cells, `eval` split, both directions averaged with signs so positive means "moved toward the donor's source token" (recipient match-B with donor match-C, and the reverse), and the same for control and norepeat pairs:

- **Source residual patch** at `resid_pre_l` for each l, at the source position. At l = 0 this equals Δ of that condition by construction, which is the identity check.
- **Query residual patch** at each l (positive control: late layers transfer the answer by construction).
- **Source→query edge patch per layer:** for all heads of layer l, at the query position only, replace the value vector read from the source position with the donor's, keeping the recipient's attention pattern. This is the pathway-specific measure: it changes only what the query reads directly from the source at that layer.

**Panel D, fixed now:** the source→query edge patch at the layer ℓ* that maximises (match effect − control effect) at the last checkpoint on the `select` split, plotted on `eval` for match against control. Control is the lag-matched distractor: the same position, the same lag and the same token swap, after a key that doesn't match the query. The layer-by-checkpoint heatmaps show all three patches for match, control and their difference.

### P5. Full patching at selected checkpoints (brief §3)

Checkpoints fixed now: steps 0, 128, 256, 512, 1000, 2000, 3000, 4000, 8000, 16000, 64000, 143000. More may be added around the measured onset as a recorded amendment. Contents: residual patches at source, decoy key, decoy successor, a filler position midway between source and query, and the query, across layers; per-head output patches at the query; for candidate heads (chosen on `select`), a source-position value patch and a source→query attention-edge knockout; identity, unrelated-position and shuffled-donor (another family's source token) controls. Raw logit effects everywhere; a recovery fraction only where the clean effect's interval excludes 0 and its mean exceeds 0.5 logits. A claim of localisation needs a source- or pathway-specific patch that affects match more than control; attention weights alone don't count.

### P6. Lag versus source alignment (brief §4)

1. **Ordinary autocorrelation** following Cagnetta & Acevedo Eq. 1 (see [refs/](refs/)): activations centred per position over examples and scaled so E‖φ‖² = 1, c_l(τ) = E[φ_{q−τ}·φ_q] anchored at the query, for every lag, per condition and pooled over the distance sweep (the pooled curve is the "fixed-lag average" in which sources at different lags are mixed with non-sources).
2. **Source-aligned measures** between the source site and the query: (a) the same centred dot product at τ = d, match against control (the lag-matched distractor) and norepeat; (b) the cross-layer version (source at layer l₁, query at layer l₂); (c) a decoder: ridge regression from the query activation to the source token's unembedding vector, fit on `select` families and scored on `eval` families whose tokens don't appear in the fit set, as two-way accuracy between B and C, with the identical decoder fit and scored on control and norepeat. A null in (a) doesn't rule out copying into a different basis, which is what (b) and (c) test.
3. **The causal effect** from P4.

Compared over checkpoints with the common onset rule, and in distance bands (d ≤ 8, 16–32, ≥ 64).

### P7. Scaling

After the 70M result is reviewed: pythia-70m-deduped, 160m, 160m-deduped, 410m, 410m-deduped, 1b, 1b-deduped with P2–P4 on the primary cells at all 154 checkpoints (a documented subset above 410m if download time forces it), and pythia-70m-seed1…seed9 for seed-to-seed variability of the onset. Deduplicated and non-deduplicated runs are never pooled.

### P8. Dense-checkpoint replica of early training (added by the coordinator, 2026-12-02)

The released checkpoints jump from step 512 to step 1000, and both the motivating plot and the pilot (mean |Δmatch| 0.01 logits at step 0, 12–14 at step 1000, 64 families) put the rise of induction inside that gap. No released checkpoint can order two changes that both happen there. Pythia's exact training data and order are public (`EleutherAI/pile-standard-pythia-preshuffled`), as are the training configs and the step-0 weights, so the early part of the run can be repeated with checkpoints every few steps:

- Start from the released `step0` weights of `EleutherAI/pythia-70m`, train with the published recipe on the published data order through at least step 4000, saving checkpoints every 16 steps to step 2048 and every 64 after (plus every released step: 1, 2, 4, …, 512, 1000, 2000, 3000, 4000).
- **Validation, before any use:** at every released step the replica is compared with the released checkpoint on held-out loss and on I, Δmatch, Δcontrol and the P3 statistics of the primary cells. The report states the agreement as numbers; the replica is called a replica, never "Pythia-70M".
- Two further replicas with different initial seeds (same data order) and one with the same initial weights and a different data order, for variability of the onset and of the order of changes.
- The P2–P4 pipeline, unchanged, on every dense checkpoint (primary cells at full family count; other cells where time allows).

Owner: `ind-dense`, folder `induction/dense/`.

## Track N: natural-text replication (brief §2, second half)

Replicates the motivating plot ([motivation/3_pythia70m_rank_vs_induction.png](motivation/3_pythia70m_rank_vs_induction.png)) with matched controls and intervals, separately from the synthetic intervention. From held-out Pile documents and a fixed context length before the prediction site (96 tokens as in the original, and 512 as a second setting):

- **Repeated-trigram events:** the last two context tokens (a, b) occurred earlier in the context followed by c, and the true next token is c.
- **Random non-repeat:** a position in the same document, at the same context length, whose last two tokens don't occur earlier in the context as a bigram.
- **Non-repeat with identical target:** a non-repeat position whose true next token is the same c, from the same document where one exists, otherwise from another document (flagged).

One event and its controls per document, thousands of documents. Per checkpoint (all 154, pythia-70m first): accuracy and log-probability of the target, and the P3 spectral statistics at the P0 hook sites for each group, with document-clustered jackknife or bootstrap intervals and the paired group differences. Document the event definition next to the original's (which isn't fully specified in the post) and every known difference.

## Track R: hybrid Random Hierarchy Model (brief §5)

Separate from Pythia, with known latents. The worker writes `induction/rhm/DESIGN.md` first (generator, exact inference, model, metrics, arms, sizes, decision rules), the coordinator reviews it, and only then is the GPU study defined. Generator and exact-inference code can be written and validated meanwhile. Fixed requirements:

- **Generator.** Balanced binary tree; per dataset a fixed grammar with v symbols and m production rules per symbol. Attribute a ∈ {±1}: a child copies its parent's with probability p, otherwise draws a fair sign. Leaf token = a fixed random bijection of (symbol, attribute). Conditions: plain RHM; attribute-only broadcast (attributes on the tree, symbols with no hierarchy); independent hybrid; coupled hybrid in which P(rule r | symbol, parent attribute a) ∝ exp(κ·a·g(r)) for a fixed, explicitly defined rule statistic g. κ = 0 must reproduce the independent generator exactly.
- **Exact checks.** Bayes-optimal next-token prediction by message passing on the tree, checked against brute-force enumeration on a tiny tree; sampler frequencies against exact probabilities; leaf-sign correlation at tree distance d equal to p^d.
- **Training.** Small causal transformers trained online, several grammar draws and seeds per condition, log-spaced checkpoints, exact population or large fixed evaluation sets reused across checkpoints.
- **Per checkpoint.** Next-token loss split into the symbol part −log Σ_a p(s, a) and the attribute part −log p(a | s), each against its Bayes value; PR and entropy rank; tree-distance-resolved and lag-resolved autocorrelation; held-out linear decoding of the attribute; recovery of the exact posterior over a specified ancestor symbol from the prefix; analogy geometry from held-out symbol-pair attribute offsets, kept separate from decodability.
- **Learning order.** Three separate questions with their own measurements: which latent becomes decodable first, which first improves predictions, and whether access to one speeds up use of the other. The third is an intervention: supply the true attribute of each input token, or the prefix-computable posterior of an ancestor attribute, as an added input feature, against a dimension- and frequency-matched shuffled control, paired on grammar, initialisation and data, and scored on the symbol part of the loss. Check that the supplied feature uses no future tokens. The finished project in [../rhm-intervene/](../rhm-intervene/) did the analogous experiment for a symbol posterior and its code and pre-registration style are the model to follow.

## Sessions and order

| Stage | Session | Work | Gate |
|---|---|---|---|
| 1 | `ind-core` | P0–P4 library, pilot on a pod, pythia-70m at all 154 checkpoints, the four-panel figure | coordinator reviews code, checks and figure before stage 2 |
| 1 | `ind-natural` | Track N on pythia-70m | coordinator review |
| 1 | `ind-rhm` | Track R generator, exact inference, DESIGN.md | coordinator reviews DESIGN.md before the GPU study |
| 1 | `ind-dense` | P8 dense-checkpoint replica of early training | validation against released checkpoints |
| 2 | `ind-patch` | P5, P6 on pythia-70m (started 2026-12-02 00:40 UTC after the pilot review) | after stage-1 core review |
| 2 | `ind-core` | P7 scaling | after stage-1 core review |
| 2 | `ind-rhm` | Track R training study and analysis | after design review |
| 3 | `ind-report` | `induction/README.md`, fact-check | after all tracks |

At most five worker sessions run at once because of the coordinator's memory; the coordinator watches the cgroup's anonymous memory at every check-in.

## Deliverables checklist (brief §6)

- [ ] Figure 1, pythia-70m, shared checkpoint axis: A copy accuracy; B Δmatch, Δcontrol, I; C participation ratio and paired difference; D source→query patch, match against lag-matched distractor
- [ ] Layer-by-checkpoint heatmap of source-patching effects
- [ ] Distance-stratified comparison of lag-aligned and source-aligned measures
- [ ] Natural-text replication figure
- [ ] Larger sizes, deduplicated runs labelled separately
- [ ] Dense-checkpoint replica: validation against released checkpoints, onset order at fine resolution
- [ ] Synthetic hierarchy figure
- [ ] Configs, exact revisions, seeds, prompt manifests, per-family measurements, plotting code, commands
- [ ] Report ending with the five direct answers
