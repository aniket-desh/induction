# Pilot: natural-text induction events on Pythia-70M

The Track N pipeline runs end to end on one H100 and every check passes, so the full 154-checkpoint run was defined
from it (`../natural-pythia70m/`). No scientific claim rests on this pilot. One observation from it shaped that
definition: the three groups' participation ratios already differ at step 0 (table below), so the full run tests the
*change* of the paired difference across the behavioural onset, not the raw difference.

## What ran and how long it took

| Step | Time on one H100 | Notes |
|---|---|---|
| install, download (2 × 338 MB + tokenizer) | < 1 min | dataset commit `3be9033…`, tokenizer from `pythia-70m@step143000` |
| mining, context 96 | 30 s | 19104 documents scanned, 16384 kept; 1888 (11.5%) identical-target controls from another document |
| mining, context 512 | 71 s | 20348 scanned (11829 shorter than 513 tokens), 8191 kept (1 dropped: no identical-target site in 100 000 pool documents); 1777 (21.7%) controls from another document |
| mining checks | ~3 min | 0 class mismatches over 153737 (context 96) and 261821 (context 512) sites in the first 300 documents; every sampled manifest row re-derived ([check_L96.log](check_L96.log), [check_L512.log](check_L512.log)) |
| checkpoints 0, 1000, 143000 | 40–48 s each | both manifests, 8 sites, jackknife spectra, saved activations |

Hook checks ([run.log](run.log)) were exact (max difference 0.0) at all three steps: HF `output_hidden_states`
returns 7 entries, `[emb, resid_post_0..4, ln_final]`; its last entry equals the final LayerNorm output and differs
from the last block's output (by 1.7, 2.9 and 69 in max absolute value at steps 0, 1000, 143000); logits equal the
unembedding of `ln_final`. `revisions.json` lists 154 `step*` branches.

## Decoded examples (context 96)

From [check_L96.log](check_L96.log), the last tokens of each context and the target:

    repeat            ...poorer sleep efficiency  -> ','     (' sleep',' efficiency' -> ',' occurred at offset 215)
    random nonrepeat  ...function assessments were -> ' done'
    identical target  ...epilepsy and sleep were recorded -> ','

37.5% of identical-target controls at context 96 (21.6% at 512) end with the event's own final bigram, which
usually makes them the first occurrence of the trigram the event repeats; 50.5% share the event's final token,
against 1.1% for random non-repeats. 9.7% of events are token runs (a = b or b = c).

## Three-checkpoint numbers (context 96, n = 16384 documents)

| | step 0 | step 1000 | step 143000 |
|---|---|---|---|
| accuracy: repeat / random / identical target | 0.000 / 0.000 / 0.000 | 0.906 / 0.309 / 0.463 | 0.938 / 0.400 / 0.577 |
| PR at `ln_final`: repeat / random / identical target | 56.2 / 95.7 / 73.3 | 70.3 / 73.4 / 72.8 | 58.3 / 82.7 / 66.1 |
| relative PR, repeat − identical target (jackknife 95%) | −23% (−25, −20) | −3.5% (−5.0, −2.0) | −12% (−15, −8) |

At step 0 the network is untrained, so the −23% is a property of the inputs: repeated-trigram contexts are more
repetitive text. At `resid_post_5` (before the final norm) PR falls to about 3 by step 143000, because a few
residual directions with very large activations dominate the covariance there; `ln_final` does not show this.
Jackknife intervals of PR at `ln_final` late in training are wide (relative PR, repeat − random non-repeat, at step
143000: −29%, interval −58% to −0.5%),
which suggests a few documents dominate the covariance there; the full run reports it as measured.

## Problems found and fixed

- The worker's Python is externally managed (PEP 668) and `$EXP_DIR` is relative: commands now use
  `pip install --break-system-packages` and an absolute experiment path (amendment in the definition).
- transformers 5.25 has no `embed_out` attribute on `GPTNeoXForCausalLM`: the runner uses `get_output_embeddings()`.

Cost: about 20 minutes of one H100 at $4.39/h, roughly $1.5.
