# Rebinding a key in context: the old value keeps weight, and how much depends on the model

When a key that was followed by one value for n1 occurrences starts being followed by another, all three models that do the task first predict the old value and then move to the new one. How many new examples that takes differs sharply between models. In GPT-2 the number grows with n1 (about 0.6 to 0.75 of n1), so a long history of the old binding outweighs a few new examples. In Llama-3.1-8B it stops growing: for n1 = 4, 8 and 16 the new value overtakes the old after two to three new examples, because the first contradicting example removes most of the old value's lead. Pythia-160m is in between, and Pythia-70m does not do the task in this format.

This is an exploratory measurement on one prompt format, 300 prompts per condition and one seed. It reports logits only; nothing here identifies a mechanism.

## Task and readout

Each prompt has four distinct tokens, keys A and D and values B and E, in a stream of filler tokens that never repeat:

```
phase 1:  n1 x (A B) and n1 x (D E), in random order
phase 2:  n2 x (A E) and n2 x (D B), in random order      (n2 = 16)
final:    one more key, A or D
```

Two to six filler tokens precede every pair. D mirrors A, so B and E each occur n1 + n2 times and are interleaved in both phases. A preference between them at a key therefore cannot come from how often or how recently each token appeared, only from which key it followed.

Every key occurrence is a readout: the logits at the key predict its value. For a key, *old* is its phase-1 value and *new* its phase-2 value (for A, old = B and new = E). Rows are indexed by a and e, the numbers of earlier old-binding and new-binding examples of that key. The main quantity is LD = logit(new) − logit(old), and the crossover e\*(n1) is the linearly interpolated e at which the mean LD after the switch first becomes positive. Two reference behaviours bracket it: e\* = 1 if the latest binding wins, and e\* = n1 if the model weighs examples like in-context bigram counts.

Design: n1 ∈ {1, 2, 4, 8, 16}, 300 prompts per n1, 68 100 readout rows per model. Each mean is taken within a prompt first and then across the 300 prompts, and ± is one standard error across prompts. Tokens are lowercase word tokens with a leading space (`rebind/data.py`).

## Crossover

| model | n1 = 1 | n1 = 2 | n1 = 4 | n1 = 8 | n1 = 16 |
|---|---|---|---|---|---|
| GPT-2 (124M) | 0.67 | 1.15 | 2.89 | 5.99 | 10.71 |
| Pythia-160m | 0.99 | 1.52 | 2.15 | 3.19 | 8.61 |
| Llama-3.1-8B | 0.88 | 1.78 | 2.62 | 2.09 | 2.02 |
| Pythia-70m (does not do the task) | 1.00 | 1.85 | 2.67 | 7.39 | 8.12 |

The crossover has no error bar: it is read off the curve of mean LD, whose standard errors are 0.05 to 0.2 logits.

![GPT-2](gpt2/fig_switch.png)

![Llama-3.1-8B](llama-3.1-8b/fig_switch.png)

## What happens at the switch

The table follows the n1 = 16 prompts: the state just before the first new example (e = 0), after one, after eight, and at the final key (e = 16).

| model | p(old) at e = 0 | LD at e = 0 | LD at e = 1 | LD at e = 8 | LD at e = 16 | p(new), p(old) at e = 16 |
|---|---|---|---|---|---|---|
| GPT-2 | 0.58 | −10.35 ± 0.12 | −8.45 ± 0.12 | −1.87 ± 0.10 | 2.96 ± 0.17 | 0.29, 0.05 |
| Pythia-160m | 0.33 | −9.57 ± 0.11 | −6.55 ± 0.13 | −0.42 ± 0.13 | 4.12 ± 0.19 | 0.16, 0.01 |
| Llama-3.1-8B | 0.93 | −13.18 ± 0.13 | −1.70 ± 0.07 | 1.99 ± 0.07 | 3.05 ± 0.13 | 0.82, 0.13 |

- **GPT-2 moves a little with each new example.** One contradicting example changes LD by 1.9 logits out of 10.35, and the old value is still ahead after eight. The old value is the top-1 token at 99.5% of keys at e = 0 and still at 17% of final keys.
- **Llama-3.1-8B makes one large correction and then moves slowly.** The first contradicting example changes LD by 10.2, 11.2 and 11.5 logits for n1 = 4, 8 and 16, and leaves it at about the same place whatever n1 is (−1.46, −1.51 and −1.70). After that the new value gains 4.75 logits over the next 15 examples for n1 = 16, and the old value keeps 13% of the probability at the final key. So Llama abandons the old binding quickly but does not forget it.
- **Phase 1 differs too.** In Llama the log-probability of the value that belongs to the other key falls through phase 1, from −10.1 after one example to −14.6 after 15, while in GPT-2 it stays near −10 to −11. At the switch for n1 = 16 the old value's log-probability is −0.08 and the new value's is −13.26, so most of Llama's 13-logit lead there is this low starting point of the new value.

![GPT-2 trajectories](gpt2/fig_trajectory.png)

![Llama-3.1-8B trajectories](llama-3.1-8b/fig_trajectory.png)

## Pythia-70m

At the final checkpoint Pythia-70m puts 0.3% to 3% of its probability on the two values at the switch, and at 98% of the keys inspected (60 prompts with n1 = 4) its top-1 token is one that has not appeared in the context, typically an ordinary English continuation of the key. The old value's log-probability peaks after two examples (−8.45) and then falls to −11.69 after fifteen, with no switch involved. GPT-2 and Pythia-160m show no such decline, so it is specific to this model and its crossovers for n1 = 8 and 16 are two nearly flat curves meeting near zero.

## Checks

- `data.check` recounts a, e and every token count by brute force from the token arrays, on every cell of every run.
- The readout unembeds only the key positions. It equals `model(ids).logits` at those positions exactly in all four runs.
- A prompt run alone and inside a right-padded batch differ by at most 2.5e-3 logits (Pythia, where logits are near 1000) and 4e-5 (GPT-2, Llama).
- Symmetry null: at the first key of a prompt neither value has appeared, so mean LD must be zero. Over 1500 rows it is 0.000 ± 0.076 (Pythia-70m), −0.030 ± 0.055 (Pythia-160m), 0.014 ± 0.067 (GPT-2) and −0.154 ± 0.067 (Llama-3.1-8B, z = −2.30). The Llama value passes the |z| < 4 threshold fixed in the code, and a deviation this large is expected in about one of 50 nulls, but it was not followed up with a second seed. It is 0.15 logits, against effects of 1.5 to 13 logits.
- `plot.py` was validated on synthetic rows with LD = log((e+1)/(a+1)) plus noise, where it recovered e\* within 0.22 of n1.

## Limits

- One prompt format: word-like tokens, 2 to 6 filler tokens between pairs, the old binding never reappearing after the switch. Changing any of these could move the crossover.
- The position in the sequence grows with a and e, so the effect of the example counts is not separated from the effect of distance or absolute position.
- One seed of prompts per model and no error bar on e\*.
- Pythia-160m and GPT-2 are small and were run on CPU in float32; Llama-3.1-8B ran in float32 on an A40.

## Reproduce

From `induction/`:

```bash
python -m rebind.data                                                    # exact checks of the generator
python -m rebind.run --model openai-community/gpt2 --out experiments/rebind-logits/gpt2
python -m rebind.plot --run experiments/rebind-logits/gpt2
```

Each run folder holds `readouts.npz` (every row and the prompts' token ids), `config.json` (arguments, model commit, library versions, check results), `summary.json`, `tables.md` and the two figures. The GPU run's definition is [EXPERIMENT.md](EXPERIMENT.md); it cost about $0.22.
