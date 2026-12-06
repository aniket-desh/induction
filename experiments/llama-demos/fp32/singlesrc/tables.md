# Single-source readouts: meta-llama/Llama-3.1-8B
Mean over families [95% percentile bootstrap interval, 10 000 resamples of families]. Logits are raw logits at the query; log p uses logsumexp over the full vocabulary. Each family's value averages its S = B and S = C prompts. Definitions in singlesrc/analyze.py.
## L_SE = z_S - z_E per condition and paired contrasts (logits)
| | natural_decoy-first_q128_d32 (n = 32) | random_decoy-first_q128_d32 (n = 32) |
|---|---|---|
| L_SE match | 10.34 [9.25, 11.39] | 3.79 [2.71, 4.82] |
| L_SE control | -8.72 [-10.12, -7.26] | -4.86 [-5.90, -3.81] |
| L_SE norepeat | 0.04 [-0.82, 0.88] | -0.56 [-1.19, 0.08] |
| K = L_SE(match) - L_SE(control) | 19.07 [17.26, 20.92] | 8.64 [7.14, 10.17] |
| L_SE(match) - L_SE(norepeat) | 10.31 [9.28, 11.35] | 4.35 [3.44, 5.30] |
| L_SE(control) - L_SE(norepeat) | -8.76 [-10.33, -7.23] | -4.29 [-5.33, -3.25] |

## log p(S) and log p(E) (nats)
| | natural_decoy-first_q128_d32 (n = 32) | random_decoy-first_q128_d32 (n = 32) |
|---|---|---|
| log p(S) match | -1.82 [-2.62, -1.19] | -6.31 [-7.22, -5.45] |
| log p(E) match | -12.16 [-13.06, -11.22] | -10.10 [-10.57, -9.64] |
| log p(S) control | -11.40 [-12.29, -10.51] | -10.68 [-11.06, -10.31] |
| log p(E) control | -2.68 [-4.19, -1.48] | -5.83 [-6.81, -4.88] |
| log p(S) norepeat | -12.44 [-13.29, -11.51] | -10.67 [-11.07, -10.29] |
| log p(E) norepeat | -12.48 [-13.50, -11.44] | -10.11 [-10.63, -9.60] |

## Top-1 at the query (fraction of prompts)
| | natural_decoy-first_q128_d32 (n = 32) | random_decoy-first_q128_d32 (n = 32) |
|---|---|---|
| top-1 = S, match | 0.656 [0.500, 0.797] | 0.297 [0.172, 0.438] |
| top-1 = E, match | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| top-1 = other, match | 0.344 [0.203, 0.500] | 0.703 [0.562, 0.828] |
| top-1 = S, control | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| top-1 = E, control | 0.609 [0.438, 0.781] | 0.328 [0.172, 0.500] |
| top-1 = other, control | 0.391 [0.219, 0.562] | 0.672 [0.500, 0.828] |
| top-1 = S, norepeat | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| top-1 = E, norepeat | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| top-1 = other, norepeat | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |

## Pythia endpoint: Delta_c = m(c-C) - m(c-B), m = z_C - z_B; I = Delta_match - Delta_control (logits)
| | natural_decoy-first_q128_d32 (n = 32) | random_decoy-first_q128_d32 (n = 32) |
|---|---|---|
| Delta match | 26.01 [24.34, 27.63] | 9.92 [8.14, 11.67] |
| Delta control | 6.50 [5.09, 7.97] | 1.58 [1.34, 1.82] |
| Delta norepeat | 4.31 [3.22, 5.50] | 1.37 [1.14, 1.63] |
| I | 19.51 [17.70, 21.29] | 8.34 [6.63, 10.06] |

### Context: pythia-70m, final checkpoint (step 143000), same cell definitions
A different model, tokenizer and manifest (Pythia token pool, 8192 families per primary cell, experiments/pythia70m-main); only the design is shared.
| cell | stat | pythia-70m step 143000 | meta-llama/Llama-3.1-8B |
|---|---|---|---|
| natural_decoy-first_q128_d32 | Delta match | 19.21 [19.03, 19.38] | 26.01 [24.34, 27.63] |
| natural_decoy-first_q128_d32 | Delta control | 1.28 [1.25, 1.32] | 6.50 [5.09, 7.97] |
| natural_decoy-first_q128_d32 | Delta norepeat | 1.21 [1.17, 1.24] | 4.31 [3.22, 5.50] |
| natural_decoy-first_q128_d32 | I | 17.92 [17.76, 18.09] | 19.51 [17.70, 21.29] |
| random_decoy-first_q128_d32 | Delta match | 10.32 [10.18, 10.46] | 9.92 [8.14, 11.67] |
| random_decoy-first_q128_d32 | Delta control | 0.62 [0.60, 0.64] | 1.58 [1.34, 1.82] |
| random_decoy-first_q128_d32 | Delta norepeat | 0.64 [0.62, 0.66] | 1.37 [1.14, 1.63] |
| random_decoy-first_q128_d32 | I | 9.70 [9.56, 9.84] | 8.34 [6.63, 10.06] |
