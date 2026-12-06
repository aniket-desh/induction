# Single-source readouts: meta-llama/Llama-3.1-8B
Mean over families [95% percentile bootstrap interval, 10 000 resamples of families]. Logits are raw logits at the query; log p uses logsumexp over the full vocabulary. Each family's value averages its S = B and S = C prompts. Definitions in singlesrc/analyze.py.
## L_SE = z_S - z_E per condition and paired contrasts (logits)
| | natural_decoy-first_q128_d32 (n = 2048) | random_decoy-first_q128_d32 (n = 2048) |
|---|---|---|
| L_SE match | 10.02 [9.87, 10.16] | 4.32 [4.21, 4.43] |
| L_SE control | -8.97 [-9.12, -8.81] | -4.40 [-4.53, -4.28] |
| L_SE norepeat | 0.53 [0.39, 0.68] | 0.07 [-0.01, 0.14] |
| K = L_SE(match) - L_SE(control) | 18.98 [18.78, 19.19] | 8.72 [8.55, 8.90] |
| L_SE(match) - L_SE(norepeat) | 9.48 [9.34, 9.63] | 4.25 [4.16, 4.35] |
| L_SE(control) - L_SE(norepeat) | -9.50 [-9.66, -9.34] | -4.47 [-4.59, -4.35] |

## log p(S) and log p(E) (nats)
| | natural_decoy-first_q128_d32 (n = 2048) | random_decoy-first_q128_d32 (n = 2048) |
|---|---|---|
| log p(S) match | -1.75 [-1.82, -1.67] | -6.17 [-6.26, -6.09] |
| log p(E) match | -11.77 [-11.89, -11.64] | -10.50 [-10.56, -10.43] |
| log p(S) control | -10.97 [-11.08, -10.85] | -10.43 [-10.48, -10.38] |
| log p(E) control | -2.00 [-2.11, -1.90] | -6.02 [-6.13, -5.91] |
| log p(S) norepeat | -11.31 [-11.43, -11.18] | -10.50 [-10.55, -10.46] |
| log p(E) norepeat | -11.84 [-11.98, -11.70] | -10.57 [-10.64, -10.50] |

## Top-1 at the query (fraction of prompts)
| | natural_decoy-first_q128_d32 (n = 2048) | random_decoy-first_q128_d32 (n = 2048) |
|---|---|---|
| top-1 = S, match | 0.709 [0.693, 0.724] | 0.204 [0.191, 0.218] |
| top-1 = E, match | 0.001 [0.000, 0.002] | 0.000 [0.000, 0.000] |
| top-1 = other, match | 0.291 [0.275, 0.306] | 0.796 [0.782, 0.809] |
| top-1 = S, control | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| top-1 = E, control | 0.672 [0.652, 0.691] | 0.242 [0.224, 0.261] |
| top-1 = other, control | 0.328 [0.309, 0.348] | 0.758 [0.739, 0.776] |
| top-1 = S, norepeat | 0.004 [0.002, 0.006] | 0.000 [0.000, 0.000] |
| top-1 = E, norepeat | 0.000 [0.000, 0.001] | 0.000 [0.000, 0.000] |
| top-1 = other, norepeat | 0.996 [0.993, 0.998] | 1.000 [1.000, 1.000] |

## Pythia endpoint: Delta_c = m(c-C) - m(c-B), m = z_C - z_B; I = Delta_match - Delta_control (logits)
| | natural_decoy-first_q128_d32 (n = 2048) | random_decoy-first_q128_d32 (n = 2048) |
|---|---|---|
| Delta match | 25.45 [25.24, 25.66] | 10.01 [9.82, 10.22] |
| Delta control | 6.87 [6.71, 7.04] | 1.57 [1.52, 1.61] |
| Delta norepeat | 5.58 [5.40, 5.76] | 1.35 [1.31, 1.39] |
| I | 18.58 [18.36, 18.81] | 8.45 [8.26, 8.64] |

### Context: pythia-70m, final checkpoint (step 143000), same cell definitions
A different model, tokenizer and manifest (Pythia token pool, 8192 families per primary cell, experiments/pythia70m-main); only the design is shared.
| cell | stat | pythia-70m step 143000 | meta-llama/Llama-3.1-8B |
|---|---|---|---|
| natural_decoy-first_q128_d32 | Delta match | 19.21 [19.03, 19.38] | 25.45 [25.24, 25.66] |
| natural_decoy-first_q128_d32 | Delta control | 1.28 [1.25, 1.32] | 6.87 [6.71, 7.04] |
| natural_decoy-first_q128_d32 | Delta norepeat | 1.21 [1.17, 1.24] | 5.58 [5.40, 5.76] |
| natural_decoy-first_q128_d32 | I | 17.92 [17.76, 18.09] | 18.58 [18.36, 18.81] |
| random_decoy-first_q128_d32 | Delta match | 10.32 [10.18, 10.46] | 10.01 [9.82, 10.22] |
| random_decoy-first_q128_d32 | Delta control | 0.62 [0.60, 0.64] | 1.57 [1.52, 1.61] |
| random_decoy-first_q128_d32 | Delta norepeat | 0.64 [0.62, 0.66] | 1.35 [1.31, 1.39] |
| random_decoy-first_q128_d32 | I | 9.70 [9.56, 9.84] | 8.45 [8.26, 8.64] |
