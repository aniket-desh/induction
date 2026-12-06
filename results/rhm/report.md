/workspace/persistence/induction/rhm/analyze.py:133: RuntimeWarning: Mean of empty slice
  est = stat(values, axis=0)
/workspace/persistence/induction/rhm/analyze.py:138: RuntimeWarning: Mean of empty slice
  bs.append(stat(values[idx], axis=0))
/usr/local/lib/python3.12/dist-packages/numpy/lib/_nanfunctions_impl.py:1396: RuntimeWarning: All-NaN slice encountered
  return _nanquantile_unchecked(

## Learning order, indep A
Q1 rel0.1   D=+2.94 [+2.92, +2.96] -> attribute first (censored 0.00, n=16)
Q1 rel0.5   D=+3.40 [+3.33, +3.47] -> attribute first (censored 0.00, n=16)
Q1 abs0.05  D=+1.98 [+1.86, +2.07] -> attribute first (censored 0.00, n=16)
Q1 abs0.25  D=+nan [+nan, +nan] -> inconclusive (censored) (censored 1.00, n=16)
Q1 absF0.25 D=+4.07 [+4.05, +4.10] -> attribute first (censored 0.00, n=16)
Q1 absF0.5  D=+5.29 [+5.22, +5.35] -> inconclusive (censored) (censored 0.25, n=16)
Q2 rel0.1   D=+0.84 [+0.74, +0.96] -> attribute first (censored 0.00, n=16)
Q2 rel0.5   D=+1.90 [+1.85, +1.95] -> attribute first (censored 0.00, n=16)
Q2 abs0.1   D=+0.85 [+0.75, +0.97] -> attribute first (censored 0.00, n=16)
Q2 abs0.5   D=+2.11 [+2.07, +2.15] -> attribute first (censored 0.00, n=16)

## Q3, indep: h*_sym=4 h*_attr=5
T      S=0.87 [0.84, 0.90] vs Ts 1.02 [0.96, 1.08] -> inconclusive (censored)
T@0.5  S=0.61 [0.56, 0.66] vs Ts 1.10 [0.94, 1.27] -> inconclusive (censored)
P      S=0.62 [0.60, 0.64] vs Ps 0.83 [0.75, 0.93], vs Pp 0.73 [0.67, 0.81] -> inconclusive (censored)
P@0.5  S=0.64 [0.59, 0.69] vs Ps 1.05 [0.96, 1.26] -> inconclusive (censored)
Y      S=0.55 [0.53, 0.58] vs Ys 0.85 [0.83, 0.87] -> slows

## Learning order, coupled1 A
Q1 rel0.1   D=+2.60 [+2.57, +2.63] -> attribute first (censored 0.00, n=16)
Q1 rel0.5   D=+1.91 [+1.87, +1.95] -> attribute first (censored 0.00, n=16)
Q1 abs0.05  D=+1.36 [+1.18, +1.54] -> attribute first (censored 0.00, n=16)
Q1 abs0.25  D=+nan [+nan, +nan] -> inconclusive (censored) (censored 1.00, n=16)
Q1 absF0.25 D=+3.78 [+3.76, +3.79] -> attribute first (censored 0.00, n=16)
Q1 absF0.5  D=+4.90 [+4.88, +4.91] -> inconclusive (censored) (censored 0.75, n=16)
Q2 rel0.1   D=+0.49 [+0.45, +0.53] -> attribute first (censored 0.00, n=16)
Q2 rel0.5   D=+1.61 [+1.58, +1.64] -> attribute first (censored 0.00, n=16)
Q2 abs0.1   D=+0.49 [+0.45, +0.53] -> attribute first (censored 0.00, n=16)
Q2 abs0.5   D=+1.76 [+1.73, +1.79] -> attribute first (censored 0.00, n=16)

## Q3, coupled1: h*_sym=4 h*_attr=4
T      S=0.76 [0.74, 0.79] vs Ts 0.93 [0.90, 0.96] -> slows
P      S=0.76 [0.75, 0.78] vs Ps 1.11 [1.05, 1.18], vs Pp 0.75 [0.73, 0.78] -> slows
Y      S=0.68 [0.65, 0.70] vs Ys 0.90 [0.87, 0.92] -> slows
natural indep_vs_plain_sym: S=1.02 [0.98, 1.06] stages [2, 3, 4] -> no measurable difference
natural indep_vs_attr_attr: S=0.87 [0.77, 0.99] stages [1, 2, 3, 4, 5] -> inconclusive
natural coupled1_vs_indep_sym: S=2.06 [2.01, 2.10] stages [2, 3, 4] -> coupled1 faster
natural coupled05_vs_indep_sym: S=1.21 [1.17, 1.26] stages [2, 3, 4] -> inconclusive
natural coupled2_vs_indep_sym: S=4.05 [3.93, 4.16] stages [2, 3, 4] -> coupled2 faster
natural indep07_vs_plain_sym: S=1.07 [1.04, 1.11] stages [2, 3, 4] -> no measurable difference

## Primary readings (pre-registered)
Q1 (indep A, relative onset 0.1): attribute first, D1 = +2.94 [+2.92, +2.96]; attribute F at step 0 = 0.85 [0.84, 0.85] -> decodable from initialisation
Q2 (indep A, relative onset 0.1): attribute first, D2 = +0.84 [+0.74, +0.96]
Q3 attribute -> symbol (indep, tau 0.1): {'T': 'inconclusive (censored)', 'P': 'inconclusive (censored)'}; symbol -> attribute: slows
Direct question: no (arms with specific acceleration: [])

wrote ../results/rhm/summary.json
