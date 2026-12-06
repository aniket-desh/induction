"""Exact checks on the patch70m-main outputs (numpy only; runs on the coordinator).

    python experiments/patch70m-main/exact_checks.py   # from induction/; writes exact_checks.json beside this file

The forward-pass checks that need a model (self-patch = 0, W_O identity, P6 identities) ran in patch-pilot at steps
0, 1000, 143000 with the same code (checks.log there). Here, from the main run's raw per-family patch effects
(R is m_patched - m0 for the recipient, donor = the other key condition, ci ^ 1):
  1. source patch at layer 0 equals Delta exactly:  R[s, l=0] = m0[partner] - m0
  2. query patch at layer L transfers the answer:     R[q, l=L] = m0[partner] - m0
  3. patches before the source are exactly 0 (positions identical in the B and C prompts; decoy-first: pre, dk, dv,
     sk; source-first: pre, sk) -- also for the shuffled-free key patch KEY at l = 0 (same source token).
  4. head-sum vs all-heads source->query value patch at each layer (reported, not a pass/fail: the patch is linear
     in z but the readout is not, so the two differ by the interaction between heads).
and from the P6 series: the held-out decoder is at chance (0.5) on shuffled labels at every checkpoint and at step 0.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = "runs/patch70m-main"
CELLS = ["random_decoy-first_q128_d32", "natural_decoy-first_q128_d32",
         "random_source-first_q128_d32", "natural_source-first_q128_d32"]
S_POS, Q_POS = 4, 6                                    # POS_NAMES = pre, dk, dv, sk, s, mid, q
out = {"p5": {}, "p6": {}}
steps = sorted(int(d[4:]) for d in os.listdir(f"{RUNS}/p5") if d.startswith("step"))
ok = True
for st in steps:
    for c in CELLS:
        z = np.load(f"{RUNS}/p5/step{st}/p5_{c}.npz")
        R, m0, HV, KEY = z["R"], z["m0"], z["HV"], z["KEY"]
        ci = np.arange(6)
        dm = m0[:, ci ^ 1] - m0                                         # (n, 6)
        scale = float(np.abs(dm).max()) + 1e-12
        L = R.shape[3] - 1
        pre = [0, 1, 2, 3] if "decoy-first" in c else [0, 3]
        e = {"src_l0_minus_Delta": float(np.abs(R[:, :, S_POS, 0] - dm).max()),
             "q_lL_minus_Delta": float(np.abs(R[:, :, Q_POS, L] - dm).max()),
             "pre_source_max_abs": float(np.abs(R[:, :, pre, :]).max()),
             "key_l0_max_abs": float(np.abs(KEY[:, :, 0]).max()),
             "max_abs_Delta": scale}
        sg = (HV[:, 0] - HV[:, 1]) / 2                                  # match: signed toward the donor, (n, L, nh+1)
        hs, ah = sg[:, :, :8].sum(-1).mean(0), sg[:, :, 8].mean(0)      # head-sum and all-heads, mean over families
        e["headsum_match_by_layer"] = [round(float(x), 4) for x in hs]
        e["allheads_match_by_layer"] = [round(float(x), 4) for x in ah]
        e["headsum_over_allheads_match_by_layer"] = [round(float(x), 4) if abs(y) > 0.05 else None
                                                     for x, y in zip(hs / np.where(ah == 0, np.nan, ah), ah)]
        e["pass"] = bool(e["src_l0_minus_Delta"] <= 1e-5 * scale and e["q_lL_minus_Delta"] <= 1e-5 * scale
                         and e["pre_source_max_abs"] == 0 and e["key_l0_max_abs"] == 0)
        ok &= e["pass"]
        out["p5"][f"{st}/{c}"] = e
for f in ("random", "natural"):
    z = np.load(f"summary/p6_series_{f}.npz") if os.path.exists("summary") else \
        np.load(f"experiments/patch70m-main/summary/p6_series_{f}.npz")
    sts, sites = list(z["steps"]), list(z["sites"])
    for u in ("band_le8", "band_16_32", "band_ge64", "prim"):
        for t in ("WU", "WE"):
            sh = z[f"{u}/decshuf_{t}"]                                  # (steps, comp, sites, 3)
            dec = z[f"{u}/dec_{t}"]
            dev = np.abs(sh[:, :3, :, 0] - 0.5)
            excl = (sh[:, :3, :, 1] > 0.5) | (sh[:, :3, :, 2] < 0.5)
            out["p6"][f"{f}/{u}/{t}"] = {
                "shuffled_max_abs_dev_from_0.5": round(float(dev.max()), 4),
                "shuffled_frac_intervals_excluding_0.5": round(float(excl.mean()), 4),
                "step0_acc_by_site_match": [round(float(x), 4) for x in dec[sts.index(0), 0, :, 0]],
                "step0_max_abs_dev_from_0.5": round(float(np.abs(dec[sts.index(0), :3, :, 0] - 0.5).max()), 4),
                "step0_by_site_match_control_norepeat_mc": [[round(float(x), 4) for x in dec[sts.index(0), k, :, 0]]
                                                            for k in (0, 1, 2, 3)],
                "step0_mc_interval_excludes_0": [bool(dec[sts.index(0), 3, i, 1] > 0 or dec[sts.index(0), 3, i, 2] < 0)
                                                 for i in range(len(sites))]}
out["all_p5_exact_pass"] = bool(ok)
json.dump(out, open(f"{HERE}/exact_checks.json", "w"), indent=1)
print("all P5 exact checks pass:", ok)
for k, v in out["p6"].items():
    print(k, v["shuffled_max_abs_dev_from_0.5"], v["shuffled_frac_intervals_excluding_0.5"], "step0:", v["step0_acc_by_site_match"])
for k in ("1000/random_decoy-first_q128_d32", "143000/random_decoy-first_q128_d32", "1000/natural_decoy-first_q128_d32",
          "143000/natural_decoy-first_q128_d32"):
    print(k, out["p5"][k]["headsum_match_by_layer"], out["p5"][k]["allheads_match_by_layer"],
          out["p5"][k]["headsum_over_allheads_match_by_layer"])
for k, v in out["p6"].items():
    if k.endswith("WE"):
        print(k, v["step0_by_site_match_control_norepeat_mc"][1:], v["step0_mc_interval_excludes_0"])
