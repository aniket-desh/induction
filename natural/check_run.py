"""Check one model's checkpoint folder: every expected step present, and the exact hook checks within tolerance.

Expected steps = the requested steps that have a branch on the Hub (revisions.json written by run_ckpts.py). The hook
checks (run_ckpts.Hooked.checks, at the --check_steps) must give hs0_vs_emb, hs_last_vs_ln_final,
ln_final_input_vs_resid_post_last and hs_l_plus_1_vs_resid_post_l <= 1e-4, and logits_vs_unembed_ln_final <= 1e-5 of
the logit scale (all were exactly 0.0 for pythia-70m; hs_last_vs_resid_post_last differs by design and is only
reported). Exits 1 on any failure.

Usage: python check_run.py --ckpts R/model/ckpts --steps 0,1,2,...
"""
import argparse
import json
import os
import sys

import numpy as np

EXACT = ("hs0_vs_emb", "hs_last_vs_ln_final", "ln_final_input_vs_resid_post_last", "hs_l_plus_1_vs_resid_post_l")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", required=True)
    ap.add_argument("--steps", required=True)
    ap.add_argument("--require_checks", default="0,1000", help="steps that must carry a hook-check record")
    a = ap.parse_args()
    want = [int(s) for s in a.steps.split(",")]
    revs = json.load(open(os.path.join(a.ckpts, "revisions.json")))["revisions"]
    exp = [s for s in want if f"step{s}" in revs]
    missing = [s for s in exp if not os.path.exists(os.path.join(a.ckpts, f"step{s:06d}.npz"))]
    print(f"{a.ckpts}: expected {len(exp)}, missing {missing}, no Hub branch {[s for s in want if f'step{s}' not in revs]}")
    ok = not missing
    for s in exp:
        f = os.path.join(a.ckpts, f"step{s:06d}.npz")
        if not os.path.exists(f):
            continue
        info = json.loads(str(np.load(f)["info"]))
        c = info.get("checks")
        if c is None:
            if s in {int(x) for x in a.require_checks.split(",") if x}:
                print(f"  step {s}: no hook-check record  FAIL")
                ok = False
            continue
        good = all(c[k] <= 1e-4 for k in EXACT) and c["logits_vs_unembed_ln_final"] <= 1e-5 * c["logit_scale"]
        print(f"  step {s}: n_hidden_states {c['n_hidden_states']}, "
              + ", ".join(f"{k} {c[k]:.3g}" for k in EXACT + ("logits_vs_unembed_ln_final", "hs_last_vs_resid_post_last"))
              + ("" if good else "  FAIL"))
        ok = ok and good
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
