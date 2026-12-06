"""Print the headline numbers of a natural-text summary (analyze.py output) as plain text, for the write-up.

Usage: python headline.py ../experiments/natural-pythia70m/summary L96 [site]
"""
import json
import sys

import numpy as np


def ci(d, scale=100, unit="%"):
    return f"{scale * d['est']:+.1f}{unit} [{scale * d['lo']:+.1f}, {scale * d['hi']:+.1f}]"


def main():
    folder, tag = sys.argv[1], sys.argv[2]
    site = sys.argv[3] if len(sys.argv) > 3 else "ln_final"
    r = json.load(open(f"{folder}/summary_{tag}.json"))
    z = np.load(f"{folder}/summary_{tag}.npz")
    steps = list(z["steps"])
    print(f"== {tag}: N = {r['N_docs']} documents, {r['n_checkpoints']} checkpoints, site {site}")
    print("windows (primary = half_rise):", r["windows"])
    print("\n-- onsets (f0.1 onset, f0.5 half-rise; x_max)")
    for n, v in r["onsets"].items():
        print(f"  {n:34s} onset {v['f0.1']['interval']}  half {v['f0.5']['interval']}  x_max {v['f0.1']['x_max']:.3f}"
              f"  first_up {v['f0.1']['first_up']}")
    for sn, sv in r.get("subsets", {}).items():
        for n, v in (sv.get("onsets") or {}).items():
            print(f"  [{sn} n={sv['n']}] {n:28s} onset {v['f0.1']['interval']}  half {v['f0.5']['interval']}"
                  f"  x_max {v['f0.1']['x_max']:.3f}")
    print("\n-- behaviour at selected steps (mean [95% CI])")
    for s in (0, 128, 256, 512, 1000, 2000, 4000, 143000):
        if s not in steps:
            continue
        k = steps.index(s)
        row = []
        for g in ("repeat", "random_nonrepeat", "ident_target"):
            row.append(f"{g[:6]} acc {z[f'beh/acc/{g}/mean'][k]:.3f} lp {z[f'beh/lp/{g}/mean'][k]:+.2f}")
        print(f"  step {s:6d}: " + " | ".join(row))
    print(f"\n-- spectral changes D across windows, at {site} (relative difference, points of %)")
    for c, v in r["did"].items():
        if "own_change" in c:
            continue
        print(f"  {c:58s} {v['window']}  PR {ci(v[site]['pr'])}  erank {ci(v[site]['erank'])}")
    for c, v in r["did"].items():
        if "own_change" in c and c.endswith("half_rise"):
            print(f"  {c:58s} {v['window']}  PR {ci(v[site]['pr'])}")
    print(f"\n-- largest |relative difference| over training at {site}")
    for c, v in r["maxrel"].items():
        print(f"  {c:30s} PR {ci(v[site]['pr'])} at step {v[site]['pr']['step']};  erank {ci(v[site]['erank'])} "
              f"at step {v[site]['erank']['step']}")
    si = list(z["sites"]).index(site)
    print(f"\n-- relative PR difference by step at {site}")
    for s in (0, 64, 128, 256, 512, 1000, 2000, 4000, 16000, 143000):
        if s not in steps:
            continue
        k = steps.index(s)
        parts = []
        for c in ("repeat-random_nonrepeat", "repeat-ident_target"):
            e, lo, hi = (z[f"contr/rel/{c}/{x}"][k, si, 0] for x in ("est", "lo", "hi"))
            parts.append(f"{c}: {100 * e:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
        pr = z["spec/est"][k, si, :, 0]
        print(f"  step {s:6d}: PR {pr.round(1).tolist()}  " + "  ".join(parts))
    for sn, sv in r.get("subsets", {}).items():
        for c, v in (sv.get("did") or {}).items():
            if "own_change" in c or "half_rise" not in c:
                continue
            print(f"  [{sn}] {c:50s} {v['window']}  PR {ci(v[site]['pr'])}  erank {ci(v[site]['erank'])}")


if __name__ == "__main__":
    main()
