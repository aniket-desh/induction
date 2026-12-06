"""Per-seed onset table (coordinator note 004): one row per run, the original pythia-70m first.

    python -m pythia.seed_table --summaries results/pythia/pythia-70m results/pythia/pythia-70m-seed1 ... --out T.md

Columns: onset and half-rise intervals (onset rule in analyze.py) of I, of the source->query value patch
(match - control) at each run's l*, and of the relative PR difference (match - norepeat)/norepeat at ln_final, on the
random-filler primary cell. Numpy only.
"""
from __future__ import annotations

import argparse
import json
import os

CELL = "random_decoy-first_q128_d32"


def fmt(v):
    return "—" if not v or v[1] is None else ("(—, {}]".format(v[1]) if v[0] is None else f"({v[0]}, {v[1]}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summaries", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = ["| run | I onset | I half-rise | value patch (m − c) onset | half-rise | layer ℓ* | "
            "PR (m − n)/n at ln_final onset | half-rise |", "|---|---|---|---|---|---|---|---|"]
    for sdir in a.summaries:
        o = json.load(open(f"{sdir}/onsets.json"))
        ls = o["lstar"][CELL]
        I = o["behaviour"][f"{CELL}/I"]
        pt = o["patch"].get(f"{CELL}/edge_l{ls}/m-c", {})
        pr = o["spectra"].get(f"{CELL}/pr/rel m-n/ln_final", {})
        rows.append(f"| {os.path.basename(os.path.normpath(sdir))} | {fmt(I['onset'])} | {fmt(I['half'])} | "
                    f"{fmt(pt.get('onset'))} | {fmt(pt.get('half'))} | {ls} | {fmt(pr.get('onset'))} | {fmt(pr.get('half'))} |")
    open(a.out, "w").write("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
