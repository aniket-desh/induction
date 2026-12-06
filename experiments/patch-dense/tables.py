"""Markdown tables for the patch-dense write-up, from results/patch/dense_order.json (numpy-free).

    python experiments/patch-dense/tables.py results/patch/dense_order.json > experiments/patch-dense/tables.md
"""
import json
import sys

o = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "results/patch/dense_order.json"))
CELLS = {"random_decoy-first_q128_d32": "random filler (primary)", "natural_decoy-first_q128_d32": "natural filler"}
f = lambda x: "–" if x is None else (f"{x:.0f}" if isinstance(x, (int, float)) else str(x))
iv = lambda v: "–" if v is None else f"{f(v[0]) if v[0] is not None else '<'}–{f(v[1])}"


def pair_row(name, v):
    cells = []
    for lev in ("onset", "half"):
        x = v.get(lev, {})
        if x.get("d") is None:
            cells.append(x.get("order", "–"))
        else:
            cells.append(f"{x['order']}: d = {x['d']:+.0f} [{x['lo']:+.0f}, {x['hi']:+.0f}]"
                         + (" (peak at edge)" if x.get("peak_at_edge") else ""))
    return f"| {name} | {cells[0]} | {cells[1]} |"


for r, rr in o["runs"].items():
    if "status" in rr:
        print(f"\n### {r}: {rr['status']}\n")
        continue
    for c, cl in CELLS.items():
        R = rr[c]
        h = R["heads"]
        print(f"\n### Replica {r}, {cl} (window ≤ {rr['window']})\n")
        print(f"Candidate copying heads {h['copying']} (top {h['top_copying']}); previous-token heads {h['prev']} "
              f"(top {h['top_prev']}); tracked copying {h['tracked_copying']}; tracked previous-token (K) "
              f"{h['tracked_prev']}, (attention) {h.get('tracked_prev_attention')}. Status: {h['status']}.\n")
        print("| primary pair (A vs B; 'A first' = A crosses earlier; d = t_B − t_A, steps) | onset | half-rise |")
        print("|---|---|---|")
        for k, v in R["primary_pairs"].items():
            print(pair_row(k, v))
        print("\n| measurement | plan onset | plan half-rise | crossing onset ± SE | crossing half ± SE | peak | status |")
        print("|---|---|---|---|---|---|---|")
        for k, m in R["measures"].items():
            if "status" in m and "t_half" not in m:
                print(f"| {k} | – | – | – | – | – | {m['status']} |")
                continue
            flag = " (raised at grid start)" if m.get("raised_at_grid_start") else ""
            print(f"| {k} | {iv(m['plan_onset'])} | {iv(m['plan_half'])} | {f(m['t_onset'])} ± {f(m['se_onset'])} | "
                  f"{f(m['t_half'])} ± {f(m['se_half'])} | {m['peak_step']}{' (edge)' if m['peak_at_edge'] else ''} | "
                  f"{m['status_half']}{flag} |")
        print("\nControls: " + "; ".join(f"{k}: {v}" for k, v in R["controls"].items()))

print("\n### Same order in all four replicas? (main at the common window W = 1536)\n")
print("| cell / pair / level | main | others resolved same way | same order all runs | together all runs | "
      "not resolved anywhere | per-run orders |")
print("|---|---|---|---|---|---|---|")
for k, v in o["consistency"].items():
    c, p, lev = k.split("/")
    runs = "; ".join(f"{r}: {x['order']}" + (f" ({x['d']:+.0f})" if x["d"] is not None else "") for r, x in v["runs"].items())
    print(f"| {c.split('_')[0]} {p} {lev} | {v['main_order']} | {v['others_resolved_same_direction']} | "
          f"{v['same_order_all_runs']} | {v['together_all_runs']} | {v['not_resolved_any_run']} | {runs} |")
