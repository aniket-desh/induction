"""Print the main-study pack commands as "<cost>\t<command>" lines for queue_runs.py.

One pack per (grammar draw, training seed), every pack the same 25 runs (DESIGN.md section 2 and 11).
Usage: python3 sweep.py --grammars 0-7 --seeds 0-2 --max_steps N --blocks B --v V --m M --lr LR --out_dir DIR
"""
import argparse

MAIN = ("indep:A,indep:T,indep:Ts,indep:P,indep:Ps,indep:Pp,indep:Y,indep:Ys,"
        "coupled1:A,coupled1:T,coupled1:Ts,coupled1:P,coupled1:Ps,coupled1:Pp,coupled1:Y,coupled1:Ys,"
        "plain:A,attr:A,coupled05:A,coupled2:A,indep07:A,indep:T@0.5,indep:Ts@0.5,indep:P@0.5,indep:Ps@0.5")

import sys
if "--print_main" in sys.argv:                 # the run list alone, for the timing step
    print(MAIN); sys.exit()
ap = argparse.ArgumentParser()
ap.add_argument("--grammars", default="0-7"); ap.add_argument("--seeds", default="0-2")
ap.add_argument("--max_steps", type=int, required=True); ap.add_argument("--blocks", type=int, default=4)
ap.add_argument("--v", type=int, default=16); ap.add_argument("--m", type=int, default=4)
ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--probe_steps", type=int, default=500)
ap.add_argument("--max_hours", type=float, default=0); ap.add_argument("--out_dir", required=True)
a = ap.parse_args()
rng = lambda s: range(int(s.split("-")[0]), int(s.split("-")[-1]) + 1)
for g in rng(a.grammars):
    for s in rng(a.seeds):
        out = f"{a.out_dir}/g{g}_s{s}"
        print(f"1\tpython3 train.py --grammar {g} --seed {s} --runs {MAIN} --v {a.v} --m {a.m} --blocks {a.blocks} "
              f"--lr {a.lr} --max_steps {a.max_steps} --probe_steps {a.probe_steps} --max_hours {a.max_hours} "
              f"--ckpt_dir {a.out_dir}/ckpt --out {out}")
