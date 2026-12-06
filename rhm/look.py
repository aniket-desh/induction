"""Quick look at packs: per run, floors, final excess, stage times and probe onsets. Usage: python look.py 'glob'"""
import sys
import numpy as np
import analyze as A

runs = A.load(sys.argv[1])
for r in runs:
    fl = r["floors"]
    s, c = A.summarize(r)
    last = r["loss"][-1]
    print(f"{r['file']:24s} {r['label']:14s} step {int(r['step'][-1]):>7d}  sym {last[1]:.3f} (Bayes {fl[-1,1]:.3f}, "
          f"H0 {fl[0,1]:.3f})  attr {last[2]:.3f} (Bayes {fl[-1,2]:.3f})  excess sym/attr "
          f"{r['excess'][-1,1]:+.4f}/{r['excess'][-1,2]:+.4f}")
    ts = " ".join(f"{k}={v:.3g}{'*' if c[k] else ''}" for k, v in s.items() if k.startswith("t_"))
    print("    stages:", ts)
    os_ = " ".join(f"{k}={v:.3g}{'*' if c[k] else ''}" for k, v in s.items() if not k.startswith("t_"))
    print("    onsets:", os_)
