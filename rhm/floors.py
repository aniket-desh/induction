"""Exact (Monte Carlo over sequences, exact per sequence) Bayes losses and stage floors for candidate sizes.

Stage floor H^(h): the Bayes next-token loss when leaf i may use only the earlier leaves inside its own height-h
subtree (h = 0: no context, the node marginal; h = L: the full prefix, the Bayes loss). Each is split into the symbol
part -log q(s) and the attribute part -log q(a|s). Averaged over positions i = 0..T-1 and N sampled sequences.
Usage: python floors.py  (prints a table; used to choose sizes in DESIGN.md)
"""
import sys, json
import numpy as np
import hrhm


def floors(G, N=256, seed=0, chunk=16):
    x = hrhm.sample_story(G, N, np.random.default_rng(seed))[0]
    out = {}
    for ctx in list(range(G["L"])) + ["full"]:
        q = hrhm.prefix_posteriors(G, x, ctx=ctx if ctx != 0 else 0, chunk=chunk)[0]
        j, s, a = hrhm.loss_split(q, x, G)
        out[str(ctx)] = dict(joint=float(j.mean()), sym=float(s.mean()), attr=float(a.mean()),
                             sym_se=float(s.mean(1).std() / np.sqrt(N)), attr_se=float(a.mean(1).std() / np.sqrt(N)))
    return out


if __name__ == "__main__":
    cfgs = [tuple(map(float, c.split(","))) for c in sys.argv[1:]] or [(16, 4, 5, 0.8, 1.0)]
    for v, m, L, p, kappa in cfgs:
        v, m, L = int(v), int(m), int(L)
        for cond in ("plain", "attr", "indep", "coupled"):
            G = hrhm.make_grammar(cond, L, v, m, p, kappa, seed=0)
            f = floors(G, N=128 if v >= 32 else 256)
            row = " ".join(f"h{k}:{d['sym']:.3f}/{d['attr']:.3f}" for k, d in f.items())
            print(f"v={v} m={m} L={L} p={G['p']} k={G['kappa']} {cond:8s} sym/attr  {row}", flush=True)
