"""PR on random subsets of documents, to compare with the collaborator's 768-position plot.

For each saved activation file (shape (G, N, S, d), float16, written by run_ckpts.py --save_acts), draw n_sub random
subsets of n documents without replacement. The same subsets are used for every group, so the groups stay paired by
document, as in the full analysis. For each subset and group, compute the plug-in PR of the across-document covariance
(float64, population normalisation) at one site. Print the full-sample PR, then the mean, standard deviation and
2.5/97.5 percentiles over subsets. Memory: one site is read through a memory map, ~50 MB at context 96.

Usage: OMP_NUM_THREADS=1 python subsample_pr.py --acts .../L96_step000000.npy ... --site 7 --n 768 --n_sub 100
"""
import argparse
import json

import numpy as np

from spectra import stats_from_eigs


def pr(X):
    Xc = X - X.mean(0)
    return stats_from_eigs(np.linalg.eigvalsh(Xc.T @ Xc / len(X)))[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts", nargs="+", required=True)
    ap.add_argument("--site", type=int, default=7, help="index into the saved sites; 7 = ln_final for pythia-70m")
    ap.add_argument("--n", type=int, default=768)
    ap.add_argument("--n_sub", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    res = {}
    for f in a.acts:
        A = np.load(f, mmap_mode="r")
        X = np.asarray(A[:, :, a.site, :], dtype=np.float64)  # (G, N, d)
        G, N, _ = X.shape
        rng = np.random.default_rng(a.seed)  # same subsets for every file
        subs = np.array([[pr(X[g, idx]) for g in range(G)]
                         for idx in (rng.choice(N, a.n, replace=False) for _ in range(a.n_sub))])
        full = [pr(X[g]) for g in range(G)]
        res[f] = dict(full=full, mean=subs.mean(0).tolist(), sd=subs.std(0, ddof=1).tolist(),
                      q025=np.percentile(subs, 2.5, 0).tolist(), q975=np.percentile(subs, 97.5, 0).tolist(), N=N)
        print(f, f"N={N}", "full", np.round(full, 1), "| subsets of", a.n, "mean", subs.mean(0).round(1),
              "sd", subs.std(0, ddof=1).round(1), "2.5-97.5%", np.percentile(subs, 2.5, 0).round(1),
              np.percentile(subs, 97.5, 0).round(1))
    if a.out:
        json.dump(dict(config=vars(a), results=res), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
