"""Exact checks for spectra.py (numpy only): known spectra, jackknife vs. direct recomputation."""
import numpy as np
from spectra import stats_from_eigs, block_moments, jackknife_covs, jackknife_interval, unbiased_trace_moments

rng = np.random.default_rng(0)
# k equal eigenvalues -> PR = erank = k, top-k fractions known
lam = np.r_[np.ones(7) * 3.0, np.zeros(25)]
s = stats_from_eigs(lam)
assert np.allclose(s[:2], 7) and np.isclose(s[2], 21) and np.isclose(s[3], 1 / 7) and np.isclose(s[4], 5 / 7) and np.isclose(s[5], 1)
# sample estimates approach k = 16 as N grows (isotropic in a 16-dim subspace of R^64)
d, k = 64, 16
for N in [256, 4096, 65536]:
    X = np.zeros((N, d)); X[:, :k] = rng.standard_normal((N, k))
    X = X @ np.linalg.qr(rng.standard_normal((d, d)))[0]
    C = np.cov(X.T, bias=True)
    pr, er = stats_from_eigs(np.linalg.eigvalsh(C))[:2]
    t1, t2 = unbiased_trace_moments(X)
    print(f"N={N:6d}  PR={pr:.3f}  erank={er:.3f}  unbiased-moment PR={t1**2/t2:.3f}  (true 16)")
# jackknife covariances equal direct recomputation
X = rng.standard_normal((1000, 10)) * np.arange(1, 11)
block = rng.permutation(np.arange(1000) % 32)
covs = jackknife_covs(*block_moments(X, block))
assert np.allclose(covs[0], np.cov(X.T, bias=True))
for b in [0, 5, 31]:
    assert np.allclose(covs[b + 1], np.cov(X[block != b].T, bias=True))
# jackknife se of a mean equals the usual clustered formula ~ sd/sqrt(N) for iid rows
x = rng.standard_normal(32000)
blk = np.arange(32000) % 32
reps = np.array([x[blk != b].mean() for b in range(32)])
_, se, _, _ = jackknife_interval(x.mean(), reps)
print("jackknife se of mean", se, "vs", x.std() / np.sqrt(len(x)))
assert abs(se / (x.std() / np.sqrt(len(x))) - 1) < 0.35
print("spectra checks passed")
