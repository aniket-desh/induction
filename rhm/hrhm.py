"""Hybrid Random Hierarchy Model: a symbol hierarchy (RHM) and a binary attribute broadcast down one binary tree.

Tree: complete binary tree of depth L, T = 2^L leaves. Nodes are indexed by depth l = 0 (root) .. L (leaves) and
position k = 0 .. 2^l - 1 within the depth; node (l, k) has children (l+1, 2k) and (l+1, 2k+1). The height of a
depth-l node is h = L - l, so leaf j's ancestor at height h is node (L-h, j >> h).

Every node carries a state z = (s, a): a symbol s in {0..v-1} and an attribute a in {-1, +1}, indexed z = 2 s + ia
with ia = (a + 1) / 2. The generative story at an internal node of depth l in state (s, a):
  rule      r ~ P(r | s, a) = exp(kappa a g_l(s, r)) / sum_r' exp(kappa a g_l(s, r')),  r in 0..m-1,
            children symbols (s_L, s_R) = rules_l[s, r]                                   (RHM production)
  attribute each child independently copies a with probability p, otherwise draws a fair sign:
            K(a, a') = p 1[a' = a] + (1 - p) / 2,   so E[a a'] = p and two leaves at tree distance d have E = p^d.
Root: s uniform, a fair. Leaf token = tok_of_state[z], a fixed random bijection of the 2v leaf states.

RHM rules (Cagnetta et al.): at each depth independently, v m distinct pairs are drawn without replacement from the
v^2 possible pairs and dealt m to each symbol, so every pair has at most one parent (unambiguous). The rule statistic
g_l(s, r) in {-1, +1} is balanced within each symbol (m/2 rules of each sign, random which), so marginally over a
fair parent attribute every rule has probability 1/m.

Conditions (one generator family, one vocabulary of 2v tokens):
  plain    RHM symbols, attributes i.i.d. fair at every node (p = 0, kappa = 0)
  attr     attribute broadcast with copy probability p; leaf symbols i.i.d. uniform, internal nodes carry no symbol
  indep    RHM symbols and the attribute broadcast, independent (kappa = 0)
  coupled  as indep, with the parent attribute reweighting the parent's rules through kappa
For every condition the model is encoded as dense per-depth transition tensors
  Rt[l][z, zL, zR] = P(children states (zL, zR) | parent state z),
and all exact inference is inside-outside on those tensors. The story sampler (`sample_story`) does not use Rt, so
comparing it with Rt-based exact probabilities checks the tensors.

Works with numpy arrays everywhere; the inference functions also accept torch tensors (used on the GPU worker).
"""
import itertools, math
import numpy as np

CONDITIONS = ("plain", "attr", "indep", "coupled")


# ----------------------------------------------------------------------------------------------- grammar

def make_grammar(cond, L, v, m, p, kappa, seed):
    """All randomness from `seed`: RHM rules per depth, rule statistic g, token bijection. Returns a dict."""
    assert cond in CONDITIONS and m % 2 == 0 and v * m <= v * v
    rng = np.random.default_rng(seed)
    rules, g = [], []
    for _ in range(L):                                  # depth 0 .. L-1 (each expands into depth l+1)
        pairs = rng.choice(v * v, size=v * m, replace=False).reshape(v, m)
        rules.append(np.stack([pairs // v, pairs % v], -1))           # [v, m, 2]
        sg = np.tile(np.r_[np.ones(m // 2), -np.ones(m // 2)], (v, 1))
        g.append(rng.permuted(sg, axis=1))                             # [v, m], balanced per symbol
    perm = rng.permutation(2 * v)                                      # tok_of_state
    # Fixed pseudo-attribute for the shuffled controls: a~(s, a) = sigma(s) a with sigma a balanced random sign per
    # symbol. Same per-symbol frequencies as a, uncorrelated with a, and a~_t a~_t' carries no tree correlation.
    sigma = rng.permuted(np.r_[np.ones(v // 2), -np.ones(v - v // 2)])
    if cond == "plain":
        p, kappa = 0.0, 0.0
    if cond in ("attr", "indep"):
        kappa = 0.0
    G = dict(cond=cond, L=L, v=v, m=m, p=float(p), kappa=float(kappa), seed=seed, T=2 ** L,
             rules=rules, g=g, tok_of_state=perm, state_of_tok=np.argsort(perm), sigma=sigma)
    G["Rt"], G["prior"] = dense_tensors(G)
    return G


def attr_kernel(p):
    """K[ia, ia'] = P(child attribute ia' | parent ia)."""
    return p * np.eye(2) + (1 - p) / 2


def dense_tensors(G):
    """Rt[l] of shape [n_l, n_{l+1}, n_{l+1}] and the root prior [n_0]. n_l = 2v, except n_l = 2 for internal
    depths of the attribute-only condition (the state is just the attribute)."""
    L, v, m, cond = G["L"], G["v"], G["m"], G["cond"]
    K = attr_kernel(G["p"])
    KK = K[:, :, None] * K[:, None, :]                                # [ia, iaL, iaR]
    Rt = []
    if cond == "attr":
        for l in range(L):
            if l < L - 1:
                Rt.append(KK.copy())                                   # [2, 2, 2]
            else:                                                      # leaves: symbol uniform, attribute copied
                R = np.einsum("aij,sx->asixj", KK, np.full((v, v), 1.0 / v ** 2))
                Rt.append(R.reshape(2, 2 * v, 2 * v))
        return Rt, np.full(2, 0.5)
    for l in range(L):
        R = np.zeros((v, 2, v, 2, v, 2))                               # [s, ia, sL, iaL, sR, iaR]
        for s in range(v):
            for ia, a in enumerate((-1, 1)):
                w = np.exp(G["kappa"] * a * G["g"][l][s])
                w = w / w.sum()                                        # P(r | s, a)
                for r in range(m):
                    sL, sR = G["rules"][l][s, r]
                    R[s, ia, sL, :, sR, :] += w[r] * KK[ia]
        Rt.append(R.reshape(2 * v, 2 * v, 2 * v))
    return Rt, np.full(2 * v, 1.0 / (2 * v))


def attr_tree(p, L):
    """Attribute-only broadcast tree whose leaf states are the attribute itself (ia in {0, 1}). Exact inference on
    the attribute sequence; in `indep` it gives the same attribute posteriors as the joint model."""
    K = attr_kernel(p)
    return dict(L=L, T=2 ** L, Rt=[K[:, :, None] * K[:, None, :]] * L, prior=np.full(2, 0.5))


def symbol_tree(G):
    """Symbol-only RHM (kappa = 0 marginal over attributes): states = symbols. Used by the worker's sampler."""
    v, m = G["v"], G["m"]
    Rt = []
    for l in range(G["L"]):
        S = np.zeros((v, v, v))
        for s in range(v):
            for r in range(m):
                S[s, G["rules"][l][s, r][0], G["rules"][l][s, r][1]] += 1.0 / m
        Rt.append(S)
    return dict(L=G["L"], T=G["T"], Rt=Rt, prior=np.full(v, 1.0 / v))


def leaf_attr(G):
    """Attribute (+-1) of each leaf state z (index = state)."""
    return np.tile([-1.0, 1.0], G["v"])


def leaf_sym(G):
    return np.repeat(np.arange(G["v"]), 2)


# ----------------------------------------------------------------------------------------------- samplers

def sample_story(G, N, rng):
    """Generative story with explicit rule draws (no dense tensors). Returns leaf states [N, T] and the full latent
    states per depth (list of [N, 2^l] arrays; for 'attr' internal depths hold only ia in {0, 1})."""
    L, v, m, p, cond = G["L"], G["v"], G["m"], G["p"], G["cond"]
    s = rng.integers(v, size=(N, 1)); ia = rng.integers(2, size=(N, 1))
    states = [ia.copy() if cond == "attr" else 2 * s + ia]
    for l in range(L):
        a = 2 * ia - 1
        # attributes: each child copies with prob p, else a fair sign
        ia_c = np.where(rng.random((N, 2 ** l, 2)) < p, ia[..., None], rng.integers(2, size=(N, 2 ** l, 2)))
        if cond == "attr":
            s_c = rng.integers(v, size=(N, 2 ** l, 2)) if l == L - 1 else np.zeros((N, 2 ** l, 2), int)
        else:
            w = np.exp(G["kappa"] * a[..., None] * G["g"][l][s])        # [N, K, m]
            w /= w.sum(-1, keepdims=True)
            u = rng.random((N, 2 ** l, 1))
            r = np.minimum((w.cumsum(-1) < u).sum(-1), m - 1)
            s_c = G["rules"][l][s, r]                                    # [N, K, 2]
        s, ia = s_c.reshape(N, -1), ia_c.reshape(N, -1)
        states.append(ia.copy() if (cond == "attr" and l < L - 1) else 2 * s + ia)
    return states[-1], states


def sample_dense(Rt, prior, N, rng):
    """Top-down sampling from the dense tensors (numpy). Returns leaf states [N, T]."""
    z = rng.choice(len(prior), size=(N, 1), p=prior)
    for R in Rt:
        n = R.shape[1]
        cdf = R.reshape(R.shape[0], n * n).cumsum(1)
        u = rng.random(z.shape)
        idx = np.minimum((cdf[z] < u[..., None]).sum(-1), n * n - 1)    # [N, K]
        z = np.stack([idx // n, idx % n], -1).reshape(len(z), -1)
    return z


# ----------------------------------------------------------------------------------------------- exact inference

def _xp(x):
    if isinstance(x, np.ndarray):
        return np
    import torch
    return torch


def _sum(x, ax):
    return x.sum(ax, keepdims=True) if isinstance(x, np.ndarray) else x.sum(ax, keepdim=True)


def inside_outside(Rt, prior, E):
    """Exact posteriors of every node given leaf evidence.

    E [N, T, n_L]: E[i, j, z] = P(evidence at leaf j | leaf state z): one-hot for an observed leaf, all ones for an
    unobserved one, any likelihood vector in general. Returns (post, loglik): post[l] [N, 2^l, n_l] is P(z_node | E)
    and loglik [N] is log P(E). Messages are renormalised at every node; only the inside norms enter loglik.
    Unobserved leaves enter only as all-ones vectors, so nothing outside the evidence can reach any posterior.
    """
    xp = _xp(E)
    L = len(Rt)
    Rt = [xp.asarray(R) if xp is np else xp.as_tensor(R, dtype=E.dtype, device=E.device) for R in Rt]
    prior = xp.asarray(prior) if xp is np else xp.as_tensor(prior, dtype=E.dtype, device=E.device)
    ins = [None] * (L + 1)
    c = _sum(E, -1)
    ins[L] = E / c
    loglik = xp.log(c).sum((1, 2))
    for l in range(L - 1, -1, -1):
        ch = ins[l + 1]
        N, K2, n = ch.shape
        lft, rgt = ch[:, 0::2], ch[:, 1::2]                               # [N, K, n]
        outer = (lft[..., :, None] * rgt[..., None, :]).reshape(N, K2 // 2, n * n)
        x = outer @ Rt[l].reshape(Rt[l].shape[0], n * n).T                # [N, K, n_l]
        c = _sum(x, -1)
        ins[l] = x / c
        loglik = loglik + xp.log(c).sum((1, 2))
    root = ins[0][:, 0] * prior
    loglik = loglik + xp.log(root.sum(-1))
    out = [None] * (L + 1)
    out[0] = (prior / prior.sum())[None, None].expand(ins[0].shape) if xp is not np else \
        np.broadcast_to(prior / prior.sum(), ins[0].shape)
    for l in range(L):
        N, K, nl = out[l].shape
        n = ins[l + 1].shape[-1]
        M = (out[l] @ Rt[l].reshape(nl, n * n)).reshape(N, K, n, n)        # sum_z out(z) P(zL, zR | z)
        lft, rgt = ins[l + 1][:, 0::2], ins[l + 1][:, 1::2]
        oL = (M @ rgt[..., :, None])[..., 0]                               # [N, K, n]: sum_zR M[zL, zR] in_R(zR)
        oR = (lft[..., None, :] @ M)[..., 0, :]                            # sum_zL in_L(zL) M[zL, zR]
        o = xp.stack([oL, oR], 2).reshape(N, 2 * K, n)
        out[l + 1] = o / _sum(o, -1)
    post = []
    for l in range(L + 1):
        q = ins[l] * out[l]
        post.append(q / _sum(q, -1))
    return post, loglik


def onehot_evidence(states, n, xp=np, dtype=None):
    """Leaf states [N, T] -> evidence [N, T, n]."""
    if xp is np:
        return np.eye(n)[states]
    import torch
    return torch.nn.functional.one_hot(states, n).to(dtype or torch.float64)


def prefix_evidence(E, ctx="full", L=None):
    """Build the evidence for predicting leaf i from its causally available context, for every i = 0..T-1.

    E [N, T, n] full evidence -> [N, T, T, n] where row i observes leaf j iff j < i and (for ctx = h, an int)
    j lies in the same height-h subtree as leaf i (j >> h == i >> h). Leaf i itself and every later leaf get ones.
    """
    xp = _xp(E)
    N, T, n = E.shape
    i = np.arange(T)[:, None]; j = np.arange(T)[None, :]
    obs = j < i
    if ctx != "full":
        obs &= (j >> ctx) == (i >> ctx)
    obs = obs if xp is np else xp.as_tensor(obs, device=E.device)
    return xp.where(obs[None, :, :, None], E[:, None], xp.ones_like(E)[:, None])


def prefix_posteriors(G, states, ctx="full", chunk=256, xp=np, dtype=None):
    """For every sequence and position i, the exact posteriors of leaf i's ancestors given the context of leaf i.

    states [N, T] leaf states. Returns post [N, T, L+1, ...] as a list over height h = 0..L of arrays
    [N, T, n_{L-h}]: post[h][:, i] = P(z of leaf i's height-h ancestor | context of leaf i). h = 0 is leaf i itself,
    i.e. the exact next-token distribution over leaf states.
    """
    L, T = G["L"], G["T"]
    n = G["Rt"][-1].shape[1]
    outs = [[] for _ in range(L + 1)]
    for s0 in range(0, len(states), chunk):
        st = states[s0:s0 + chunk]
        E = onehot_evidence(st, n, xp, dtype)
        Ep = prefix_evidence(E, ctx)                                      # [c, T, T, n]
        c = Ep.shape[0]
        post, _ = inside_outside(G["Rt"], G["prior"], Ep.reshape(c * T, T, n))
        ar = np.arange(T)
        if xp is not np:
            ar = xp.as_tensor(ar, device=st.device)
        for h in range(L + 1):
            pl = post[L - h].reshape(c, T, 2 ** (L - h), -1)
            outs[h].append(pl[:, ar, ar >> h])                             # leaf i's ancestor at depth L-h
    cat = np.concatenate if xp is np else xp.cat
    return [cat(o, 0) for o in outs]


def marg_sym(q, G):
    """Posterior over states [..., 2v] -> over symbols [..., v]."""
    return q.reshape(*q.shape[:-1], G["v"], 2).sum(-1)


def marg_attr(q):
    """Posterior over states [..., n] -> P(a = +1) [...]. Works for n = 2v (z = 2s + ia) and n = 2 (attr internal)."""
    return q[..., 1::2].sum(-1)


def loss_split(q_leaf, states, G):
    """Exact per-position next-token loss of predictor q_leaf [N, T, 2v] (over leaf states) on leaf states [N, T],
    split as -log q(s) - log q(a | s). Returns (joint, sym, attr), each [N, T], in nats."""
    xp = _xp(q_leaf)
    v = G["v"]
    s, ia = states // 2, states % 2
    qs = q_leaf.reshape(*q_leaf.shape[:-1], v, 2)
    take = lambda x, idx: xp.take_along_axis(x, idx[..., None], -1)[..., 0] if xp is np else \
        x.gather(-1, idx[..., None])[..., 0]
    q_s = take(qs.sum(-1), s)
    q_joint = take(q_leaf, states)
    sym = -xp.log(q_s)
    joint = -xp.log(q_joint)
    return joint, sym, joint - sym


def node_marginals(G):
    """Prior marginal of every node: list over depth of [2^l, n_l]."""
    marg = [G["prior"][None]]
    for R in G["Rt"]:
        pc = np.einsum("kz,zlr->klr", marg[-1], R)
        marg.append(np.stack([pc.sum(2), pc.sum(1)], 1).reshape(-1, R.shape[1]))
    return marg


def tree_distance(i, j, L):
    """Number of edges between leaves i and j: 2 x height of their lowest common ancestor."""
    h = 0
    while (i >> h) != (j >> h):
        h += 1
    return 2 * h


# ----------------------------------------------------------------------------------------------- brute force

def story_prob(G, states):
    """P(full latent assignment) by the generative story with explicit loops (no dense tensors).
    states: list over depth of length-2^l tuples of state indices (for 'attr' internal depths: ia)."""
    v, L, cond = G["v"], G["L"], G["cond"]
    K = attr_kernel(G["p"])
    if cond == "attr":
        P = 0.5
        for l in range(L):
            for k in range(2 ** l):
                ia = states[l][k]
                for c in (2 * k, 2 * k + 1):
                    zc = states[l + 1][c]
                    iac = zc if l < L - 1 else zc % 2
                    P *= K[ia, iac] * (1.0 / v if l == L - 1 else 1.0)
        return P
    P = 1.0 / (2 * v)
    for l in range(L):
        for k in range(2 ** l):
            s, ia = divmod(states[l][k], 2)
            zl, zr = states[l + 1][2 * k], states[l + 1][2 * k + 1]
            (sl, ial), (sr, iar) = divmod(zl, 2), divmod(zr, 2)
            w = np.exp(G["kappa"] * (2 * ia - 1) * G["g"][l][s]); w = w / w.sum()
            pr = sum(w[r] for r in range(G["m"]) if tuple(G["rules"][l][s, r]) == (sl, sr))
            P *= pr * K[ia, ial] * K[ia, iar]
            if P == 0:
                return 0.0
    return P


def brute_force_joint(G):
    """Enumerate every latent assignment of a tiny tree with the story probabilities.
    Returns (A [M, n_nodes] state of every node, nodes list of (depth, k), P [M]) over nonzero assignments."""
    L, v = G["L"], G["v"]
    nint = 2 if G["cond"] == "attr" else 2 * v
    sizes = [nint] * L + [2 * v]
    nodes = [(l, k) for l in range(L + 1) for k in range(2 ** l)]
    A, P = [], []
    for assign in itertools.product(*[range(sizes[l]) for l, _ in nodes]):
        st = [[] for _ in range(L + 1)]
        for (l, _), z in zip(nodes, assign):
            st[l].append(z)
        pr = story_prob(G, st)
        if pr > 0:
            A.append(assign); P.append(pr)
    return np.array(A), nodes, np.array(P)


def check_brute_force(cond, L=2, v=3, m=2, p=0.7, kappa=0.9, seed=0, n_test=40, verbose=True):
    """Message passing (joint, every ancestor posterior for every prefix, restricted contexts) vs enumeration."""
    G = make_grammar(cond, L, v, m, p, kappa, seed)
    T, n = G["T"], 2 * v
    A, nodes, P = brute_force_joint(G)
    assert abs(P.sum() - 1) < 1e-12
    col = {nd: c for c, nd in enumerate(nodes)}
    leaves = A[:, [col[(L, j)] for j in range(T)]]
    seqs, inv = np.unique(leaves, axis=0, return_inverse=True)
    Pseq = np.bincount(inv.ravel(), weights=P)
    _, ll = inside_outside(G["Rt"], G["prior"], onehot_evidence(seqs, n))
    err_joint = np.abs(np.exp(ll) - Pseq).max()
    assert err_joint < 1e-14, err_joint
    rng = np.random.default_rng(seed)
    test = seqs[rng.choice(len(seqs), n_test, p=Pseq)]
    max_err = 0.0
    for ctx in ["full"] + list(range(1, L)):
        post = prefix_posteriors(G, test, ctx=ctx)
        for si, sq in enumerate(test):
            for i in range(T):
                cl = [j for j in range(i) if ctx == "full" or (j >> ctx) == (i >> ctx)]
                keep = np.all(leaves[:, cl] == sq[cl], 1)
                for h in range(L + 1):
                    nz = post[h].shape[-1]
                    bf = np.bincount(A[keep, col[(L - h, i >> h)]], weights=P[keep], minlength=nz)
                    max_err = max(max_err, np.abs(bf / bf.sum() - post[h][si, i]).max())
    assert max_err < 1e-12, max_err
    if verbose:
        print(f"brute force {cond:8s} L={L} v={v} m={m} p={G['p']} kappa={G['kappa']}: {len(A)} assignments, "
              f"{len(seqs)} sequences, joint err {err_joint:.1e}; prefix posteriors of every ancestor ({n_test} "
              f"sequences, full + restricted ctx) err {max_err:.1e}")
    return G


def check_prefix_by_marginalisation(cond, L=3, v=2, m=2, p=0.6, kappa=1.2, seed=1):
    """Deeper tree: next-token prefix predictive vs P(x_<=i) / P(x_<i) obtained by summing full-sequence
    probabilities (the full-sequence joint is the quantity the L = 2 enumeration checked)."""
    G = make_grammar(cond, L, v, m, p, kappa, seed)
    T, n = G["T"], 2 * v
    seqs = np.array(list(itertools.product(range(n), repeat=T)))
    with np.errstate(divide="ignore", invalid="ignore"):              # zero-probability sequences give nan
        _, ll = inside_outside(G["Rt"], G["prior"], onehot_evidence(seqs, n))
    P = np.nan_to_num(np.exp(ll))
    assert abs(P.sum() - 1) < 1e-12
    rng = np.random.default_rng(0)
    test = seqs[rng.choice(len(seqs), 64, p=P)]
    post = prefix_posteriors(G, test)
    err = 0.0
    for si, sq in enumerate(test):
        for i in range(T):
            pref = np.all(seqs[:, :i] == sq[:i], 1)
            num = np.bincount(seqs[pref, i], weights=P[pref], minlength=n)
            err = max(err, np.abs(num / num.sum() - post[0][si, i]).max())
    assert err < 1e-12, err
    print(f"prefix predictive {cond:8s} L={L}: 64 sequences x {T} positions vs marginalised joint, max err {err:.1e}")


def check_sampler(cond, L=2, v=3, m=2, p=0.7, kappa=0.9, seed=2, N=400_000):
    """Story sampler and dense sampler frequencies over all leaf sequences vs exact P(sequence) (chi^2)."""
    G = make_grammar(cond, L, v, m, p, kappa, seed)
    n, T = 2 * v, G["T"]
    seqs = np.array(list(itertools.product(range(n), repeat=T)))
    with np.errstate(divide="ignore", invalid="ignore"):
        _, ll = inside_outside(G["Rt"], G["prior"], onehot_evidence(seqs, n))
    P = np.nan_to_num(np.exp(ll))
    idx = lambda x: (x * (n ** np.arange(T - 1, -1, -1))).sum(1)
    rng = np.random.default_rng(seed)
    res = []
    for name, x in (("story", sample_story(G, N, rng)[0]), ("dense", sample_dense(G["Rt"], G["prior"], N, rng))):
        emp = np.bincount(idx(x), minlength=n ** T)
        ok = N * P > 10
        assert emp[~ok].sum() <= max(20, 3 * N * P[~ok].sum() + 10), "mass where the model has little"
        chi2 = ((emp[ok] - N * P[ok]) ** 2 / (N * P[ok])).sum()
        dof = ok.sum() - 1
        assert chi2 < dof + 6 * math.sqrt(2 * dof), (name, chi2, dof)
        res.append(f"{name} chi2={chi2:.0f}/{dof}")
    print(f"sampler {cond:8s} L={L}: " + ", ".join(res) + f"  (N={N})")


def check_kappa0(L=3, v=4, m=2, p=0.7, seed=3):
    """kappa = 0 in the coupled code path gives exactly the independent generator: identical tensors, and the
    tensor equals the product of an RHM symbol tensor and the attribute broadcast kernel."""
    Gc = make_grammar("coupled", L, v, m, p, 0.0, seed)
    Gi = make_grammar("indep", L, v, m, p, 5.0, seed)                 # kappa forced to 0 for indep
    K = attr_kernel(p)
    for l in range(L):
        assert np.array_equal(Gc["Rt"][l], Gi["Rt"][l])
        S = np.zeros((v, v, v))
        for s in range(v):
            for r in range(m):
                S[s, Gi["rules"][l][s, r][0], Gi["rules"][l][s, r][1]] += 1.0 / m
        prod = np.einsum("sxy,aij->saxiyj", S, K[:, :, None] * K[:, None, :]).reshape(2 * v, 2 * v, 2 * v)
        assert np.allclose(Gi["Rt"][l], prod, atol=1e-15)
    # and the story samplers produce the same sequence distribution: compare joint leaf-state frequencies
    rng1, rng2 = np.random.default_rng(9), np.random.default_rng(9)
    x1 = sample_story(Gc, 20000, rng1)[0]; x2 = sample_story(Gi, 20000, rng2)[0]
    assert np.array_equal(x1, x2), "same seed, kappa = 0: coupled and independent story samplers should agree"
    print(f"kappa=0: coupled tensors == independent tensors == RHM (x) broadcast kernel; story samples identical")


def check_sign_correlation(cond, L=5, v=8, m=4, p=0.8, kappa=1.5, seed=4, N=200_000):
    """E[a_i a_j] = p^d(i,j): exactly (attribute-only evidence at leaf i, posterior at leaf j) and by sampling."""
    G = make_grammar(cond, L, v, m, p, kappa, seed)
    T, n = G["T"], G["Rt"][-1].shape[1]
    la = leaf_attr(G)
    err = 0.0
    for i in range(T):
        E = np.ones((1, T, n)); E[0, i] = (la > 0)                    # observe a_i = +1 only
        post, _ = inside_outside(G["Rt"], G["prior"], E)
        Ea = post[L][0] @ la                                            # E[a_j | a_i = +1] = E[a_i a_j]
        target = np.array([G["p"] ** tree_distance(i, j, L) for j in range(T)])
        err = max(err, np.abs(Ea - target).max())
    assert err < 1e-12, err
    x = sample_story(G, N, np.random.default_rng(seed))[0]
    a = la[x]
    C = (a.T @ a) / N
    D = np.array([[tree_distance(i, j, L) for j in range(T)] for i in range(T)])
    z = (C - G["p"] ** D) / np.sqrt(np.maximum(1 - (G["p"] ** D) ** 2, 1e-12) / N)
    np.fill_diagonal(z, 0)
    by_d = {d: C[D == d].mean() for d in sorted(set(D.ravel())) if d > 0}
    assert np.abs(z).max() < 5.5, np.abs(z).max()
    print(f"sign correlation {cond:8s}: exact |E[a_i a_j]-p^d| <= {err:.1e}; sampled max|z| = {np.abs(z).max():.2f}; "
          + " ".join(f"d={d}:{c:.3f}({G['p'] ** d:.3f})" for d, c in by_d.items()))


def check_split_factorises(L=4, v=6, m=2, p=0.75, seed=5, N=300):
    """In the independent hybrid the exact symbol part equals the Bayes loss of a symbol-only RHM on the symbol
    sequence, and the attribute part equals the Bayes loss of an attribute-only tree on the attribute sequence."""
    G = make_grammar("indep", L, v, m, p, 0.0, seed)
    x = sample_story(G, N, np.random.default_rng(seed))[0]
    q = prefix_posteriors(G, x)[0]
    joint, sym, attr = loss_split(q, x, G)
    assert np.allclose(joint, sym + attr)
    # symbol-only tree: states = symbols
    Rs = []
    for l in range(L):
        S = np.zeros((v, v, v))
        for s in range(v):
            for r in range(m):
                S[s, G["rules"][l][s, r][0], G["rules"][l][s, r][1]] += 1.0 / m
        Rs.append(S)
    Gs = dict(G, Rt=Rs, prior=np.full(v, 1.0 / v))
    qs = prefix_posteriors(Gs, x // 2)[0]
    sym_ref = -np.log(np.take_along_axis(qs, (x // 2)[..., None], -1)[..., 0])
    K = attr_kernel(p)
    Ga = dict(G, Rt=[K[:, :, None] * K[:, None, :]] * L, prior=np.full(2, 0.5))
    qa = prefix_posteriors(Ga, x % 2)[0]
    attr_ref = -np.log(np.take_along_axis(qa, (x % 2)[..., None], -1)[..., 0])
    e1, e2 = np.abs(sym - sym_ref).max(), np.abs(attr - attr_ref).max()
    assert e1 < 1e-10 and e2 < 1e-10, (e1, e2)
    print(f"loss split (indep): symbol part == symbol-only RHM Bayes (err {e1:.1e}), attribute part == "
          f"attribute-only tree Bayes (err {e2:.1e}); joint = sym + attr")


def check_no_leak(L=4, v=6, m=2, p=0.8, kappa=1.0, seed=6, N=50):
    """Prefix posteriors at position i are unchanged when the leaves at and after i are replaced."""
    G = make_grammar("coupled", L, v, m, p, kappa, seed)
    rng = np.random.default_rng(seed)
    x = sample_story(G, N, rng)[0]; y = sample_story(G, N, rng)[0]
    px = prefix_posteriors(G, x)
    err = 0.0
    for i in range(G["T"]):
        xi = x.copy(); xi[:, i:] = y[:, i:]
        with np.errstate(divide="ignore", invalid="ignore"):          # rows > i see an impossible splice
            pi = prefix_posteriors(G, xi)
        err = max(err, max(np.abs(px[h][:, i] - pi[h][:, i]).max() for h in range(L + 1)))
    assert err == 0.0, err
    print(f"no leak: replacing leaves >= i leaves every height's posterior at position i bit-identical")


if __name__ == "__main__":
    for cond in CONDITIONS:
        check_brute_force(cond)
    for cond in CONDITIONS:
        check_prefix_by_marginalisation(cond)
    for cond in CONDITIONS:
        check_sampler(cond)
    check_kappa0()
    for cond in ("attr", "indep", "coupled"):
        check_sign_correlation(cond)
    check_split_factorises()
    check_no_leak()
