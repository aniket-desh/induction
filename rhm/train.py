"""Train a pack of causal transformers on hybrid-RHM conditions with paired arms, measuring at log-spaced checkpoints.

One pack = one (grammar draw, training seed). Every run in it starts from the same initialisation; runs of one
condition see identical training sequences; `plain`, `attr`, `indep` and `indep07` are built from one symbol tree and
one attribute tree per sequence (indep = (s, a), plain = (s, fresh fair a), attr = (fresh uniform s, a)), so they are
paired on the latent they share. Each run is a slice of stacked weights [R, ...]; the loss is the sum over runs of
each run's mean cross-entropy and Adam is elementwise, so every run trains exactly as an independent model.

Model: learned token (2v + BOS) and position embeddings N(0, 0.02^2); pre-LN blocks, 4-head causal softmax attention
and 4d GELU MLP (bias-free), residual projections N(0, (0.02/sqrt(2 n_blocks))^2); final LN; untied head with bias
onto 2v logits. Input [BOS, X1..X31] -> targets X1..X32, loss averaged over all positions. Adam, constant lr.

Arms (feature added to the residual after the embedding at every position, through fixed orthonormal directions,
gain so that its per-coordinate RMS over positions 1..T-1 equals tau under the data distribution):
  A   none
  T   a(X_i), the true attribute of the input token                     (1 dim)
  Ts  sigma(s_i) a(X_i): attribute labels shuffled across symbols        (1 dim)
  P   E[a of leaf i's height-h ancestor | X_<=i], h = 1..L               (L dims, exact prefix posterior)
  Ps  P of another, independent sequence of the same buffer (derangement) (L dims)
  Pp  P computed with the pseudo-attribute sigma(s) a in place of a      (L dims)
  Y   one-hot symbol of the input token, centred                         (v dims)
  Ys  one-hot pseudo-symbol: (s,+) and (pi(s),-) share class s           (v dims)
Position i holds input X_i (leaf i-1); the posterior features at position i use leaves 0..i-1 only.

Measurements (see DESIGN.md section 4): exact loss split per position against Bayes and stage floors at every
checkpoint; at every `probe_every`-th checkpoint the probe suite: spectra, autocorrelation, linear probes of the exact
ancestor posteriors (information fraction F), held-out-symbol attribute decoding and offset analogies.
"""
import argparse, json, math, os, subprocess, time, zlib
import numpy as np
import torch
import torch.nn.functional as F
import hrhm

COND = {  # name -> (generator condition, p, kappa); p = None means the main --p
    "plain": ("plain", 0.0, 0.0), "attr": ("attr", None, 0.0), "indep": ("indep", None, 0.0),
    "indep07": ("indep", 0.7, 0.0), "coupled05": ("coupled", None, 0.5), "coupled1": ("coupled", None, 1.0),
    "coupled2": ("coupled", None, 2.0),
}
FEAT_DIM = {"A": 0, "T": 1, "Ts": 1, "P": None, "Ps": None, "Pp": None, "Y": None, "Ys": None}


def seed_of(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode()) & 0x7FFFFFFF


# ----------------------------------------------------------------------------------------------- data

class DenseSampler:
    """Top-down sampling from dense tensors Rt[l][z, zL, zR] with one global sorted CDF per depth."""

    def __init__(self, Rt, prior, device):
        self.levels, self.device = [], device
        for R in Rt:
            npar, n = R.shape[0], R.shape[1]
            cdf = torch.as_tensor(R.reshape(npar, n * n), dtype=torch.float64).cumsum(1)
            cdf[:, -1] = 1.0
            self.levels.append(((cdf + torch.arange(npar, dtype=torch.float64)[:, None]).reshape(-1).to(device), n))
        self.prior_cdf = torch.as_tensor(np.cumsum(prior), dtype=torch.float64, device=device)
        self.prior_cdf[-1] = 1.0

    def sample(self, N, gen):
        u = torch.rand(N, 1, generator=gen, device=self.device, dtype=torch.float64)
        z = torch.searchsorted(self.prior_cdf, u).clamp_(max=len(self.prior_cdf) - 1)
        for flat, n in self.levels:
            u = torch.rand(z.shape, generator=gen, device=self.device, dtype=torch.float64)
            idx = (torch.searchsorted(flat, z.double() + u) - z * n * n).clamp_(0, n * n - 1)
            z = torch.stack([idx // n, idx % n], -1).reshape(N, -1)
        return z


class Data:
    """Generates leaf-state batches [N, T] for every condition of the pack from shared trees."""

    def __init__(self, conds, Gs, p_main, v, L, device):
        self.conds, self.v, self.device = conds, v, device
        base = Gs[next(iter(Gs))]
        self.sym = DenseSampler(hrhm.symbol_tree(base)["Rt"], np.full(v, 1.0 / v), device)
        self.att = {}
        for c in conds:
            gc, p, _ = COND[c]
            if gc in ("attr", "indep"):
                pp = p_main if p is None else p
                if pp not in self.att:
                    t = hrhm.attr_tree(pp, L)
                    self.att[pp] = DenseSampler(t["Rt"], t["prior"], device)
        self.joint = {c: DenseSampler(Gs[c]["Rt"], Gs[c]["prior"], device) for c in conds if COND[c][0] == "coupled"}
        self.p_main = p_main

    def sample(self, N, gen):
        out, cache = {}, {}
        need_sym = any(COND[c][0] in ("plain", "indep") for c in self.conds)
        S = self.sym.sample(N, gen) if need_sym else None
        A = {pp: s.sample(N, gen) for pp, s in self.att.items()}
        T = 2 ** len(self.sym.levels)
        for c in self.conds:
            gc, p, _ = COND[c]
            pp = self.p_main if p is None else p
            if gc == "plain":
                out[c] = 2 * S + torch.randint(2, (N, T), generator=gen, device=self.device)
            elif gc == "attr":
                out[c] = 2 * torch.randint(self.v, (N, T), generator=gen, device=self.device) + A[pp]
            elif gc == "indep":
                out[c] = 2 * S + A[pp]
            else:
                out[c] = self.joint[c].sample(N, gen)
        return out


# ----------------------------------------------------------------------------------------------- features

class Features:
    """Low-dimensional feature vectors phi [N, T, k] per arm for a batch of leaf states of one condition."""

    def __init__(self, G, cond, p_main, device, dtype=torch.float32):
        self.G, self.cond, self.device, self.dtype = G, cond, device, dtype
        self.v, self.L, self.T = G["v"], G["L"], G["T"]
        self.sigma = torch.as_tensor(G["sigma"], device=device)                 # +-1 per symbol
        rng = np.random.default_rng(seed_of("derangement", G["seed"]))
        while True:
            pi = rng.permutation(self.v)
            if not np.any(pi == np.arange(self.v)):
                break
        self.pi = torch.as_tensor(pi, device=device)
        gc, p, _ = COND[cond]
        self.atree = hrhm.attr_tree(p_main if p is None else p, self.L) if gc in ("indep", "attr") else None

    def _shift(self, x):                       # token feature of leaf i-1 at position i; zero at BOS
        return torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], 1)

    def posterior_mu(self, z, pseudo=False):
        """[N, T, L]: E[a of leaf i's height-h ancestor | leaves < i], h = 1..L (pseudo: with sigma(s) a).
        TF32 is switched off here: its 10-bit mantissa gives ~3e-4 errors in the float32 posteriors."""
        tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            return self._posterior_mu(z, pseudo)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32

    def _posterior_mu(self, z, pseudo):
        s, ia = z // 2, z % 2
        if pseudo:
            ia = torch.where(self.sigma[s] > 0, ia, 1 - ia)
        if self.atree is not None:                                              # indep/attr: attributes alone suffice
            post = hrhm.prefix_posteriors(self.atree, ia, chunk=512, xp=torch, dtype=self.dtype)
            return torch.stack([2 * post[h][..., 1] - 1 for h in range(1, self.L + 1)], -1)
        post = hrhm.prefix_posteriors(self.G, 2 * s + ia, chunk=256, xp=torch, dtype=self.dtype)
        return torch.stack([2 * hrhm.marg_attr(post[h]) - 1 for h in range(1, self.L + 1)], -1)

    def compute(self, z, arms, gen=None):
        """Returns {arm: phi [N, T, k]} for the requested arms (A excluded)."""
        s, ia = z // 2, z % 2
        a = (2 * ia - 1).to(self.dtype)
        out = {}
        if "T" in arms:
            out["T"] = self._shift(a)[..., None]
        if "Ts" in arms:
            out["Ts"] = self._shift(a * self.sigma[s].to(self.dtype))[..., None]
        if "P" in arms or "Ps" in arms:
            mu = self.posterior_mu(z)
            if "P" in arms:
                out["P"] = mu
            if "Ps" in arms:                                                    # another sequence's posterior
                N = len(z)
                perm = (torch.arange(N, device=z.device) + 1 + torch.randint(N - 1, (1,), generator=gen,
                                                                               device=z.device)) % N
                out["Ps"] = mu[perm]
        if "Pp" in arms:
            out["Pp"] = self.posterior_mu(z, pseudo=True)
        if "Y" in arms:
            out["Y"] = self._shift(F.one_hot(s, self.v).to(self.dtype) - 1.0 / self.v)
        if "Ys" in arms:
            st = torch.where(ia == 1, s, self.pi[s])
            out["Ys"] = self._shift(F.one_hot(st, self.v).to(self.dtype) - 1.0 / self.v)
        return out


# ----------------------------------------------------------------------------------------------- model

def init_params(n_in, n_out, T, d, n_blocks, seed):
    g = torch.Generator().manual_seed(seed)
    rn = lambda *s, std=0.02: torch.randn(*s, generator=g) * std
    p = {"tok": rn(n_in, d), "pos": rn(T, d), "lnf_w": torch.ones(d), "lnf_b": torch.zeros(d),
         "head_w": rn(d, n_out), "head_b": torch.zeros(n_out)}
    sr = 0.02 / math.sqrt(2 * n_blocks)
    for i in range(n_blocks):
        p |= {f"{i}.ln1_w": torch.ones(d), f"{i}.ln1_b": torch.zeros(d), f"{i}.ln2_w": torch.ones(d),
              f"{i}.ln2_b": torch.zeros(d), f"{i}.wqkv": rn(d, 3 * d), f"{i}.wo": rn(d, d, std=sr),
              f"{i}.w1": rn(d, 4 * d), f"{i}.w2": rn(4 * d, d, std=sr)}
    return p


def ln(x, w, b):
    return F.layer_norm(x, x.shape[-1:]) * w[:, None] + b[:, None]


def forward(p, x, feat, n_blocks, n_heads, want_resid=False):
    """x [R, B, T] long, feat [R, B*T, d] or None -> logits [R, B*T, n_out] (and residuals per layer)."""
    R, B, T = x.shape
    d = p["tok"].shape[-1]
    dh = d // n_heads
    h = torch.gather(p["tok"], 1, x.reshape(R, B * T, 1).expand(-1, -1, d)) + p["pos"][:, :T].repeat(1, B, 1)
    if feat is not None:
        h = h + feat
    resid = [h] if want_resid else None
    for i in range(n_blocks):
        a = ln(h, p[f"{i}.ln1_w"], p[f"{i}.ln1_b"])
        qkv = torch.bmm(a, p[f"{i}.wqkv"]).view(R, B, T, 3, n_heads, dh).permute(3, 0, 1, 4, 2, 5)
        q, k, v = (t.reshape(R * B, n_heads, T, dh) for t in qkv)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        o = o.view(R, B, n_heads, T, dh).permute(0, 1, 3, 2, 4).reshape(R, B * T, d)
        h = h + torch.bmm(o, p[f"{i}.wo"])
        a = ln(h, p[f"{i}.ln2_w"], p[f"{i}.ln2_b"])
        h = h + torch.bmm(F.gelu(torch.bmm(a, p[f"{i}.w1"])), p[f"{i}.w2"])
        if want_resid:
            resid.append(h)
    logits = torch.baddbmm(p["head_b"][:, None], ln(h, p["lnf_w"], p["lnf_b"]), p["head_w"])
    return logits, resid


# ----------------------------------------------------------------------------------------------- probes

def _probe_loss(W, b, X, Ybin, Ycat, m, wsum, lam):
    """Summed probe loss over layers and heads: weighted soft-target BCE for the binary heads, soft-target CE for
    the categorical heads, L2 on W. W [Ly, d, nb + nc*v], Ycat [N, nc, v]."""
    Ly, N, _ = X.shape
    nb, nc, v = Ybin.shape[1], Ycat.shape[1], Ycat.shape[2]
    Z = torch.baddbmm(b, X, W)
    zb, zc = Z[..., :nb], Z[..., nb:].reshape(Ly, N, nc, v)
    lb = (F.binary_cross_entropy_with_logits(zb, Ybin.expand(Ly, -1, -1), reduction="none") * m).sum(1) / wsum
    lc = -(Ycat * torch.log_softmax(zc, -1)).sum(-1).mean(1)                    # [Ly, nc]
    return lb.sum() + lc.sum() + lam * (W ** 2).sum()


_probe_loss_c = torch.compile(_probe_loss)   # fuses the elementwise work; same expression


def fit_probes(Xtr, Ytr_bin, Ytr_cat, mtr, steps, v, lam=1e-3, lr=0.02, compiled=None):
    """Batched linear probes over layers. X [Ly, N, d] (standardised); Y_bin [N, nb] soft targets in [0, 1];
    Y_cat [N, nc, v] soft targets; m [N, nb] sample weights for the binary heads (held-out-symbol masks).
    Returns a function giving predicted (P(+) [Ly, N, nb], softmax [Ly, N, nc, v]) on new X."""
    Ly, N, d = Xtr.shape
    nb, nc = Ytr_bin.shape[1], Ytr_cat.shape[1]
    k = nb + nc * v
    W = torch.zeros(Ly, d, k, device=Xtr.device, requires_grad=True)
    b = torch.zeros(Ly, 1, k, device=Xtr.device, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr, fused=Xtr.is_cuda)
    wsum = mtr.sum(0).clamp_min(1)
    if compiled is None:
        compiled = Xtr.is_cuda and not os.environ.get("NOCOMPILE")
    loss_fn = _probe_loss_c if compiled else _probe_loss
    for _ in range(steps):
        loss = loss_fn(W, b, Xtr, Ytr_bin, Ytr_cat, mtr, wsum, lam)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    W, b = W.detach(), b.detach()

    def predict(X):
        Z = torch.baddbmm(b, X, W)
        return torch.sigmoid(Z[..., :nb]), torch.softmax(Z[..., nb:].reshape(*Z.shape[:2], nc, v), -1)
    return predict


def xent_bin(q, phat):
    phat = phat.clamp(1e-7, 1 - 1e-7)
    return -(q * torch.log(phat) + (1 - q) * torch.log(1 - phat))


def xent_cat(q, phat):
    return -(q * torch.log(phat.clamp_min(1e-12))).sum(-1)


def spectrum_stats(X):
    """X [N, d] centred. Eigenvalues of the covariance (float64), participation ratio, entropy rank."""
    C = (X.double().T @ X.double()) / (len(X) - 1)
    lam = torch.linalg.eigvalsh(C).clamp_min(0).flip(0)
    tot = lam.sum()
    pk = lam / tot
    pr = tot ** 2 / (lam ** 2).sum()
    er = torch.exp(-(pk[pk > 0] * torch.log(pk[pk > 0])).sum())
    return lam.float(), torch.stack([pr, er, tot, pk[:1].sum(), pk[:5].sum(), pk[:10].sum()]).float()


def analogy_stats(mu, sym_of_tok, attr_of_tok, halves):
    """mu [2v, d] class means by input token. Offset consistency and held-out analogy accuracy for the attribute
    labelling attr_of_tok (+-1 per token). Returns [consistency, analogy accuracy]."""
    v = len(halves[0]) + len(halves[1])
    tok_plus = torch.empty(v, dtype=torch.long); tok_minus = torch.empty(v, dtype=torch.long)
    for t in range(len(mu)):
        (tok_plus if attr_of_tok[t] > 0 else tok_minus)[sym_of_tok[t]] = t
    off = mu[tok_plus] - mu[tok_minus]                                           # [v, d]
    on = F.normalize(off, dim=-1)
    cos = on @ on.T
    cons = (cos.sum() - cos.diagonal().sum()) / (v * (v - 1))
    hits, n = 0, 0
    for tr, te in (halves, halves[::-1]):
        ob = off[tr].mean(0)
        for s in te:
            for src, dst, sgn in ((tok_plus[s], tok_minus[s], -1), (tok_minus[s], tok_plus[s], 1)):
                pred = mu[src] + sgn * ob
                dist = torch.linalg.norm(mu - pred, dim=-1)
                dist[src] = float("inf")
                hits += int(dist.argmin() == dst); n += 1
    return torch.tensor([cons.item(), hits / n])


# ----------------------------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v", type=int, default=16); ap.add_argument("--m", type=int, default=4)
    ap.add_argument("--L", type=int, default=5); ap.add_argument("--p", type=float, default=0.9)
    ap.add_argument("--grammar", type=int, required=True); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--runs", required=True, help="comma list of cond:arm, e.g. indep:A,indep:T,plain:A")
    ap.add_argument("--blocks", type=int, default=4); ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--heads", type=int, default=4); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=128); ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--max_steps", type=int, default=100_000)
    ap.add_argument("--evals_per_decade", type=int, default=20); ap.add_argument("--probe_every", type=int, default=2)
    ap.add_argument("--n_eval", type=int, default=8192); ap.add_argument("--n_probe", type=int, default=4096)
    ap.add_argument("--probe_steps", type=int, default=500)
    ap.add_argument("--probe_steps2", type=int, default=0, help=">0: also refit with this many steps (convergence)")
    ap.add_argument("--buf_steps", type=int, default=64)
    ap.add_argument("--max_hours", type=float, default=0, help=">0: stop (saving) after this wall time")
    ap.add_argument("--ckpt_dir", default="")
    ap.add_argument("--out", default="/tmp/rhm_check", help="output path prefix (unused with --check)")
    ap.add_argument("--check", action="store_true", help="run the worker-side exact checks and exit")
    ap.add_argument("--bench", type=int, default=0)
    ap.add_argument("--profile", action="store_true", help="with --bench: print the top CUDA kernels of the timed steps")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    runs = []                                            # "cond:arm" or "cond:arm@tau" (per-run feature RMS)
    for item in a.runs.split(","):
        c, _, rest = item.partition(":")
        arm, _, t = rest.partition("@")
        runs.append(dict(cond=c, arm=arm, tau=float(t) if t else a.tau, label=item))
    conds = list(dict.fromkeys(r["cond"] for r in runs))
    R, v, L, T, d = len(runs), a.v, a.L, 2 ** a.L, a.d
    n_tok, BOS = 2 * v, 2 * v
    gseed = seed_of("grammar", v, a.m, L, a.grammar)
    Gs = {}
    for c in conds:
        gc, p, kappa = COND[c]
        Gs[c] = hrhm.make_grammar(gc, L, v, a.m, a.p if p is None else p, kappa, gseed)
    G0 = Gs[conds[0]]
    tok_of_state = torch.as_tensor(G0["tok_of_state"], device=dev)
    for c in conds:                                     # one bijection, rule set and sigma per grammar draw
        assert np.array_equal(Gs[c]["tok_of_state"], G0["tok_of_state"])
    feats = {c: Features(Gs[c], c, a.p, dev) for c in conds}
    arms_of = {c: sorted({r["arm"] for r in runs if r["cond"] == c and r["arm"] != "A"}) for c in conds}
    kdim = {"T": 1, "Ts": 1, "P": L, "Ps": L, "Pp": L, "Y": v, "Ys": v}
    kmax = max([kdim[r["arm"]] for r in runs if r["arm"] != "A"] + [1])
    data = Data(conds, Gs, a.p, v, L, dev)

    def to_inputs(z):                                    # leaf states [N, T] -> input tokens, targets
        tok = tok_of_state[z]
        inp = torch.cat([torch.full_like(tok[:, :1], BOS), tok[:, :-1]], 1)
        return inp, tok

    # ---- worker-side exact checks
    def checks():
        msgs = []
        gen = torch.Generator(device=dev).manual_seed(123)
        if dev.type == "cuda":                    # compiled probe loss == eager probe loss (same fits)
            Xc = torch.randn(3, 4096, d, device=dev, generator=gen)
            Yb_ = torch.rand(4096, L + 2, device=dev, generator=gen)
            Yc_ = torch.softmax(3 * torch.randn(4096, L, v, device=dev, generator=gen), -1)
            m_ = (torch.rand(4096, L + 2, device=dev, generator=gen) > 0.3).float()
            pe = fit_probes(Xc, Yb_, Yc_, m_, 300, v, compiled=False)(Xc)
            pc = fit_probes(Xc, Yb_, Yc_, m_, 300, v, compiled=True)(Xc)
            e3 = max(float((pe[0] - pc[0]).abs().max()), float((pe[1] - pc[1]).abs().max()))
            # what the study reports is cross-entropy against the soft targets (F); require that to agree to 2e-4
            # nats (F resolution needed ~0.01 of denominators >= 0.05 nats); probabilities to 1e-2
            ce = lambda pr: (xent_bin(Yb_, pr[0]).double().mean((0, 1)).sum()             # mean over layers and
                             + xent_cat(Yc_, pr[1]).double().mean((0, 1)).sum()).item()   # samples, sum over heads
            e4 = abs(ce(pe) - ce(pc)) / (2 * L + 2)
            assert e3 < 1e-2 and e4 < 2e-4, ("compiled probe", e3, e4)
            msgs.append(f"compiled probe fit == eager fit: max prob diff {e3:.1e}, mean CE diff per head {e4:.1e} nats")
        for c in conds:
            G = Gs[c]
            z = data.sample(64, gen)[c]
            zn = z.cpu().numpy()
            pt = hrhm.prefix_posteriors(G, z, chunk=16, xp=torch, dtype=torch.float64)
            pn = hrhm.prefix_posteriors(G, zn, chunk=16)
            err = max(float((pt[h].cpu() - torch.as_tensor(pn[h])).abs().max()) for h in range(L + 1))
            assert err < 1e-10, (c, err)
            msgs.append(f"{c}: torch==numpy posteriors err {err:.1e}")
            if arms_of[c] and any(x in arms_of[c] for x in ("P", "Pp")):
                ft = feats[c]
                mu32 = ft.posterior_mu(z)
                if COND[c][0] == "coupled":
                    ref = torch.stack([2 * hrhm.marg_attr(pt[h]) - 1 for h in range(1, L + 1)], -1)
                else:                                     # shortcut via the attribute tree vs the joint model
                    ref = torch.stack([2 * torch.as_tensor(hrhm.marg_attr(pn[h]), device=dev) - 1
                                       for h in range(1, L + 1)], -1)
                e2 = float((mu32.double() - ref).abs().max())
                assert e2 < 1e-4, (c, e2)
                # no leak: replace leaves >= i, the feature at position i must not change
                z2 = data.sample(64, gen)[c]
                worst = 0.0
                for i in range(T):
                    zi = z.clone(); zi[:, i:] = z2[:, i:]
                    with np.errstate(all="ignore"):
                        mi = ft.posterior_mu(zi)
                    worst = max(worst, float((mi[:, i] - mu32[:, i]).abs().max()))
                assert worst == 0.0, (c, worst)
                msgs.append(f"{c}: P feature == joint posterior (err {e2:.1e}), unchanged by future leaves")
            if COND[c][0] in ("indep", "attr", "coupled") and COND[c][1] != 0.0:
                zz = data.sample(20000, gen)[c]
                aa = (2 * (zz % 2) - 1).double()
                Cm = (aa.T @ aa / len(aa)).cpu().numpy()
                pp = Gs[c]["p"]
                D = np.array([[hrhm.tree_distance(i, j, L) for j in range(T)] for i in range(T)])
                zsc = (Cm - pp ** D) / np.sqrt(np.maximum(1 - (pp ** D) ** 2, 1e-12) / len(aa))
                np.fill_diagonal(zsc, 0)
                msgs.append(f"{c}: sampled E[a_i a_j] vs p^d max|z| = {np.abs(zsc).max():.2f}")
                assert np.abs(zsc).max() < 5.5
        return msgs

    if a.check or not a.bench:               # every training pack starts with the exact checks; any failure stops it
        for mline in checks():
            print(mline, flush=True)
        if a.check:
            return

    # ---- evaluation set and exact quantities (float64)
    t_setup = time.time()
    ev = {}
    for c in conds:
        gc = COND[c][0]
        key = "shared" if gc in ("plain", "attr", "indep") else c        # paired eval sets for the shared trees
        egen = torch.Generator(device=dev).manual_seed(seed_of("eval", gseed, key))
        z = data.sample(a.n_eval, egen)[c] if key == c else None
        if key == "shared":
            if "shared" not in ev:
                ev["shared"] = data.sample(a.n_eval, egen)
            z = ev["shared"][c]
        G = Gs[c]
        floors = []
        for ctx in list(range(L)) + ["full"]:
            q = hrhm.prefix_posteriors(G, z, ctx=ctx, chunk=64, xp=torch, dtype=torch.float64)[0]
            j, s_, at = hrhm.loss_split(q, z, G)
            floors.append(torch.stack([j, s_, at], -1).float())                 # [N, T, 3]
        post = hrhm.prefix_posteriors(G, z[:a.n_probe], chunk=64, xp=torch, dtype=torch.float64)
        q_attr = torch.stack([hrhm.marg_attr(post[h]) for h in range(1, L + 1)], -1).float()   # [Np, T, L]
        if gc == "attr":
            q_sym = None
        else:
            q_sym = torch.stack([hrhm.marg_sym(post[h], G) for h in range(1, L + 1)], 2).float()  # [Np, T, L, v]
        ph = {arm: f for arm, f in feats[c].compute(z, arms_of[c], torch.Generator(device=dev).manual_seed(
            seed_of("evalshuf", gseed, c))).items()} if arms_of[c] else {}
        ev[c] = dict(z=z, floors=torch.stack(floors, 0), q_attr=q_attr, q_sym=q_sym, phi=ph)
    print(f"setup (eval sets, exact floors, probe targets): {time.time() - t_setup:.0f}s", flush=True)

    # ---- feature gains and projections (fixed per grammar)
    def proj(k, tag):
        M = torch.randn(d, k, generator=torch.Generator().manual_seed(seed_of("proj", gseed, d, tag)))
        return torch.linalg.qr(M)[0].T.contiguous()                             # [k, d], orthonormal rows
    Wfeat = torch.zeros(R, kmax, d)
    gain_info = []
    ggen = torch.Generator(device=dev).manual_seed(seed_of("gain", gseed))
    gz = data.sample(4096, ggen)
    for ri, r in enumerate(runs):
        if r["arm"] == "A":
            gain_info.append(None); continue
        k = kdim[r["arm"]]
        phi = feats[r["cond"]].compute(gz[r["cond"]], [r["arm"]], ggen)[r["arm"]]
        ms = float((phi[:, 1:] ** 2).sum(-1).mean())                           # E ||phi||^2 over positions 1..T-1
        g = r["tau"] * math.sqrt(d) / math.sqrt(ms)
        tag = {"T": "T", "Ts": "T", "P": "P", "Ps": "P", "Pp": "P", "Y": "Y", "Ys": "Y"}[r["arm"]]
        Wfeat[ri, :k] = g * proj(k, tag)
        gain_info.append(dict(gain=g, raw_rms=math.sqrt(ms / d)))
    Wfeat = Wfeat.to(dev)
    run_cond = [conds.index(r["cond"]) for r in runs]

    def build_feat(phis_by_cond, N):
        """phis_by_cond[c][arm] [N, T, k] -> [R, N*T, d] through each run's projection (zeros for A)."""
        Phi = torch.zeros(R, N * T, kmax, device=dev)
        for ri, r in enumerate(runs):
            if r["arm"] != "A":
                ph = phis_by_cond[r["cond"]][r["arm"]]
                Phi[ri, :, :ph.shape[-1]] = ph.reshape(N * T, -1)
        return torch.bmm(Phi, Wfeat)

    # ---- model and optimiser
    p0 = init_params(n_tok + 1, n_tok, T, d, a.blocks, seed_of("init", gseed, a.seed, a.blocks, d))
    params = {k: t[None].repeat(R, *[1] * t.dim()).to(dev).contiguous().requires_grad_() for k, t in p0.items()}
    n_params = sum(t.numel() for t in p0.values())
    opt = torch.optim.Adam(params.values(), lr=a.lr, betas=(0.9, 0.999), eps=1e-8, fused=dev.type == "cuda")
    fwd = torch.compile(forward) if dev.type == "cuda" and not os.environ.get("NOCOMPILE") else forward

    # ---- evaluation
    @torch.no_grad()
    def evaluate():
        """Per run and position: mean model loss split [R, T, 3] and mean excess over Bayes with its SE."""
        out = torch.zeros(R, T, 3, device=dev, dtype=torch.float64)
        ex = torch.zeros(R, 3, device=dev, dtype=torch.float64); ex2 = torch.zeros_like(ex)
        CH = 1024
        tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        for s0 in range(0, a.n_eval, CH):
            zs = {c: ev[c]["z"][s0:s0 + CH] for c in conds}
            n = len(zs[conds[0]])
            x = torch.stack([to_inputs(zs[r["cond"]])[0] for r in runs])
            ph = {c: {arm: f[s0:s0 + CH] for arm, f in ev[c]["phi"].items()} for c in conds}
            logits, _ = fwd(params, x, build_feat(ph, n), a.blocks, a.heads)
            lq = torch.log_softmax(logits.float(), -1).view(R, n, T, n_tok)
            for ri, r in enumerate(runs):
                z = zs[r["cond"]]
                q = lq[ri][..., tok_of_state].exp().double()                     # over leaf states
                j, s_, at = hrhm.loss_split(q, z, Gs[r["cond"]])
                L3 = torch.stack([j, s_, at], -1)
                out[ri] += L3.sum(0)
                e = (L3 - ev[r["cond"]]["floors"][-1][s0:s0 + CH].double()).mean(1)   # per-sequence excess
                ex[ri] += e.sum(0); ex2[ri] += (e ** 2).sum(0)
        torch.backends.cuda.matmul.allow_tf32 = tf32
        out /= a.n_eval
        m = ex / a.n_eval
        se = ((ex2 / a.n_eval - m ** 2).clamp_min(0) / a.n_eval).sqrt()
        return out.float().cpu(), m.float().cpu(), se.float().cpu()

    # ---- probe suite
    halves = None
    def probe_suite(do_refit2=True):
        nonlocal halves
        Np = a.n_probe
        ntr, nva = Np // 2, Np // 4
        Ly = a.blocks + 1
        res = dict(spec=torch.zeros(R, Ly, 6), eig=torch.zeros(R, Ly, d), acf=torch.zeros(R, Ly, T - 1, T - 1),
                   ce_val=torch.full((R, Ly, 2 * L + 2), float("nan")), ce_test=torch.full((R, Ly, 2 * L + 2), float("nan")),
                   ana=torch.zeros(R, Ly, 4))
        if a.probe_steps2:
            res["ce_test2"] = torch.full((R, Ly, 2 * L + 2), float("nan"))
        if halves is None:
            perm = np.random.default_rng(seed_of("halves", gseed)).permutation(v)
            halves = (perm[: v // 2].tolist(), perm[v // 2:].tolist())
        sym_of_tok = torch.as_tensor(hrhm.leaf_sym(G0)[G0["state_of_tok"]])
        attr_of_tok = torch.as_tensor(hrhm.leaf_attr(G0)[G0["state_of_tok"]])
        pseudo_of_tok = attr_of_tok * torch.as_tensor(G0["sigma"])[sym_of_tok]
        in_S1 = torch.zeros(v, dtype=torch.bool); in_S1[halves[0]] = True
        for ri, r in enumerate(runs):
            c = r["cond"]
            z = ev[c]["z"][:Np]
            with torch.no_grad():
                x = to_inputs(z)[0][None]
                ph = {c: {arm: f[:Np] for arm, f in ev[c]["phi"].items()}}
                feat = None
                if r["arm"] != "A":
                    Phi = torch.zeros(1, Np * T, kmax, device=dev)
                    f = ph[c][r["arm"]]
                    Phi[0, :, :f.shape[-1]] = f.reshape(Np * T, -1)
                    feat = torch.bmm(Phi, Wfeat[ri:ri + 1])
                pr = {k: t[ri:ri + 1] for k, t in params.items()}
                _, resid = forward(pr, x, feat, a.blocks, a.heads, want_resid=True)
                H = torch.stack([h.view(Np, T, d)[:, 1:] for h in resid])        # [Ly, Np, T-1, d], positions 1..31
            Hc = H - H.mean(1, keepdim=True)                                     # centre per position
            for l in range(Ly):
                lam, st = spectrum_stats(Hc[l].reshape(-1, d))
                res["eig"][ri, l], res["spec"][ri, l] = lam.cpu(), st.cpu()
                phi = Hc[l] / Hc[l].pow(2).sum(-1).mean().sqrt()
                res["acf"][ri, l] = torch.einsum("nid,njd->ij", phi, phi).cpu() / Np
            # class means by input token, offsets (true attribute and pseudo-attribute null)
            tokin = x[0, :, 1:]                                                  # [Np, T-1]
            for l in range(Ly):
                mu = torch.zeros(n_tok, d, device=dev).index_add_(0, tokin.reshape(-1), H[l].reshape(-1, d))
                cnt = torch.bincount(tokin.reshape(-1), minlength=n_tok + 1)[:n_tok].clamp_min(1)
                mu = (mu / cnt[:, None]).cpu()
                res["ana"][ri, l, :2] = analogy_stats(mu, sym_of_tok, attr_of_tok, halves)
                res["ana"][ri, l, 2:] = analogy_stats(mu, sym_of_tok, pseudo_of_tok, halves)
            # probes: targets at positions 1..31
            qa = ev[c]["q_attr"][:, 1:]                                          # [Np, T-1, L]
            qs = ev[c]["q_sym"][:, 1:] if ev[c]["q_sym"] is not None else torch.full((Np, T - 1, L, v), 1.0 / v, device=dev)
            tok_flat = tokin.reshape(-1).cpu()
            a_in = (attr_of_tok[tok_flat] > 0).float().to(dev)                  # attribute of the input token
            s1 = in_S1[sym_of_tok[tok_flat]].float().to(dev)
            Yb = torch.cat([qa.reshape(-1, L), a_in[:, None], a_in[:, None]], 1)  # L posterior heads + 2 held-out heads
            mask = torch.cat([torch.ones(len(a_in), L, device=dev), s1[:, None], 1 - s1[:, None]], 1)
            Yc = qs.reshape(-1, L, v)
            X = H.reshape(Ly, -1, d)
            n_tr, n_va = ntr * (T - 1), nva * (T - 1)
            mu_, sd_ = X[:, :n_tr].mean(1, keepdim=True), X[:, :n_tr].std(1, keepdim=True) + 1e-6
            Xs = (X - mu_) / sd_
            fits = [(a.probe_steps, (("ce_val", slice(n_tr, n_tr + n_va)), ("ce_test", slice(n_tr + n_va, None))))]
            if a.probe_steps2 and do_refit2:
                fits.append((a.probe_steps2, (("ce_test2", slice(n_tr + n_va, None)),)))
            for nsteps, targets in fits:
              with torch.enable_grad():
                pred = fit_probes(Xs[:, :n_tr], Yb[:n_tr], Yc[:n_tr], mask[:n_tr], nsteps, v)
              with torch.no_grad():
                for name, sl in targets:
                    pb, pc = pred(Xs[:, sl])
                    ceb = xent_bin(Yb[sl], pb)                                   # [Ly, n, L+2]
                    m = mask[sl]
                    # posterior heads: mean CE; held-out heads: accuracy on the *other* half
                    res[name][ri, :, :L] = ceb[..., :L].mean(1).cpu()
                    acc = ((pb[..., L:] > 0.5).float() == Yb[sl][:, L:]).float()
                    tst = 1 - m[:, L:]                                           # head L trained on S1 -> test S2
                    res[name][ri, :, L:L + 2] = ((acc * tst).sum(1) / tst.sum(0).clamp_min(1)).cpu()
                    if ev[c]["q_sym"] is not None:
                        res[name][ri, :, L + 2:] = xent_cat(Yc[sl], pc).mean(1).cpu()
        return res

    # reference CE values per condition (model-independent): exact, prior, token+position-only
    def reference_ce():
        Np = a.n_probe; ntr, nva = Np // 2, Np // 4
        out = {}
        for c in conds:
            z = ev[c]["z"][:Np]
            tokin = to_inputs(z)[0][:, 1:]
            qa = ev[c]["q_attr"][:, 1:]
            qs = ev[c]["q_sym"][:, 1:] if ev[c]["q_sym"] is not None else None
            r = {}
            for name, sl in (("val", slice(ntr, ntr + nva)), ("test", slice(ntr + nva, Np))):
                pri_a = qa[:ntr].mean(0, keepdim=True).expand_as(qa[sl])          # per-position prior
                ce_exact_a = xent_bin(qa[sl], qa[sl]).mean((0, 1))
                ce_prior_a = xent_bin(qa[sl], pri_a).mean((0, 1))
                key = tokin * (T - 1) + torch.arange(T - 1, device=dev)          # (token, position) cell
                nk = (n_tok + 1) * (T - 1)
                cnt = torch.bincount(key[:ntr].reshape(-1), minlength=nk).clamp_min(1)[:, None]
                tab_a = torch.zeros(nk, L, device=dev).index_add_(0, key[:ntr].reshape(-1), qa[:ntr].reshape(-1, L)) / cnt
                ce_tok_a = xent_bin(qa[sl], tab_a[key[sl]]).mean((0, 1))
                ent = dict(exact_a=ce_exact_a, prior_a=ce_prior_a, tok_a=ce_tok_a)
                if qs is not None:
                    pri_s = qs[:ntr].mean(0, keepdim=True).expand_as(qs[sl])
                    tab_s = torch.zeros(nk, L * v, device=dev).index_add_(0, key[:ntr].reshape(-1),
                                                                          qs[:ntr].reshape(-1, L * v)) / cnt
                    ent |= dict(exact_s=xent_cat(qs[sl], qs[sl]).mean((0, 1)), prior_s=xent_cat(qs[sl], pri_s).mean((0, 1)),
                                tok_s=xent_cat(qs[sl], tab_s[key[sl]].view(*qs[sl].shape)).mean((0, 1)))
                r[name] = {k: t.cpu().numpy().tolist() for k, t in ent.items()}
            out[c] = r
        return out

    # ---- schedule, buffers, bookkeeping
    k_max = math.ceil(a.evals_per_decade * math.log10(max(a.max_steps, 10)))
    grid = sorted({0} | {int(round(10 ** (k / a.evals_per_decade))) for k in range(k_max + 1)} | {a.max_steps})
    grid = [t for t in grid if t <= a.max_steps] if not a.bench else []
    probe_steps_set = {t for i, t in enumerate(grid) if i % a.probe_every == 0} | set(grid[-1:])
    ckpt_steps = {0} | {10 ** k for k in range(1, 8)} | set(grid[-1:])
    probe_steps_set |= {s for s in ckpt_steps if s in grid}
    gen = torch.Generator(device=dev).manual_seed(seed_of("data", gseed, a.seed))
    fgen = torch.Generator(device=dev).manual_seed(seed_of("featshuf", gseed, a.seed))
    meta = dict(vars(a), runs=runs, conds=conds, n_params=n_params, grammar_seed=gseed, gain=gain_info,
                floors={c: ev[c]["floors"].double().mean(1).cpu().numpy().tolist() for c in conds},   # [ctx, T, 3]
                reference_ce=reference_ce(), halves=None,
                gpu=torch.cuda.get_device_name() if dev.type == "cuda" else "cpu",
                code_commit=os.environ.get("CODE_COMMIT", ""), torch=torch.__version__)
    hist = dict(step=[], loss=[], excess=[], excess_se=[], train_loss=[], wall=[])
    phist = dict(pstep=[], spec=[], eig=[], acf=[], ce_val=[], ce_test=[], ana=[])
    if a.probe_steps2:
        phist["ce_test2"] = []
    run_loss = torch.zeros(R, device=dev); n_acc = 0

    def save():
        tmp = a.out + ".tmp.npz"
        arrs = {k: np.array(vv) for k, vv in hist.items()}
        arrs |= {k: (np.array(vv, dtype=np.float16) if k == "acf" else np.array(vv)) for k, vv in phist.items()}
        meta["halves"] = halves
        np.savez(tmp, **arrs, meta=json.dumps(meta))
        os.replace(tmp, a.out + ".npz")

    def train_step(x, y, feat):
        logits, _ = fwd(params, x, feat, a.blocks, a.heads)
        ce = F.cross_entropy(logits.reshape(-1, n_tok), y.reshape(-1), reduction="none").view(R, -1).mean(1)
        opt.zero_grad(set_to_none=True)
        ce.sum().backward()
        opt.step()
        run_loss.add_(ce.detach())

    buf, bpos, B = None, a.buf_steps, a.batch
    t0 = time.time(); gi = 0; step = 0
    while True:
        if gi < len(grid) and step == grid[gi]:
            Lr, exm, exse = evaluate()
            hist["step"].append(step); hist["loss"].append(Lr.numpy()); hist["excess"].append(exm.numpy())
            hist["excess_se"].append(exse.numpy()); hist["wall"].append(time.time() - t0)
            hist["train_loss"].append((run_loss / max(n_acc, 1)).cpu().numpy()); run_loss.zero_(); n_acc = 0
            # sanity bound: no part of the loss may beat Bayes by more than 5 SE (would mean leaked future tokens);
            # 5 rather than 3 SE because ~2000 checks per pack would otherwise give chance alarms near convergence
            viol = (exm[:, 1:] < -5 * exse[:, 1:] - 1e-4)
            if bool(viol.any()):
                meta["leak_alarm"] = dict(step=step, runs=[runs[i] for i in torch.nonzero(viol)[:, 0].tolist()])
                save()
                raise RuntimeError(f"loss below Bayes at step {step}: {meta['leak_alarm']}")
            if step in probe_steps_set:
                tp = time.time()
                res = probe_suite(do_refit2=step in ckpt_steps)   # convergence refit only at decades
                phist["pstep"].append(step)
                for k, vv in res.items():
                    phist[k].append(vv.numpy())
                meta.setdefault("probe_wall", []).append(time.time() - tp)
            if a.ckpt_dir and step in ckpt_steps:
                os.makedirs(a.ckpt_dir, exist_ok=True)
                torch.save({k: t.detach().half().cpu() for k, t in params.items()},
                           os.path.join(a.ckpt_dir, f"{os.path.basename(a.out)}_step{step}.pt"))
            save()
            gi += 1
            ex = exm[:, 1].numpy()
            prog = (f"step {step}/{a.max_steps} sym excess median {np.median(ex):.3f} max {ex.max():.3f} "
                    f"attr excess median {np.median(exm[:, 2].numpy()):.3f} {time.time() - t0:.0f}s")
            if gi % 5 == 0 or gi == len(grid):
                print(prog, flush=True)
                if os.environ.get("ORCH_PROGRESS"):                       # one line per pack, others kept
                    pf, tag = os.environ["ORCH_PROGRESS"], os.path.basename(a.out)
                    try:
                        lines = [l for l in open(pf).read().splitlines() if not l.startswith(tag + ":")]
                    except OSError:
                        lines = []
                    open(pf, "w").write("\n".join(lines + [f"{tag}: {prog}"]) + "\n")
            over = a.max_hours > 0 and (time.time() - t0) > a.max_hours * 3600
            if gi == len(grid) or over:
                meta["stopped_at"] = step; meta["wall_s"] = time.time() - t0; meta["hit_time_cap"] = bool(over)
                save()
                break
        if bpos == a.buf_steps:
            N = a.buf_steps * B
            zb = data.sample(N, gen)
            phb = {c: feats[c].compute(zb[c], arms_of[c], fgen) if arms_of[c] else {} for c in conds}
            xb = torch.stack([to_inputs(zb[r["cond"]])[0] for r in runs])        # [R, N, T]
            yb = torch.stack([to_inputs(zb[r["cond"]])[1] for r in runs])
            buf, bpos = (xb, yb, phb), 0
        xb, yb, phb = buf
        sl = slice(bpos * B, (bpos + 1) * B)
        feat = build_feat({c: {arm: f[sl] for arm, f in phb[c].items()} for c in conds}, B)
        train_step(xb[:, sl], yb[:, sl], feat)
        bpos += 1; n_acc += 1; step += 1
        if (a.max_hours > 0 and step % 1000 == 0 and gi < len(grid) and step != grid[gi]
                and time.time() - t0 > a.max_hours * 3600):
            grid = grid[:gi] + [step]                                            # evaluate, probe, save, stop
            probe_steps_set.add(step)
        if a.bench and step == 30:
            evaluate()                                                           # compile the eval shape untimed
            if a.profile:
                prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                          torch.profiler.ProfilerActivity.CUDA])
                prof.__enter__()
            torch.cuda.synchronize(); tb = time.time()
        if a.bench and step == 30 + a.bench:
            torch.cuda.synchronize()
            dt = (time.time() - tb) / a.bench
            if a.profile:
                prof.__exit__(None, None, None)
                print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25))
                print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=12))
            te = time.time(); evaluate(); torch.cuda.synchronize(); t_ev = time.time() - te
            tp = time.time(); probe_suite(); torch.cuda.synchronize(); t_pr = time.time() - tp
            print(json.dumps(dict(R=R, blocks=a.blocks, v=v, ms_per_step=1e3 * dt, us_per_run_step=1e6 * dt / R,
                                  eval_s=t_ev, probe_s=t_pr, mem_gb=torch.cuda.max_memory_allocated() / 1e9)))
            return


if __name__ == "__main__":
    main()
