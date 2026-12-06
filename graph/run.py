"""Per-node activation spectra for in-context graph tracing, as a function of the node's degree.

    python -m graph.run --model meta-llama/Llama-3.1-8B --out runs/graph-degree-pr --pilot     # checks + timing
    python -m graph.run --model meta-llama/Llama-3.1-8B --out runs/graph-degree-pr             # graphs 0..19

For each graph (24 words, 8 each with 2, 4 and 8 neighbours; data.py) the model reads `pairs` and `walk` sequences.
Rows are the residual-stream activations h (output of block l, before any final norm) at the positions of one node
in one role (first word of a pair, second word of a pair, walk step) inside one context window. For the n rows
x_1..x_n of a group, in float64,

    K = Xc Xc^T / (n - 1),  Xc = X - mean(X)        (n x n; same nonzero eigenvalues as the d x d covariance)
    PR = (sum lambda)^2 / sum lambda^2

The estimate is capped at n - 1 and grows with n, so every comparison between nodes uses the same n: rows of a
group are put in random order and the first n are used (n_small in every window, n_late in the last one, and the
nested sizes NS for a PR-against-n curve). Beside it, unbiased estimates of tr C and tr C^2 from disjoint
quadruples of rows (pythia.common.moment_estimators_meanfree) have no cap; they use the same n_late rows in the last
window and every row of the group in the earlier ones.

At the first word of a pair the model predicts one of the node's deg neighbours, so row-to-row changes in that
prediction alone can span up to deg - 1 directions. To separate this from the rest of the representation the last
window is also measured with the readout directions of the 24 node tokens removed: with W_U the unembedding rows of
the node tokens and gamma the final norm's weight, logit_i is proportional to (gamma * W_U[i]) . h, and rows are
projected onto the orthogonal complement of span{gamma * W_U[i]} (exact for the last block, a logit-lens
approximation for earlier ones).

Behaviour: p(next token in the current node's neighbours), from the softmax over the whole vocabulary.

One .npz per graph is written as soon as that graph is done, so a stopped run keeps every finished graph.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from pythia.common import moment_estimators_meanfree

from . import data

NS = (32, 64, 128, 256)                                  # PR-against-n curve in the last window
N_SMALL = 32
N_LATE = {"pairs_first": 384, "pairs_second": 96, "walk": 256}


def spectrum(X: torch.Tensor) -> torch.Tensor:
    """Descending eigenvalues (n,) of the covariance of the n rows of X (n, d); the last is 0 up to round-off."""
    X = X.double()
    Xc = X - X.mean(0)
    return torch.linalg.eigvalsh((Xc @ Xc.T / (len(X) - 1)).cpu()).flip(0).clamp_min(0)   # n x n on the CPU: faster for small n


def pr(lam: torch.Tensor) -> float:
    return float(lam.sum() ** 2 / (lam**2).sum())


def group_stats(H: torch.Tensor, node: np.ndarray, pos_unit: np.ndarray, edges, V: int, n_late: int, rng, Q=None) -> dict:
    """H: (R, L, d) rows; node, pos_unit: (R,) node index and position (in the units of `edges`) of each row.
    Q: (d, r) orthonormal basis of the readout directions to remove for `eig_late_proj`, or None."""
    L = H.shape[1]
    W = len(edges) - 1
    out = {"count": np.zeros((W, V), int), "eig_small": np.full((L, W, V, N_SMALL), np.nan, np.float32),
           "eig_late": np.full((L, V, n_late), np.nan, np.float32),
           "eig_late_proj": np.full((L, V, n_late), np.nan, np.float32), "pr_curve": np.full((L, V, len(NS)), np.nan),
           "t1": np.full((L, W, V), np.nan), "t2": np.full((L, W, V), np.nan)}
    win = np.searchsorted(edges, pos_unit, side="right") - 1
    for w in range(W):
        for v in range(V):
            rows = rng.permutation(np.flatnonzero((win == w) & (node == v)))     # random order: prefixes are subsamples
            out["count"][w, v] = len(rows)
            if len(rows) < 8:
                continue
            X = H[torch.as_tensor(rows, device=H.device)]                         # (r, L, d)
            m = n_late if (w == W - 1 and len(rows) >= n_late) else len(rows)      # rows for the moment estimates
            for l in range(L):
                out["t1"][l, w, v], out["t2"][l, w, v] = moment_estimators_meanfree(X[:m, l].double().cpu().numpy())
                if len(rows) >= N_SMALL:
                    out["eig_small"][l, w, v] = spectrum(X[:N_SMALL, l]).cpu().numpy()
                if w == W - 1:
                    if len(rows) >= n_late:
                        Xn = X[:n_late, l].double()
                        out["eig_late"][l, v] = spectrum(Xn).cpu().numpy()
                        if Q is not None:
                            out["eig_late_proj"][l, v] = spectrum(Xn - (Xn @ Q) @ Q.T).cpu().numpy()
                    for j, n in enumerate(NS):
                        if len(rows) >= n:
                            out["pr_curve"][l, v, j] = pr(spectrum(X[:n, l]))
    return out


@torch.inference_mode()
def forward(model, ids: np.ndarray, layers, node_ids: np.ndarray, extra_id: int | None, batch: int):
    """Hidden states at the chosen block outputs, (S, T, L, d) in the model's dtype, and log p over the node tokens
    (S, T, V) plus, if given, log p of one extra token (S, T)."""
    H, lp, lx = [], [], []
    nid = torch.as_tensor(node_ids, device=model.device)
    for i in range(0, len(ids), batch):
        out = model(torch.as_tensor(ids[i:i + batch], device=model.device), output_hidden_states=True)
        H.append(torch.stack([out.hidden_states[l + 1] for l in layers], 2))      # hidden_states[0] is the embedding
        for row in out.logits:                                                    # one sequence at a time: (T, vocab) float32
            logp = row.float().log_softmax(-1)
            lp.append(logp[:, nid].half().cpu())
            if extra_id is not None:
                lx.append(logp[:, extra_id].half().cpu())
        del out
    return torch.cat(H), torch.stack(lp).numpy(), (torch.stack(lx).numpy() if lx else None)


def neighbour_mass(logp_nodes: np.ndarray, cur: np.ndarray, A: np.ndarray) -> np.ndarray:
    """p(next token is a neighbour of the current node): logp_nodes (..., V), cur (...) node indices."""
    return (np.exp(logp_nodes.astype(np.float64)) * A[cur]).sum(-1)


@torch.no_grad()
def readout_basis(model, node_ids: np.ndarray) -> torch.Tensor:
    """(d, V) orthonormal basis of span{gamma * W_U[i]}: the directions the node tokens' logits read."""
    base = model.base_model
    norm = base.norm if hasattr(base, "norm") else base.final_layer_norm
    D = model.get_output_embeddings().weight[torch.as_tensor(node_ids, device=model.device)].double() * norm.weight.double()
    return torch.linalg.qr(D.T).Q


def run_graph(model, tok_info, A, node_ids, rng, a, layers, with_spectra=True, save_acts=None) -> dict:
    bos, nl = tok_info
    V = len(A)
    res = {"A": A, "node_ids": node_ids}
    Q = readout_basis(model, node_ids) if with_spectra else None
    # ---- pairs
    first, second = data.pairs_sequences(rng, A, a.pairs_seqs, a.n_pairs)
    H, lp, lnl = forward(model, data.pairs_tokens(first, second, node_ids, bos, nl), layers, node_ids, nl, a.batch)
    res.update(pairs_first=first.astype(np.int8), pairs_second=second.astype(np.int8),
               pairs_logp_first=lp[:, 1::3], pairs_logp_nl_second=lnl[:, 2::3])
    pair_idx = np.tile(np.arange(a.n_pairs), a.pairs_seqs)
    if with_spectra:
        for role, pos, node in (("pairs_first", slice(1, None, 3), first), ("pairs_second", slice(2, None, 3), second)):
            Hr = H[:, pos].reshape(-1, len(layers), H.shape[-1])
            st = group_stats(Hr, node.ravel(), pair_idx, data.window_edges(a.n_pairs), V, N_LATE[role], rng, Q)
            res.update({f"{role}/{k}": v for k, v in st.items()})
            if save_acts:
                np.save(f"{save_acts}_{role}.npy", Hr[:, layers.index(a.primary_layer)].half().cpu().numpy())
    del H
    # ---- walk
    walk = data.walk_sequences(rng, A, a.walk_seqs, a.walk_len)
    H, lp, _ = forward(model, data.walk_tokens(walk, node_ids, bos), layers, node_ids, None, a.batch)
    res.update(walk=walk.astype(np.int8), walk_logp=lp[:, 1:])
    if with_spectra:
        Hr = H[:, 1:].reshape(-1, len(layers), H.shape[-1])
        st = group_stats(Hr, walk.ravel(), np.tile(np.arange(a.walk_len), a.walk_seqs), data.window_edges(a.walk_len), V,
                         N_LATE["walk"], rng, Q)
        res.update({f"walk/{k}": v for k, v in st.items()})
        if save_acts:
            np.save(f"{save_acts}_walk.npy", Hr[:, layers.index(a.primary_layer)].half().cpu().numpy())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_graphs", type=int, default=20)
    ap.add_argument("--pairs_seqs", type=int, default=24)
    ap.add_argument("--n_pairs", type=int, default=data.N_PAIRS)
    ap.add_argument("--walk_seqs", type=int, default=12)
    ap.add_argument("--walk_len", type=int, default=data.WALK_LEN)
    ap.add_argument("--layers", default="8,16,26,31", help="0-based block indices whose output is read")
    ap.add_argument("--primary_layer", type=int, default=26)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--audit_graphs", type=int, default=2, help="graphs whose primary-layer rows are saved (float16)")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    layers = [int(x) for x in a.layers.split(",")]
    os.makedirs(a.out, exist_ok=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=getattr(torch, a.dtype)).to(a.device).eval()
    words, ids = data.single_token_words(tok)
    nl = tok.encode("\n", add_special_tokens=False)
    bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    assert len(words) >= 48 and len(nl) == 1 and nl[0] not in ids, (len(words), nl)
    tok_info = (bos, nl[0])
    ids = np.array(ids)
    probe = [bos, ids[0], ids[1], nl[0], ids[2], ids[3], nl[0]]                    # the ids we feed are what the tokenizer
    assert tok.encode(tok.decode(probe), add_special_tokens=False) == probe        # gives for the same text

    if a.pilot:
        # (1) the paper's 4x4 grid with walks of 1400 steps: does rule-following rise with context as in its Fig. 4?
        rng = np.random.default_rng([a.seed, 10_000])
        G = data.grid_graph(4)
        gid = ids[rng.choice(len(ids), 16, replace=False)]
        walk = data.walk_sequences(rng, G, 16, 1400)
        t0 = time.time()
        _, lp, _ = forward(model, data.walk_tokens(walk, gid, bos), layers, gid, None, a.batch)
        dt = time.time() - t0
        acc = neighbour_mass(lp[:, 1:], walk, G).mean(0)                           # (1400,) mean over the 16 walks
        # (2) one heterogeneous graph, 4 sequences per protocol: behaviour in the last window
        rng = np.random.default_rng([a.seed, 10_001])
        A = data.hetero_graph(rng)
        nid = ids[rng.choice(len(ids), 24, replace=False)]
        a.pairs_seqs = a.walk_seqs = 4
        r = run_graph(model, tok_info, A, nid, rng, a, layers, with_spectra=False)
        late = slice(a.n_pairs // 2, None)
        deg = A.sum(1)
        pm = neighbour_mass(r["pairs_logp_first"], r["pairs_first"], A)[:, late]
        wm = neighbour_mass(r["walk_logp"], r["walk"], A)[:, a.walk_len // 2:]
        pilot = {"model": a.model, "dtype": a.dtype, "n_words_single_token": len(words),
                 "grid_acc_first100": float(acc[:100].mean()), "grid_acc_last200": float(acc[-200:].mean()),
                 "grid_acc_by_context": {str(t): float(acc[max(0, t - 50):t].mean()) for t in (50, 100, 200, 400, 800, 1400)},
                 "pairs_acc_late": float(pm.mean()), "walk_acc_late": float(wm.mean()),
                 "pairs_acc_late_by_degree": {int(k): float(pm[deg[r["pairs_first"][:, late]] == k].mean()) for k in data.DEGREES},
                 "pairs_p_nl_after_second_late": float(np.exp(r["pairs_logp_nl_second"][:, late].astype(float)).mean()),
                 "tokens_per_s": float(16 * 1401 / dt), "gpu": torch.cuda.get_device_name(0) if a.device == "cuda" else "cpu",
                 "peak_gpu_gb": torch.cuda.max_memory_allocated() / 2**30 if a.device == "cuda" else 0.0}
        json.dump(pilot, open(f"{a.out}/pilot.json", "w"), indent=1)
        print(json.dumps(pilot, indent=1))
        return

    json.dump({**vars(a), "words": words, "word_ids": ids.tolist(), "bos": bos, "nl": nl[0], "NS": NS, "N_SMALL": N_SMALL,
               "N_LATE": N_LATE, "pair_edges": data.window_edges(a.n_pairs), "walk_edges": data.window_edges(a.walk_len),
               "revision": getattr(model.config, "_commit_hash", None), "torch": torch.__version__},
              open(f"{a.out}/config.json", "w"), indent=1)
    t0 = time.time()
    for g in range(a.n_graphs):
        f = f"{a.out}/graph{g:02d}.npz"
        if os.path.exists(f):
            continue
        rng = np.random.default_rng([a.seed, g])
        A = data.hetero_graph(rng)
        sel = rng.choice(len(ids), len(A), replace=False)
        r = run_graph(model, tok_info, A, ids[sel], rng, a, layers,
                      save_acts=f"{a.out}/acts_graph{g:02d}" if g < a.audit_graphs else None)
        r["words"] = np.array([words[i] for i in sel])
        np.savez(f + ".tmp.npz", **r)
        os.replace(f + ".tmp.npz", f)
        msg = f"graph {g + 1} of {a.n_graphs} done, {time.time() - t0:.0f} s"
        print(msg, flush=True)
        if os.environ.get("ORCH_PROGRESS"):
            open(os.environ["ORCH_PROGRESS"], "w").write(msg + "\n")


def checks():
    """Exact references for the spectrum, on the CPU."""
    g = torch.Generator().manual_seed(0)
    X = torch.randn(12, 5, generator=g, dtype=torch.float64) @ torch.randn(5, 5, generator=g, dtype=torch.float64)
    ref = np.sort(np.linalg.eigvalsh(np.cov(X.numpy(), rowvar=False)))[::-1]       # d x d covariance, n - 1 denominator
    lam = spectrum(X).numpy()
    assert np.allclose(lam[:5], ref, atol=1e-10) and np.abs(lam[5:]).max() < 1e-10
    assert abs(pr(torch.tensor([1.0, 1.0, 1.0, 1.0])) - 4) < 1e-12 and abs(pr(torch.tensor([1.0, 0.0])) - 1) < 1e-12
    Z = torch.randn(4000, 3, generator=g, dtype=torch.float64) @ torch.randn(3, 50, generator=g, dtype=torch.float64)
    assert pr(spectrum(Z[:300])) <= 3 + 1e-9                                       # rank-3 data: PR <= 3
    # a group with a known answer: node 1's rows are isotropic in 8 dimensions, node 0's in 2
    rng = np.random.default_rng(0)
    R = 2000
    node = rng.integers(0, 2, R)
    Hn = np.zeros((R, 1, 64))
    Hn[node == 0, 0, :2] = rng.standard_normal(((node == 0).sum(), 2))
    Hn[node == 1, 0, :8] = rng.standard_normal(((node == 1).sum(), 8))
    st = group_stats(torch.tensor(Hn), node, np.zeros(R), (0, 1), 2, 256, rng)
    lam = torch.tensor(st["eig_late"][0].astype(np.float64))
    assert 1.8 < pr(lam[0]) <= 2 and 7 < pr(lam[1]) <= 8, (pr(lam[0]), pr(lam[1]))
    assert abs(st["t1"][0, 0, 1] ** 2 / st["t2"][0, 0, 1] - 8) < 3 and st["count"].sum() == R   # 64 quadruples: noisy, uncapped
    # removing the first 5 coordinates leaves node 1 isotropic in 3 dimensions and node 0 with nothing
    Q = torch.eye(64, dtype=torch.float64)[:, :5]
    st = group_stats(torch.tensor(Hn), node, np.zeros(R), (0, 1), 2, 256, np.random.default_rng(1), Q)
    lamp = torch.tensor(st["eig_late_proj"][0].astype(np.float64))
    assert 2.7 < pr(lamp[1]) <= 3 and float(lamp[0].sum()) < 1e-20, (pr(lamp[1]), float(lamp[0].sum()))
    A = data.grid_graph(2)                                                         # 4-cycle: node 0's neighbours are 1 and 2
    lp = np.log(np.array([[0.1, 0.2, 0.3, 0.05]]))
    assert abs(neighbour_mass(lp, np.array([0]), A)[0] - 0.5) < 1e-12
    print("graph.run checks pass")


if __name__ == "__main__":
    import sys
    checks() if len(sys.argv) == 1 else main()
