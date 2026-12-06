"""Graphs and token sequences for in-context graph tracing (after Park et al., ICLR 2025), with controlled degrees.

A graph has V nodes; each node is one word, a single token with a leading space. Two ways of showing it to the model:

  pairs:  BOS a_0 b_0 NL a_1 b_1 NL ...     a_i uniform over nodes, b_i uniform over the neighbours of a_i
  walk:   BOS v_0 v_1 v_2 ...               v_0 uniform, v_{t+1} uniform over the neighbours of v_t  (the paper's grid protocol)

In `pairs` every node is the first word of a pair equally often and the token before it is always NL (or BOS), so at
those positions neither the visit frequency nor the preceding token depends on the node's degree. In `walk` both do:
the stationary visit frequency is proportional to degree and the preceding token is one of the node's neighbours.

Run `python -m graph.data` for the exact checks.
"""
from __future__ import annotations

import numpy as np

# Common concrete nouns with no obvious shared category; the tokenizer keeps those that are one token with a leading space.
WORDS = """apple bird milk sand sun plane opera car egg house box rock math code phone mango chair river coin lamp
drum sock tree boat ring wall fork cloud horse paper glass shoe candle bridge garden window bottle mirror pencil
blanket ladder basket button ticket hammer pillow carpet engine tunnel castle pocket rabbit turtle spider monkey
tiger eagle salmon lemon onion pepper butter cheese bread honey sugar tea rice corn wheat cotton silver copper iron
stone brick steel wood leaf root seed flower grass forest desert island ocean lake valley mountain storm snow rain
wind fire smoke dust clock watch bell flag map key lock door roof floor table desk shelf bed towel soap brush""".split()

DEGREES = (2, 4, 8)          # 8 nodes of each: 24 nodes, 56 edges
N_PAIRS, WALK_LEN = 1200, 3600                  # 1200 pairs are 3600 tokens


def window_edges(n: int) -> tuple:
    """Context windows: [0, n/16), [n/16, n/8), [n/8, n/4), [n/4, n/2), [n/2, n). For 1200 pairs: 0, 75, 150, 300,
    600, 1200; for a 3600-step walk the same windows in tokens."""
    return tuple(int(n * f) for f in (0, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1))


def single_token_words(tok) -> tuple[list[str], list[int]]:
    """Words w for which ' w' is exactly one token, with those token ids."""
    words, ids = [], []
    for w in WORDS:
        t = tok.encode(" " + w, add_special_tokens=False)
        if len(t) == 1 and t[0] not in ids:
            words.append(w)
            ids.append(t[0])
    return words, ids


def connected(A: np.ndarray) -> bool:
    seen = np.zeros(len(A), bool)
    seen[0] = True
    front = [0]
    while front:
        nb = np.flatnonzero(A[front].any(0) & ~seen)
        seen[nb] = True
        front = list(nb)
    return bool(seen.all())


def degree_graph(rng: np.random.Generator, degrees: np.ndarray, swaps_per_edge: int = 20) -> np.ndarray:
    """A random simple connected undirected graph with the given degree of each node (adjacency, bool, V x V).

    Havel-Hakimi gives one graph with these degrees; double edge swaps (a-b, c-d -> a-d, c-b, rejected if they would
    create a self-loop or a repeated edge) then randomise it while keeping every degree. Swapping continues until
    the graph is connected."""
    V = len(degrees)
    A = np.zeros((V, V), bool)
    rem = np.array(degrees, int)
    while rem.any():
        i = int(np.argmax(rem))
        order = [j for j in np.argsort(-rem, kind="stable") if j != i and rem[j] > 0][: rem[i]]
        assert len(order) == rem[i], "degree sequence is not graphical"
        for j in order:
            A[i, j] = A[j, i] = True
            rem[j] -= 1
        rem[i] = 0
    E = int(A.sum()) // 2
    done = 0
    while done < swaps_per_edge * E or not connected(A):
        edges = np.argwhere(np.triu(A))
        (a, b), (c, d) = edges[rng.choice(len(edges), 2, replace=False)]
        if rng.random() < 0.5:
            c, d = d, c
        if len({a, b, c, d}) == 4 and not A[a, d] and not A[c, b]:
            A[a, b] = A[b, a] = A[c, d] = A[d, c] = False
            A[a, d] = A[d, a] = A[c, b] = A[b, c] = True
        done += 1
    return A


def hetero_graph(rng: np.random.Generator) -> np.ndarray:
    """24 nodes, 8 each of degree 2, 4 and 8, with the degrees assigned to node indices at random."""
    return degree_graph(rng, rng.permutation(np.repeat(DEGREES, 8)))


def grid_graph(m: int = 4) -> np.ndarray:
    """The paper's m x m square grid (no periodic boundary)."""
    A = np.zeros((m * m, m * m), bool)
    for r in range(m):
        for c in range(m):
            for dr, dc in ((0, 1), (1, 0)):
                if r + dr < m and c + dc < m:
                    A[r * m + c, (r + dr) * m + c + dc] = A[(r + dr) * m + c + dc, r * m + c] = True
    return A


def uniform_neighbour(rng: np.random.Generator, A: np.ndarray, v: np.ndarray) -> np.ndarray:
    """One uniformly random neighbour of each node in v."""
    deg = A.sum(1)
    k = (rng.random(len(v)) * deg[v]).astype(int)                 # which neighbour, 0 .. deg-1
    nb = np.argsort(~A, axis=1, kind="stable")                    # row v: its neighbours first, in index order
    return nb[v, k]


def pairs_sequences(rng: np.random.Generator, A: np.ndarray, S: int, P: int) -> tuple[np.ndarray, np.ndarray]:
    """first, second: (S, P) node indices."""
    first = rng.integers(0, len(A), (S, P))
    second = uniform_neighbour(rng, A, first.ravel()).reshape(S, P)
    return first, second


def walk_sequences(rng: np.random.Generator, A: np.ndarray, S: int, T: int) -> np.ndarray:
    """(S, T) node indices of S random walks."""
    w = np.empty((S, T), int)
    w[:, 0] = rng.integers(0, len(A), S)
    for t in range(1, T):
        w[:, t] = uniform_neighbour(rng, A, w[:, t - 1])
    return w


def pairs_tokens(first, second, node_ids, bos: int, nl: int) -> np.ndarray:
    """(S, 1 + 3P) token ids; pair i has its first word at position 1 + 3i and its second at 2 + 3i."""
    S, P = first.shape
    ids = np.empty((S, 1 + 3 * P), int)
    ids[:, 0] = bos
    ids[:, 1::3], ids[:, 2::3], ids[:, 3::3] = node_ids[first], node_ids[second], nl
    return ids


def walk_tokens(walk, node_ids, bos: int) -> np.ndarray:
    """(S, 1 + T) token ids; step t is at position 1 + t."""
    return np.concatenate([np.full((len(walk), 1), bos), node_ids[walk]], 1)


def checks():
    rng = np.random.default_rng(0)
    for _ in range(20):
        A = hetero_graph(rng)
        assert (A == A.T).all() and not A.diagonal().any() and connected(A)
        assert sorted(A.sum(1)) == sorted(np.repeat(DEGREES, 8)) and A.sum() == 2 * 56
    G = grid_graph(4)
    assert sorted(G.sum(1)) == [2] * 4 + [3] * 8 + [4] * 4 and connected(G)

    A = hetero_graph(rng)
    first, second = pairs_sequences(rng, A, 64, 1200)
    assert A[first, second].all()                                  # every pair is an edge
    f = np.bincount(first.ravel(), minlength=24) / first.size      # first words are uniform over nodes
    assert np.abs(f - 1 / 24).max() < 4 * np.sqrt(1 / 24 / first.size)
    # the second word is uniform over the first word's neighbours: chi-square per node against 1/deg
    for v in range(24):
        c = np.bincount(second[first == v], minlength=24)[A[v]]
        assert ((c - c.mean()) ** 2 / c.mean()).sum() < 3 * len(c) + 20, (v, c)
    w = walk_sequences(rng, A, 64, 3600)
    assert A[w[:, :-1], w[:, 1:]].all()                            # every step is an edge
    f = np.bincount(w[:, 1800:].ravel(), minlength=24) / w[:, 1800:].size
    assert np.abs(f - A.sum(1) / A.sum()).max() < 0.01             # stationary visit frequency = deg / 2E

    ids = np.arange(100, 124)
    t = pairs_tokens(first[:2, :3], second[:2, :3], ids, bos=1, nl=9)
    assert t.shape == (2, 10) and (t[:, 0] == 1).all() and (t[:, 3::3] == 9).all()
    assert (t[:, 1::3] == ids[first[:2, :3]]).all() and (t[:, 2::3] == ids[second[:2, :3]]).all()
    assert (walk_tokens(w[:2, :5], ids, 1)[:, 1:] == ids[w[:2, :5]]).all()
    print("graph.data checks pass")


if __name__ == "__main__":
    checks()
