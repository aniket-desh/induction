"""Prompts with repeated and conflicting demonstrations of one key: frequency against recency.

One query key A, two candidate values B and E. The context holds n_B demonstrations `A B` and n_E
demonstrations `A E` (n_B >= n_E, so B is the frequency-favoured value), and the prompt ends with A.
`last` in {B, E} is the value of A's final demonstration. A mirror key D gets n_B x `D E` and
n_E x `D B`, with D's j-th demonstration carrying the other value from A's j-th, so B and E each
occur M = n_B + n_E times and a B/E preference at the query can only come from which key they followed.

Layout, T = q + 1 = 161 tokens, no padding:

    index 0      BOS
    1 .. q-1     2M pairs (M of A, M of D, interleaved uniformly at random, each key's own order
                 kept) separated by filler ".", F = q - 1 - 4M filler tokens in all
    q = 160      the query A

The 2M + 1 filler gaps (before the first pair, between pairs, before the query) are a uniform
composition of F with every gap >= 2: stars and bars on F - 2(2M + 1). A's value sequence is all B
for n_E = 0, else a uniform arrangement of n_B B's and n_E E's conditioned on ending with `last`.
Filler, A, B, D, E and M fresh replacement tokens are drawn without replacement from the pool, so
nothing repeats except the designed tokens.

Variants of each prompt (same length, same positions), V = M + 2 of them:

    kind 0  orig     the prompt as built
    kind 1  none     every demonstration key A (not the query) -> its own fresh token
    kind 2  drop_j   only A's j-th demonstration key (j = 1..M by position) -> fresh token j

Replacing the key keeps every token count and position and removes only the binding.
"""
import numpy as np

KINDS = ("orig", "none", "drop")


def generate(n_B, n_E, last, n, pool, rng, bos, q=160):
    """n prompts drawn one after another from rng (a prefix does not depend on n)."""
    assert 1 <= n_B and 0 <= n_E <= n_B and last in "BE" and (n_E > 0 or last == "B")
    M = n_B + n_E
    F = q - 1 - 4 * M
    slack = F - 2 * (2 * M + 1)
    assert slack >= 0, (M, q)
    ids, arr, apos, tok4, fresh = [], [], [], [], []
    for _ in range(n):
        cuts = np.sort(rng.choice(slack + 2 * M, size=2 * M, replace=False))   # stars and bars
        gaps = 2 + np.diff(np.concatenate([[-1], cuts, [slack + 2 * M]])) - 1  # 2M + 1 parts, sum F
        draw = rng.choice(pool, size=4 + F + M, replace=False)
        A, B, D, E = (int(x) for x in draw[:4])
        fill = iter(draw[4:4 + F].tolist())
        if n_E == 0:
            a = np.zeros(M, dtype=int)
        else:
            lv = int(last == "E")
            rest = np.repeat([0, 1], [n_B - (1 - lv), n_E - lv])
            a = np.concatenate([rng.permutation(rest), [lv]])                   # 0 = B, 1 = E
        order = rng.permutation(np.repeat([0, 1], M))                          # 0 = A pair, 1 = D pair
        val = {0: iter((B, E)[v] for v in a), 1: iter((E, B)[v] for v in a)}  # D mirrors A
        seq, pos = [int(bos)], []
        for g, k in zip(gaps, order):
            seq += [next(fill) for _ in range(g)]
            if k == 0:
                pos.append(len(seq))
            seq += [(A, D)[k], next(val[k])]
        seq += [next(fill) for _ in range(gaps[-1])] + [A]
        assert len(seq) == q + 1
        ids.append(seq); arr.append(a); apos.append(pos); tok4.append([A, B, D, E])
        fresh.append(draw[4 + F:])
    I = lambda x: np.array(x, dtype=np.int64)
    return dict(ids=I(ids), arr=I(arr).reshape(n, M), apos=I(apos).reshape(n, M), tok4=I(tok4),
                fresh=I(fresh).reshape(n, M), n_B=n_B, n_E=n_E, last=last, q=q, bos=int(bos))


def variant_kinds(M):
    """(kind, j) for the V = M + 2 variants, in the order variants() stacks them."""
    return np.array([0, 1] + [2] * M), np.array([0, 0] + list(range(1, M + 1)))


def variants(out):
    """ids (n, V, T): orig, none, drop_1 .. drop_M."""
    ids, apos, fresh = out["ids"], out["apos"], out["fresh"]
    n, M = apos.shape
    r = np.arange(n)
    V = np.repeat(ids[:, None], M + 2, axis=1)
    for j in range(M):
        V[r, 1, apos[:, j]] = fresh[:, j]
        V[r, 2 + j, apos[:, j]] = fresh[:, j]
    return V


def check(out, n_B, n_E, last):
    """Brute-force recounts on the token arrays (module docstring), for every prompt and variant."""
    M, q = n_B + n_E, out["q"]
    V = variants(out)
    kind, jj = variant_kinds(M)
    for p, s in enumerate(out["ids"].tolist()):
        A, B, D, E = out["tok4"][p].tolist()
        assert len(s) == q + 1 and s[0] == out["bos"] and s[q] == A
        c = {}
        for t in s:
            c[t] = c.get(t, 0) + 1
        assert c[B] == c[E] == M and c[A] == M + 1 and c[D] == M
        assert all(v == 1 for t, v in c.items() if t not in (A, B, D, E))
        big = list(zip(s[:-1], s[1:]))
        assert [big.count(x) for x in ((A, B), (A, E), (D, E), (D, B))] == [n_B, n_E, n_B, n_E]
        ka = [i for i in range(q) if s[i] == A]
        kd = [i for i in range(q) if s[i] == D]
        assert ka == out["apos"][p].tolist()
        assert [int(s[i + 1] == E) for i in ka] == out["arr"][p].tolist()
        assert [int(s[i + 1] == B) for i in kd] == out["arr"][p].tolist()          # D mirrors A
        assert s[ka[-1] + 1] == (B if last == "B" else E)
        K = sorted(ka + kd)
        gaps = [K[0] - 1] + [b - a - 2 for a, b in zip(K[:-1], K[1:])] + [q - K[-1] - 2]
        assert min(gaps) >= 2 and sum(gaps) == q - 1 - 4 * M
        f = out["fresh"][p].tolist()
        assert len(set(f)) == M and not set(f) & set(s)
        for v in range(M + 2):
            d = np.flatnonzero(V[p, v] != out["ids"][p]).tolist()
            want = [] if kind[v] == 0 else ka if kind[v] == 1 else [ka[jj[v] - 1]]
            assert d == want and V[p, v, d].tolist() == [f[ka.index(i)] for i in d]
            assert (V[p, v] == A).sum() == M + 1 - len(d) and (V[p, v, d[:1]] != A).all()


def letters(out, p):
    A, B, D, E = out["tok4"][p].tolist()
    name = {A: "A", B: "B", D: "D", E: "E", out["bos"]: "^"}
    return " ".join(name.get(t, ".") for t in out["ids"][p].tolist())


def cells():
    """The 24 (n_B, n_E, last) cells."""
    return [(b, e, l) for b in range(1, 5) for e in range(b + 1) for l in ("BE" if e else "B")]


if __name__ == "__main__":
    fake = np.arange(1000, 9000)
    for i, (b, e, l) in enumerate(cells()):
        out = generate(b, e, l, 50, fake, np.random.default_rng([0, b, e, int(l == "E")]), bos=0)
        check(out, b, e, l)
        a = "".join("BE"[x] for x in out["arr"][0])
        print(f"check ok  n_B={b} n_E={e} last={l}  50 prompts  V={b + e + 2}  A's values in prompt 0: {a}")
        if i % 6 == 4:
            print("   ", letters(out, 0))
