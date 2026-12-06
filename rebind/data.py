"""Prompts for in-context rebinding: a key's value is switched mid-sequence.

Four distinct tokens per prompt, keys A, D and values B, E, in a stream of
random filler tokens (".") drawn without replacement, so no token repeats in a
prompt except the designed ones:

    [bos]  phase 1                      phase 2                      final
           n1 x (A B), n1 x (D E)       n2 x (A E), n2 x (D B)       . . . K
           in random order              in random order

Every pair is preceded by g ~ Uniform{gap[0]..gap[1]} filler tokens, and so is
the final key K, drawn as A or D with probability 1/2. Phase 2 follows phase 1
directly. The sequence ends at K.

Each key occurrence (including K) is a readout: the logits at the key's
position predict its value. Old and new values per key:

    key A:  old = B,  new = E
    key D:  old = E,  new = B

Because D mirrors A, B and E each occur exactly n1 + n2 times and are
interleaved in both phases, so a preference between them at a key cannot come
from token frequency or recency, only from which key they followed.

Readout table, one row per key occurrence, at token index `pos`:

    a      = #{earlier occurrences of this key followed by its old value}
    e      = #{earlier occurrences of this key followed by its new value}
    c_old  = #{occurrences of the old-value token at positions < pos}
    c_new  = #{occurrences of the new-value token at positions < pos}

so phase-1 rows have e = 0 and a in 0..n1-1, phase-2 rows (and K) have
a = n1 and e in 0..n2 (e = n2 only at K).
"""
import re

import numpy as np

ROW_FIELDS = ["prompt", "pos", "key", "phase", "final", "a", "e",
              "c_old", "c_new", "old_id", "new_id"]


def pool(tok):
    """Ids decoding to ' word' (leading space, >= 4 lowercase letters), minus the first 1000.

    BPE ids are in merge order, so dropping the lowest 1000 ids removes the most
    frequent words: a tokenizer-only stand-in for a mid-frequency band.
    """
    special = set(tok.all_special_ids)
    pat = re.compile(r" [a-z]{4,}")
    ids = [i for i in range(len(tok))
           if i not in special and pat.fullmatch(tok.decode([i]))]
    ids = np.array(sorted(ids), dtype=np.int64)[1000:]
    assert len(ids) >= 2000, len(ids)
    return ids


def generate(n1, n2, n, pool, rng, gap=(2, 6), bos=None):
    """n prompts with the layout of the module docstring, plus their readout table."""
    n_pairs = 2 * (n1 + n2)
    seqs, tok4 = [], []
    rows = {k: [] for k in ROW_FIELDS}
    for p in range(n):
        gaps = rng.integers(gap[0], gap[1] + 1, size=n_pairs + 1)
        draw = rng.choice(pool, size=4 + gaps.sum(), replace=False)
        A, B, D, E = (int(x) for x in draw[:4])
        fill = iter(draw[4:].tolist())
        keytok, old, new = (A, D), (B, E), (E, B)        # indexed by key 0 = A, 1 = D
        keys = np.concatenate([rng.permutation(np.repeat([0, 1], n1)),
                               rng.permutation(np.repeat([0, 1], n2)),
                               [rng.integers(2)]]).astype(int)
        seq = [] if bos is None else [int(bos)]
        a, e, cnt = [0, 0], [0, 0], {B: 0, E: 0}
        for i, k in enumerate(keys):
            seq += [next(fill) for _ in range(gaps[i])]
            phase, final = (1 if i < 2 * n1 else 2), i == n_pairs
            for f, v in zip(ROW_FIELDS, [p, len(seq), k, phase, final, a[k], e[k],
                                         cnt[old[k]], cnt[new[k]], old[k], new[k]]):
                rows[f].append(v)
            seq.append(keytok[k])
            if final:
                break
            val = old[k] if phase == 1 else new[k]
            seq.append(val)
            cnt[val] += 1
            if phase == 1:
                a[k] += 1
            else:
                e[k] += 1
        seqs.append(seq)
        tok4.append([A, B, D, E])
    length = np.array([len(s) for s in seqs], dtype=np.int64)
    ids = np.full((n, length.max()), pool[0], dtype=np.int64)  # causal: padding never seen
    for p, s in enumerate(seqs):
        ids[p, :len(s)] = s
    out = {k: np.array(v) for k, v in rows.items()}
    out["final"] = out["final"].astype(bool)
    out.update(ids=ids, length=length, tok4=np.array(tok4, dtype=np.int64))
    return out


def check(out, n1, n2):
    """Exact structural checks by brute-force recount on the token array."""
    n = len(out["length"])
    R = 2 * (n1 + n2) + 1
    assert np.array_equal(np.bincount(out["prompt"], minlength=n), np.full(n, R))
    for p in range(n):
        s = out["ids"][p, :out["length"][p]]
        A, B, D, E = out["tok4"][p]
        vals, counts = np.unique(s, return_counts=True)
        c = dict(zip(vals.tolist(), counts.tolist()))
        assert c[B] == c[E] == n1 + n2
        assert c[A] + c[D] == 2 * (n1 + n2) + 1 and {c[A], c[D]} == {n1 + n2, n1 + n2 + 1}
        assert all(v == 1 for t, v in c.items() if t not in (A, B, D, E))
        for r in np.flatnonzero(out["prompt"] == p):
            pos, k = out["pos"][r], out["key"][r]
            kt, old, new = (A, B, E) if k == 0 else (D, E, B)
            assert s[pos] == kt and out["old_id"][r] == old and out["new_id"][r] == new
            prev = [j for j in range(pos) if s[j] == kt]
            assert out["a"][r] == sum(s[j + 1] == old for j in prev)
            assert out["e"][r] == sum(s[j + 1] == new for j in prev)
            assert out["c_old"][r] == (s[:pos] == old).sum()
            assert out["c_new"][r] == (s[:pos] == new).sum()
            if out["final"][r]:
                assert pos == len(s) - 1 and out["phase"][r] == 2
            else:
                assert s[pos + 1] == (old if out["phase"][r] == 1 else new)
            if out["phase"][r] == 1:
                assert out["e"][r] == 0
            else:
                assert out["a"][r] == n1
        assert out["final"][out["prompt"] == p].sum() == 1


def letters(out, p, bos=None):
    A, B, D, E = out["tok4"][p]
    name = {A: "A", B: "B", D: "D", E: "E", bos: "^"}
    return " ".join(name.get(t, ".") for t in out["ids"][p, :out["length"][p]].tolist())


if __name__ == "__main__":
    fake = np.arange(1000, 6000)
    for n1, n2 in [(1, 0), (1, 1), (1, 4), (2, 3), (4, 16), (16, 16)]:
        out = generate(n1, n2, 20, fake, np.random.default_rng([0, n1, n2]), bos=0)
        check(out, n1, n2)
        print(f"check ok  n1={n1} n2={n2}  rows={len(out['pos'])}  "
              f"lengths {out['length'].min()}..{out['length'].max()}")
    out = generate(2, 2, 1, fake, np.random.default_rng(1), bos=0)
    print("example n1=2 n2=2:", letters(out, 0, bos=0))
    print("  key  ", "".join(f"{'AD'[k]:>3}" for k in out["key"]))
    print("  phase", "".join(f"{x:>3}" for x in out["phase"]))
    print("  a    ", "".join(f"{x:>3}" for x in out["a"]))
    print("  e    ", "".join(f"{x:>3}" for x in out["e"]))
    print("  c_old", "".join(f"{x:>3}" for x in out["c_old"]))
    print("  c_new", "".join(f"{x:>3}" for x in out["c_new"]))
