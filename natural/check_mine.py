"""Independent checks of the event mining (written separately from mine.classify_sites).

1. brute_force_class: classify one site by materialising its context window and scanning it directly.
2. On synthetic token sequences (small vocabulary, so repeats are common) and on the first K selected documents
   of a manifest, every site's class from mine.classify_sites must equal the brute-force class.
3. Every manifest row must satisfy its group definition when re-derived from the document, and its context must
   equal the document slice.
4. Decoded examples of a few documents are printed with the event and both controls marked.

Usage: python check_mine.py --synthetic                     (numpy only)
       python check_mine.py --manifest M --files F... --tokenizer T --n_check 300
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from mine import EOT, classify_sites, iter_docs


def brute_force_class(t, i, L):
    """'repeat', 'nonrepeat' or 'other' for target index i, from the context window alone."""
    ctx = [int(x) for x in t[i - L:i]]
    target = int(t[i])
    a, b = ctx[-2], ctx[-1]
    # k indexes the context; k + 1 < L - 2 keeps the earlier bigram distinct from the final one at (L-2, L-1),
    # except k = L - 3, which overlaps it (only possible when a == b)
    matches = [k for k in range(L - 2) if ctx[k] == a and ctx[k + 1] == b]
    if not matches:
        return "nonrepeat"
    followers = [ctx[k + 2] for k in matches]  # k + 2 <= L - 1, always inside the context
    if any(k <= L - 4 for k in matches) and all(f == target for f in followers):
        return "repeat"
    return "other"


def compare_doc(t, L):
    rep, non = classify_sites(t, L)
    rep, non = set(rep.tolist()), set(non.tolist())
    bad = 0
    for i in range(L, len(t)):
        fast = "repeat" if i in rep else "nonrepeat" if i in non else "other"
        bad += fast != brute_force_class(t, i, L)
    return bad, len(t) - L


def synthetic(n_seq=300, seed=0):
    rng = np.random.default_rng(seed)
    total_bad = total = 0
    counts = {"repeat": 0, "nonrepeat": 0, "other": 0}
    for s in range(n_seq):
        L = int(rng.choice([5, 8, 16, 96]))
        V = int(rng.choice([2, 3, 5, 20]))
        t = rng.integers(0, V, size=int(rng.integers(L + 1, L + 200)))
        bad, n = compare_doc(t, L)
        total_bad += bad
        total += n
        for i in range(L, len(t)):
            counts[brute_force_class(t, i, L)] += 1
    print(f"synthetic: {total} sites, mismatches {total_bad}, class counts {counts}")
    return total_bad == 0


def check_manifest(manifest, files, tokenizer, n_check, n_show):
    from tokenizers import Tokenizer

    m = np.load(manifest + ".npz")
    meta = json.load(open(manifest + ".json"))
    L = meta["config"]["ctx"]
    max_tok = meta["config"]["max_doc_tokens"]
    tok = Tokenizer.from_file(tokenizer)
    row_of = {d: k for k, d in enumerate(m["doc_id"])}
    ident_row_of = {d: k for k, d in enumerate(m["ident_doc_id"]) if m["ident_other_doc"][k]}
    ok = True
    n_docs_cmp = n_sites = n_bad = n_rows = n_ident_rows = n_first = 0
    shown = 0
    for doc_id, subset, text in iter_docs(files, 8 * max_tok):
        if n_docs_cmp >= n_check and n_ident_rows >= min(n_check // 3, int(m["ident_other_doc"].sum())):
            break
        is_ev, is_id = doc_id in row_of, doc_id in ident_row_of
        if not (is_ev or is_id):
            continue
        t = np.array(tok.encode(text, add_special_tokens=False).ids[:max_tok], dtype=np.int64)
        if is_ev and n_docs_cmp < n_check:
            bad, n = compare_doc(t, L)
            n_docs_cmp += 1
            n_sites += n
            n_bad += bad
            k = row_of[doc_id]
            for g, want in [(0, "repeat"), (1, "nonrepeat")] + ([(2, "nonrepeat")] if not m["ident_other_doc"][k] else []):
                i = int(m["sites"][g, k])
                good = (brute_force_class(t, i, L) == want and int(t[i]) == int(m["targets"][g, k])
                        and np.array_equal(t[i - L:i], m["tokens"][g, k, 1:]) and m["tokens"][g, k, 0] == EOT)
                n_rows += 1
                if not good:
                    ok = False
                    print("BAD row", doc_id, g, i)
            assert m["targets"][2, k] == m["targets"][0, k]
            if "first_avail" in m.files:
                i_ev = int(m["sites"][0, k])
                a, b = int(t[i_ev - 2]), int(t[i_ev - 1])
                js = [j for j in range(i_ev - L, i_ev - 3) if t[j] == a and t[j + 1] == b]
                f = js[0] + 2
                want = f >= L and brute_force_class(t, f, L) == "nonrepeat"
                good = bool(m["first_avail"][k]) == want
                if want:
                    good = good and int(m["first_sites"][k]) == f and int(t[f]) == int(m["targets"][0, k]) \
                        and np.array_equal(t[f - L:f], m["first_tokens"][k, 1:])
                n_first += 1
                if not good:
                    ok = False
                    print("BAD first-occurrence row", doc_id, f)
            if not m["ident_other_doc"][k]:
                assert m["sites"][2, k] != m["sites"][1, k]
            if shown < n_show:
                shown += 1
                print(f"\n=== {doc_id} ({subset}), L={L}")
                for g, name in enumerate(["repeat", "random nonrepeat", "identical target"]):
                    ctx = m["tokens"][g, k, 1:].tolist()
                    tail = tok.decode(ctx[-24:])
                    print(f"  [{name}] site {m['sites'][g, k]} ...{tail!r} -> {tok.decode([int(m['targets'][g, k])])!r}")
                i = int(m["sites"][0, k])
                a, b, c = (int(x) for x in t[i - 2:i + 1])
                js = [j for j in range(i - L, i - 3) if t[j] == a and t[j + 1] == b]
                print(f"    trigram {tok.decode([a])!r} {tok.decode([b])!r} -> {tok.decode([c])!r}; earlier at doc offsets {js}")
        if is_id:
            k = ident_row_of[doc_id]
            i = int(m["sites"][2, k])
            good = (brute_force_class(t, i, L) == "nonrepeat" and int(t[i]) == int(m["targets"][0, k])
                    and np.array_equal(t[i - L:i], m["tokens"][2, k, 1:]))
            n_ident_rows += 1
            if not good:
                ok = False
                print("BAD other-document identical-target row", doc_id, i)
    print(f"\nmanifest {manifest}: {n_docs_cmp} documents, {n_sites} sites compared, {n_bad} class mismatches; "
          f"{n_rows} same-document rows, {n_ident_rows} other-document identical-target rows and {n_first} "
          f"first-occurrence rows re-derived")
    return ok and n_bad == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--manifest")
    ap.add_argument("--files", nargs="+")
    ap.add_argument("--tokenizer")
    ap.add_argument("--n_check", type=int, default=300)
    ap.add_argument("--n_show", type=int, default=4)
    a = ap.parse_args()
    ok = synthetic() if a.synthetic else True
    if a.manifest:
        ok = check_manifest(a.manifest, a.files, a.tokenizer, a.n_check, a.n_show) and ok
    print("ALL CHECKS PASSED" if ok else "CHECK FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
