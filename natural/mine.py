"""Mine repeated-trigram events and matched non-repeat controls from held-out Pile text (PLAN.md, Track N).

For a document's token sequence t and a context length L, a *site* is a target index i (L <= i < n): the model
reads the L tokens t[i-L:i] (with <|endoftext|> prepended) and predicts t[i] at its last position. Write the
final context bigram as (a, b) = (t[i-2], t[i-1]) and its earlier occurrences in the context as

    O(i) = { j : i-L <= j <= i-3, (t[j], t[j+1]) = (a, b) }        (j = i-3 overlaps the final bigram; a = b)

Classification of a site:
    repeat     O(i) has some j <= i-4 (a complete, non-overlapping earlier trigram inside the context), and every
               j in O(i) is followed by the target: t[j+2] = t[i] for all j in O(i).
    nonrepeat  O(i) is empty: the final bigram does not occur earlier in the context.
    (other)    ambiguous sites (earlier occurrences with different continuations) belong to neither group.

Per selected document (one event per document): the event is a uniformly random repeat site; the
identical-target control is a uniformly random nonrepeat site with t[i] = c (the event's target) from the same
document, or else from a later "pool" document (each pool document used at most once, flagged); the random
nonrepeat control is a uniformly random nonrepeat site of the same document, distinct from the identical-target
site. All three are read at the same model position (index L of the input) with the same context length.

Secondary, behaviour-and-spectra control (added before the full run): the *first occurrence* of the event's trigram
in the same document, i.e. the site f = j0 + 2 for the earliest j0 in O(i_event). It has the same final bigram and
target as the event but, when f is a non-repeat site, no earlier copy in its own context, so it separates in-context
copying from how predictable c is from (a, b). Available only when f >= L and f is a non-repeat site.

Documents are read in file order (val then test), truncated to the first `max_doc_tokens` tokens.
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import io
import json
import time
from collections import Counter, defaultdict

import numpy as np

GROUPS = ("repeat", "random_nonrepeat", "ident_target")
EOT = 0  # <|endoftext|>, prepended to every model input


def classify_sites(t: np.ndarray, L: int):
    """Return (repeat_sites, nonrepeat_sites) as int arrays of target indices i in [L, n)."""
    n = len(t)
    occ: dict[tuple[int, int], list[int]] = defaultdict(list)  # bigram -> sorted start positions j
    for j in range(n - 1):
        occ[(int(t[j]), int(t[j + 1]))].append(j)
    rep, non = [], []
    for i in range(L, n):
        js = occ[(int(t[i - 2]), int(t[i - 1]))]
        lo, hi = bisect.bisect_left(js, i - L), bisect.bisect_right(js, i - 3)
        if lo == hi:
            non.append(i)
            continue
        earlier = js[lo:hi]
        if earlier[0] <= i - 4 and all(t[j + 2] == t[i] for j in earlier):
            rep.append(i)
    return np.array(rep, dtype=np.int64), np.array(non, dtype=np.int64)


def iter_docs(paths, max_chars):
    """Yield (doc_id, pile_set_name, text) in file order. doc_id = '<file>:<line index>'."""
    import zstandard

    for path in paths:
        name = path.rsplit("/", 1)[-1].split(".")[0]
        with open(path, "rb") as fh:
            reader = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8")
            for k, line in enumerate(reader):
                d = json.loads(line)
                yield f"{name}:{k}", d.get("meta", {}).get("pile_set_name", "?"), d["text"][:max_chars]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def mine(paths, tokenizer_file, L, n_docs, max_doc_tokens, seed, max_pool_docs, batch=256):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tokenizer_file)
    stats = Counter()
    comp_scanned, comp_selected = Counter(), Counter()
    events = []          # dicts for selected documents
    need = {}            # event index -> target token c, for events lacking a same-document identical target
    pool_used = 0
    t0 = time.time()
    docs = iter_docs(paths, max_chars=8 * max_doc_tokens)

    def batches():
        buf = []
        for item in docs:
            buf.append(item)
            if len(buf) == batch:
                yield buf
                buf = []
        if buf:
            yield buf

    phase = "events"
    for buf in batches():
        encs = tok.encode_batch([b[2] for b in buf], add_special_tokens=False)
        for (doc_id, subset, _), enc in zip(buf, encs):
            t = np.array(enc.ids[:max_doc_tokens], dtype=np.int64)
            if phase == "events":
                stats["docs_scanned"] += 1
                comp_scanned[subset] += 1
                if len(t) < L + 1:
                    stats["docs_too_short"] += 1
                    continue
                rep, non = classify_sites(t, L)
                stats["sites_scanned"] += len(t) - L
                stats["sites_repeat"] += len(rep)
                stats["sites_nonrepeat"] += len(non)
                if len(rep) == 0:
                    stats["docs_no_repeat"] += 1
                    continue
                # per-document generator: the choice does not depend on other documents
                rng = np.random.default_rng([seed, L, int(hashlib.md5(doc_id.encode()).hexdigest()[:8], 16)])
                i_ev = int(rng.choice(rep))
                c = int(t[i_ev])
                same = non[t[non] == c]
                i_id = int(rng.choice(same)) if len(same) else -1
                rand_cands = non[non != i_id]
                if len(rand_cands) == 0:
                    stats["docs_no_nonrepeat"] += 1
                    continue
                i_rn = int(rng.choice(rand_cands))
                ev = dict(doc_id=doc_id, subset=subset, i_repeat=i_ev, i_random=i_rn, target=c,
                          ctx_repeat=t[i_ev - L:i_ev].tolist(), ctx_random=t[i_rn - L:i_rn].tolist(),
                          tgt_random=int(t[i_rn]), n_repeat_sites=len(rep), n_nonrepeat_sites=len(non),
                          doc_tokens=len(t))
                # first-occurrence control (no random draw, so the three groups above are unchanged): the site of
                # the earliest earlier occurrence of the event's trigram, f = j0 + 2 with t[f] = c, kept when f >= L
                # and f is itself a non-repeat site (its bigram does not occur in its own context)
                a_, b_ = t[i_ev - 2], t[i_ev - 1]
                j0 = next(j for j in range(i_ev - L, i_ev - 3) if t[j] == a_ and t[j + 1] == b_)
                f = j0 + 2
                ok = f >= L and not any(t[j] == a_ and t[j + 1] == b_ for j in range(f - L, f - 2))
                ev.update(i_first=f if ok else -1, ctx_first=t[f - L:f].tolist() if ok else None)
                if i_id >= 0:
                    ev.update(ident_doc_id=doc_id, ident_subset=subset, i_ident=i_id, ident_other_doc=False,
                              ctx_ident=t[i_id - L:i_id].tolist())
                else:
                    ev.update(ident_other_doc=True)
                    need[len(events)] = c
                events.append(ev)
                comp_selected[subset] += 1
                if len(events) == n_docs:
                    phase = "pool"
                    stats["event_docs_scan_end"] = stats["docs_scanned"]
                    by_target = defaultdict(list)  # c -> event indices still waiting
                    for e_idx, cc in need.items():
                        by_target[cc].append(e_idx)
            else:  # pool phase: each pool document fills at most one waiting event
                pool_used += 1
                if not by_target or pool_used > max_pool_docs:
                    break
                if len(t) < L + 1:
                    continue
                present = set(np.unique(t[L:]).tolist()) & set(by_target)
                if not present:
                    continue
                rep, non = classify_sites(t, L)
                rng = np.random.default_rng([seed, L, 1, int(hashlib.md5(doc_id.encode()).hexdigest()[:8], 16)])
                for cc in sorted(present):
                    cands = non[t[non] == cc]
                    if len(cands):
                        e_idx = by_target[cc].pop(0)
                        if not by_target[cc]:
                            del by_target[cc]
                        i_id = int(rng.choice(cands))
                        events[e_idx].update(ident_doc_id=doc_id, ident_subset=subset, i_ident=i_id,
                                             ctx_ident=t[i_id - L:i_id].tolist())
                        break
        if phase == "pool" and (not by_target or pool_used > max_pool_docs):
            break
    stats["pool_docs_read"] = pool_used
    dropped = [e for e in events if "ctx_ident" not in e]
    stats["events_dropped_no_ident_target"] = len(dropped)
    events = [e for e in events if "ctx_ident" in e]
    stats["events_kept"] = len(events)
    stats["ident_other_doc"] = sum(e["ident_other_doc"] for e in events)
    stats["first_occurrence_available"] = sum(e.get("i_first", -1) >= 0 for e in events)
    stats["seconds"] = round(time.time() - t0, 1)
    return events, dict(stats), dict(comp_scanned), dict(comp_selected)


def to_arrays(events, L, seed, n_blocks=32):
    """Manifest arrays. tokens[g, k] is the model input for group g of document k: [EOT] + L context tokens."""
    N = len(events)
    tokens = np.zeros((3, N, L + 1), dtype=np.uint16)
    targets = np.zeros((3, N), dtype=np.int64)
    sites = np.zeros((3, N), dtype=np.int64)
    for k, e in enumerate(events):
        for g, (ctx, tgt, i) in enumerate([(e["ctx_repeat"], e["target"], e["i_repeat"]),
                                           (e["ctx_random"], e["tgt_random"], e["i_random"]),
                                           (e["ctx_ident"], e["target"], e["i_ident"])]):
            tokens[g, k, 0] = EOT
            tokens[g, k, 1:] = ctx
            targets[g, k] = tgt
            sites[g, k] = i
    # 32 jackknife blocks of documents, fixed here so every checkpoint uses the same blocks
    perm = np.random.default_rng([seed, L, 7]).permutation(N)
    block = np.empty(N, dtype=np.int64)
    block[perm] = np.arange(N) % n_blocks
    # first-occurrence control, stored apart from `tokens` so the three-group manifest (and its hash) is unchanged
    first_avail = np.array([e.get("i_first", -1) >= 0 for e in events])
    first_tokens = np.zeros((N, L + 1), dtype=np.uint16)
    for k, e in enumerate(events):
        if first_avail[k]:
            first_tokens[k, 1:] = e["ctx_first"]
    return dict(tokens=tokens, targets=targets, sites=sites, block=block,
                first_avail=first_avail, first_tokens=first_tokens,
                first_sites=np.array([e.get("i_first", -1) for e in events]),
                doc_id=np.array([e["doc_id"] for e in events]),
                ident_doc_id=np.array([e["ident_doc_id"] for e in events]),
                ident_other_doc=np.array([e["ident_other_doc"] for e in events]),
                subset=np.array([e["subset"] for e in events]),
                ident_subset=np.array([e["ident_subset"] for e in events]),
                n_repeat_sites=np.array([e["n_repeat_sites"] for e in events]),
                doc_tokens=np.array([e["doc_tokens"] for e in events]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--tokenizer", required=True, help="tokenizer.json of EleutherAI/pythia-70m")
    ap.add_argument("--ctx", type=int, required=True)
    ap.add_argument("--n_docs", type=int, required=True)
    ap.add_argument("--max_doc_tokens", type=int, required=True)
    ap.add_argument("--max_pool_docs", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="output prefix; writes <out>.npz and <out>.json")
    a = ap.parse_args()
    events, stats, comp_scanned, comp_selected = mine(a.files, a.tokenizer, a.ctx, a.n_docs, a.max_doc_tokens,
                                                      a.seed, a.max_pool_docs)
    arrs = to_arrays(events, a.ctx, a.seed)
    np.savez_compressed(a.out + ".npz", **arrs)
    meta = dict(config=vars(a), stats=stats, composition_scanned=comp_scanned,
                composition_selected=comp_selected,
                composition_ident_other=dict(Counter(arrs["ident_subset"][arrs["ident_other_doc"]].tolist())),
                file_sha256={p: sha256(p) for p in a.files},
                manifest_sha256=hashlib.sha256(arrs["tokens"].tobytes() + arrs["targets"].tobytes()).hexdigest())
    with open(a.out + ".json", "w") as fh:
        json.dump(meta, fh, indent=1)
    print(json.dumps(dict(stats=stats, manifest_sha256=meta["manifest_sha256"]), indent=1))


if __name__ == "__main__":
    main()
