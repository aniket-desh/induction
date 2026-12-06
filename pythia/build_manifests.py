"""Build the token pool and every prompt family of the P1 design, once; the result is reused at every checkpoint.

Held-out text is `monology/pile-uncopyrighted` (the Pile's validation and test files with the copyright-removed
subsets dropped). Unigram counts come from the first --count_tokens tokens of val.jsonl.zst; natural-filler
windows come from test.jsonl.zst, so the two uses never share a document.

Token pool: every id < V = len(tokenizer) that is not a special or added token (`tok.added_tokens_decoder`: for
Pythia <|endoftext|>=0, <|padding|>=1 and the whitespace runs 50254..50276; for Llama-3.1 128000..128255), dropping
tokens that decode to whitespace only or to an invalid UTF-8 fragment, ranked by held-out count; the pool is the
frequency ranks [band_lo, band_hi) of that list (a middle band: no function words, nothing that almost never occurs).
For Pythia this is the original range 2..50276 (every added token there is whitespace), so the pool is unchanged;
`counts` in pool.npz now has length len(tokenizer) = 50 277 for Pythia instead of the model's padded 50 304 (the
dropped ids are never produced by the tokenizer, so their counts were zero).

Cell i of `prompts.design()` always uses rng seed [seed, i], so `--cells primary` reproduces the primary cells of a
full build exactly.

    python -m pythia.build_manifests --out DIR      (writes families_random.npz, families_natural.npz, pool.npz)
    python -m pythia.build_manifests --tokenizer /path/to/llama/snapshot --cells primary --n_primary 2048 --out DIR
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import time

import numpy as np

from . import prompts as P


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def iter_docs(path):
    import zstandard

    with open(path, "rb") as f:
        r = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(f), encoding="utf-8")
        for line in r:
            yield json.loads(line)["text"]


def load_tokenizer(name: str):
    """A Hub id via AutoTokenizer; a local directory (e.g. a cached snapshot of a gated repo) via PreTrainedTokenizerFast."""
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    return PreTrainedTokenizerFast.from_pretrained(name) if os.path.isdir(name) else AutoTokenizer.from_pretrained(name)


def bos_id(tok) -> int:
    """Token at index 0 of every prompt: the tokenizer's bos (Pythia: <|endoftext|> = 0 = prompts.BOS)."""
    return int(tok.bos_token_id) if tok.bos_token_id is not None else P.BOS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--tokenizer", default="EleutherAI/pythia-70m", help="Hub id or local tokenizer directory")
    ap.add_argument("--cells", default="all", choices=["all", "primary"], help="primary = the two cells in prompts.PRIMARY")
    ap.add_argument("--n_primary", type=int, default=16384)
    ap.add_argument("--n_other", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--count_tokens", type=int, default=30_000_000)
    ap.add_argument("--band_lo", type=int, default=1000)
    ap.add_argument("--band_hi", type=int, default=11000)
    ap.add_argument("--n_docs", type=int, default=40000)
    ap.add_argument("--doc_max_tokens", type=int, default=2048)
    a = ap.parse_args()

    from huggingface_hub import HfApi, hf_hub_download

    t0 = time.time()
    repo = "monology/pile-uncopyrighted"
    ds_sha = HfApi().dataset_info(repo).sha
    files = {k: hf_hub_download(repo, f"{k}.jsonl.zst", repo_type="dataset", revision=ds_sha) for k in ("val", "test")}
    hashes = {k: sha256(v) for k, v in files.items()}
    tokzr = load_tokenizer(a.tokenizer)
    bos = bos_id(tokzr)
    print(f"downloaded {time.time() - t0:.0f}s", hashes, flush=True)

    # unigram counts on val
    V = len(tokzr)
    counts = np.zeros(V, np.int64)
    batch, total, ndoc = [], 0, 0
    for text in iter_docs(files["val"]):
        batch.append(text)
        if len(batch) == 512:
            for ids in tokzr(batch, add_special_tokens=False)["input_ids"]:
                counts += np.bincount(ids, minlength=V)[:V]
                total += len(ids)
            ndoc += len(batch)
            batch = []
            if total >= a.count_tokens:
                break
    print(f"counted {total} tokens from {ndoc} val docs, {time.time() - t0:.0f}s", flush=True)

    ok = np.ones(V, bool)
    ok[list(tokzr.added_tokens_decoder)] = False
    for t in np.where(ok)[0].tolist():
        s = tokzr.decode([t])
        if s.strip() == "" or "�" in s:
            ok[t] = False
    cand = np.where(ok & (counts > 0))[0]
    order = cand[np.argsort(-counts[cand], kind="stable")]
    pool = np.sort(order[a.band_lo:a.band_hi])
    pool_info = dict(band=[a.band_lo, a.band_hi], size=int(len(pool)), n_candidates=int(len(cand)),
                     count_at_band_lo=int(counts[order[a.band_lo]]), count_at_band_hi=int(counts[order[a.band_hi - 1]]),
                     tokens_counted=int(total), val_docs_counted=int(ndoc))
    print("pool", pool_info, flush=True)

    # natural-filler documents from test (int32: ids < 2^31 for any tokenizer, half the memory of int64)
    docs = []
    batch = []
    for text in iter_docs(files["test"]):
        batch.append(text)
        if len(batch) == 512:
            docs += [np.array(ids[: a.doc_max_tokens], np.int32) for ids in tokzr(batch, add_special_tokens=False)["input_ids"]]
            batch = []
            if len(docs) >= a.n_docs:
                break
    print(f"tokenized {len(docs)} test docs, {time.time() - t0:.0f}s", flush=True)

    cells = []
    fams = {}
    for i, c in enumerate(P.design(a.n_primary, a.n_other)):
        if a.cells == "primary" and c.name not in P.PRIMARY:
            continue
        cells.append(c)
        fams[c.name] = P.generate(c, pool, np.random.default_rng([a.seed, i]), docs)
        P.check_cell(c, fams[c.name], bos=bos)
        print(f"cell {c.name}: {c.n} families, checks passed, {time.time() - t0:.0f}s", flush=True)

    meta = dict(seed=a.seed, dataset=repo, dataset_commit=ds_sha, file_sha256=hashes, tokenizer=a.tokenizer, bos_id=bos,
                V=V, cells_built=a.cells, pool_info=pool_info, n_docs=len(docs), doc_max_tokens=a.doc_max_tokens,
                note="doc/off index the first n_docs documents of test.jsonl.zst, tokenized without special tokens")
    os.makedirs(a.out, exist_ok=True)
    for filler in ("random", "natural"):     # one file per filler type keeps each under 20 MB for git
        P.save_manifest(f"{a.out}/families_{filler}.npz", [c for c in cells if c.filler == filler], fams, meta)
    np.savez_compressed(f"{a.out}/pool.npz", pool=pool, counts=counts)
    json.dump(meta, open(f"{a.out}/manifest_meta.json", "w"), indent=1)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
