"""Inputs of the dense replica (run on a worker). Write to container disk, then `copy` to the global volume.

    python -m dense.fetch data      --out DIR --updates 4200     prefix of the preshuffled training data + idx check
    python -m dense.fetch val       --out DIR --rows 512          held-out rows from pile-uncopyrighted val
    python -m dense.fetch released  --out DIR --steps 0,1,2,...   released pythia-70m checkpoints, HF format
    python -m dense.fetch copy SRC  --out DST                     copy a finished tree to the global volume

`data` downloads bytes [0, updates*1024*4098) of `document-00000-of-00020.bin` with parallel HTTP range requests,
which are exactly the rows read by updates 1..updates (see common.py), and checks the header and the first entries
of `document.idx` (dtype code, row count, row sizes = 2049, pointers = 4098 * i). `val` streams
`val.jsonl.zst` of `monology/pile-uncopyrighted`, tokenizes documents in file order, joins them with the
end-of-document token (id 0) as the training data does, and cuts the stream into rows of 2049 tokens. Each writes a
JSON record of sources, commits and SHA-256 hashes next to its output.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import io
import json
import os
import struct
import time

import numpy as np
import requests

from .common import BATCH_ROWS, DATA_REPO, N_ROWS_TOTAL, ROW


def _url(repo, fname, rev, repo_type="dataset"):
    from huggingface_hub import hf_hub_url
    return hf_hub_url(repo, fname, repo_type=repo_type, revision=rev)


def _get_range(url, a, b, tries=6):
    for t in range(tries):
        try:
            r = requests.get(url, headers={"Range": f"bytes={a}-{b - 1}"}, timeout=120)
            r.raise_for_status()
            assert len(r.content) == b - a, (len(r.content), b - a)
            return r.content
        except Exception as e:  # noqa: BLE001
            if t == tries - 1:
                raise
            print(f"range {a}-{b} failed ({e!r}), retry {t + 1}", flush=True)
            time.sleep(5 * (t + 1))


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def fetch_data(out, updates, workers=32, part=1 << 26):
    from huggingface_hub import HfApi
    os.makedirs(out, exist_ok=True)
    rev = HfApi().dataset_info(DATA_REPO).sha
    # idx header: magic(9) version<Q dtype<B len<Q doc_count<Q, then sizes int32[len], pointers int64[len], doc_idx
    idx_url = _url(DATA_REPO, "document.idx", rev)
    head = _get_range(idx_url, 0, 34 + 4 * 8 + 8 * 8)
    magic = head[:9]
    version, = struct.unpack("<Q", head[9:17])
    dtype_code, = struct.unpack("<B", head[17:18])
    n, ndoc = struct.unpack("<QQ", head[18:34])
    sizes0 = np.frombuffer(head[34:34 + 32], dtype=np.int32)
    ptr_off = 34 + 4 * n
    ptrs0 = np.frombuffer(_get_range(idx_url, ptr_off, ptr_off + 64), dtype=np.int64)
    sizes_end = np.frombuffer(_get_range(idx_url, 34 + 4 * (n - 8), 34 + 4 * n), dtype=np.int32)
    idx = dict(magic=magic.decode("latin1"), version=version, dtype_code=dtype_code, n_rows=n, doc_count=ndoc,
               first_sizes=sizes0.tolist(), last_sizes=sizes_end.tolist(), first_pointers=ptrs0.tolist())
    print("idx header:", idx, flush=True)
    assert magic == b"MMIDIDX\x00\x00" and dtype_code == 8, "expected Megatron mmap index with uint16 tokens"
    assert n == N_ROWS_TOTAL and (sizes0 == ROW).all() and (sizes_end == ROW).all()
    assert (ptrs0 == 2 * ROW * np.arange(8)).all()

    nbytes = updates * BATCH_ROWS * ROW * 2
    path = os.path.join(out, f"train_rows_u{updates}.bin")
    url = _url(DATA_REPO, "document-00000-of-00020.bin", rev)
    t0 = time.time()
    if not (os.path.exists(path) and os.path.getsize(path) == nbytes and os.path.exists(path + ".json")):
        fd = os.open(path + ".part", os.O_RDWR | os.O_CREAT)
        os.ftruncate(fd, nbytes)
        spans = [(a, min(a + part, nbytes)) for a in range(0, nbytes, part)]

        def job(ab):
            os.pwrite(fd, _get_range(url, *ab), ab[0])
            return ab[1] - ab[0]

        done = 0
        with cf.ThreadPoolExecutor(workers) as ex:
            for k in ex.map(job, spans):
                done += k
                if done % (1 << 32) < part:
                    print(f"{done / 1e9:.1f} / {nbytes / 1e9:.1f} GB, {done / 1e6 / (time.time() - t0):.0f} MB/s",
                          flush=True)
        os.fsync(fd)
        os.close(fd)
        os.replace(path + ".part", path)
    secs = time.time() - t0
    rows = np.memmap(path, dtype=np.uint16, mode="r").reshape(-1, ROW)
    rec = dict(repo=DATA_REPO, revision=rev, file="document-00000-of-00020.bin", bytes=nbytes, updates=updates,
               rows=int(rows.shape[0]), idx=idx, seconds=round(secs, 1), sha256=sha256(path),
               first_row_head=rows[0, :16].tolist(), max_token=int(rows[: 64 * BATCH_ROWS].max()))
    json.dump(rec, open(path + ".json", "w"), indent=1)
    print(json.dumps({k: v for k, v in rec.items() if k != "idx"}), flush=True)


def fetch_val(out, nrows):
    import zstandard
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer
    os.makedirs(out, exist_ok=True)
    repo = "monology/pile-uncopyrighted"
    rev = HfApi().dataset_info(repo).sha
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")
    url = _url(repo, "val.jsonl.zst", rev)
    need = nrows * ROW
    stream, ndoc = [], 0
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        reader = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(r.raw), encoding="utf-8")
        for line in reader:
            ids = tok(json.loads(line)["text"])["input_ids"]
            stream.extend(ids + [0])           # documents joined by <|endoftext|> (id 0), as in training
            ndoc += 1
            if len(stream) >= need:
                break
    arr = np.array(stream[:need], dtype=np.uint16).reshape(nrows, ROW)
    path = os.path.join(out, f"val_rows_{nrows}.npy")
    np.save(path, arr)
    rec = dict(repo=repo, revision=rev, file="val.jsonl.zst", documents_read=ndoc, rows=nrows, row_len=ROW,
               tokenizer="EleutherAI/pythia-70m", sha256=sha256(path))
    json.dump(rec, open(path + ".json", "w"), indent=1)
    print(json.dumps(rec), flush=True)


def fetch_released(out, steps, model="EleutherAI/pythia-70m"):
    from huggingface_hub import snapshot_download
    from pythia.model import revision_hashes
    hashes = revision_hashes(model)
    os.makedirs(out, exist_ok=True)

    def one(s):
        d = os.path.join(out, f"step{s}")
        if os.path.exists(os.path.join(d, "DONE")):
            return s
        snapshot_download(model, revision=f"step{s}", local_dir=d, allow_patterns=["*.json", "*.safetensors"])
        json.dump(dict(model=model, revision=f"step{s}", commit=hashes[f"step{s}"]), open(os.path.join(d, "source.json"), "w"))
        open(os.path.join(d, "DONE"), "w").close()
        return s

    for s in steps:        # sequential: snapshot_download's progress bars are not thread-safe
        print("released", one(s), flush=True)


MARKERS = ("DONE", "TRAIN_DONE")


def copy_tree(src, dst, skip=("resume.pt", "resume.pt.tmp")):
    """Copy a finished folder tree onto the global volume, which refuses renames and in-place overwrites: plain
    writes, files already present with the same size are left alone, and marker files (DONE, TRAIN_DONE) are copied
    only after every other file of the tree, deepest folders first, so a marker on the volume means everything
    below its folder is complete."""
    import shutil
    n = 0
    for markers in (False, True):
        for root, dirs, files in os.walk(src, topdown=not markers):
            out = os.path.join(dst, os.path.relpath(root, src))
            os.makedirs(out, exist_ok=True)
            for f in sorted(files):
                if f in skip or f.endswith(".part") or (f in MARKERS) != markers:
                    continue
                s_, d_ = os.path.join(root, f), os.path.join(out, f)
                if os.path.exists(d_) and os.path.getsize(d_) == os.path.getsize(s_):
                    continue
                shutil.copyfile(s_, d_)
                n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["data", "val", "released", "copy"])
    ap.add_argument("src", nargs="?")
    ap.add_argument("--out", required=True)
    ap.add_argument("--updates", type=int, default=4200)
    ap.add_argument("--rows", type=int, default=512)
    ap.add_argument("--steps", default="")
    a = ap.parse_args()
    if a.what == "data":
        fetch_data(a.out, a.updates)
    elif a.what == "val":
        fetch_val(a.out, a.rows)
    elif a.what == "released":
        fetch_released(a.out, [int(s) for s in a.steps.split(",")])
    else:
        print(f"copied {copy_tree(a.src, a.out)} files {a.src} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
