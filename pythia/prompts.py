"""Matched induction prompt families (PLAN.md P1), generated as token IDs.

A family is one draw of six distinct pool tokens A, B, C, D, E, G, a filler sequence and a decoy position. It is
rendered as six prompts of identical length T = q + 1 (index 0 is the bos token, <|endoftext|> = 0 for Pythia;
index q the query):

    match-S     [bos] f .. D E .. f .. A S .. f .. A        S in {B, C}
    control-S   [bos] f .. A E .. f .. D S .. f .. A
    norepeat-S  [bos] f .. G E .. f .. D S .. f .. A

Slots: decoy key at dk, decoy value (always E) at dv = dk + 1, source key at sk = s - 1, source value S at
s = q - d, query A at q. `decoy-first` puts the decoy pair before the source pair, `source-first` between the
source and the query. Match and control swap the two keys, so for a given S their token multisets are identical.
In control the query A still occurs earlier (followed by E); norepeat replaces that A by G so the query token is
new in context.

Filler fills every other position in order: `random` filler is drawn without replacement from the pool minus
{A..G} (so no token repeats except the designed ones); `natural` filler is a contiguous window of held-out text,
one document per family within a cell, and A..G are drawn from the pool minus the window's tokens.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np

CONDITIONS = ["match-B", "match-C", "control-B", "control-C", "norepeat-B", "norepeat-C"]
COND_NAMES = ["match", "control", "norepeat"]
TOK_NAMES = ["A", "B", "C", "D", "E", "G"]
A, B, C, D, E, G = range(6)
# (decoy key, source key) per condition; decoy value is always E, query always A.
KEYS = {"match": (D, A), "control": (A, D), "norepeat": (G, D)}
BOS = 0          # Pythia's <|endoftext|>; other tokenizers pass their own `bos` to render


@dataclass(frozen=True)
class Cell:
    filler: str      # 'random' | 'natural'
    order: str       # 'decoy-first' | 'source-first'
    q: int           # query index; prompt length T = q + 1
    d: int           # source-query distance, s = q - d
    n: int           # families generated

    @property
    def name(self) -> str:
        return f"{self.filler}_{self.order}_q{self.q}_d{self.d}"

    @property
    def T(self) -> int:
        return self.q + 1

    @property
    def W(self) -> int:
        return self.q - 5     # filler tokens: T minus bos minus five slot tokens


PRIMARY = {"random_decoy-first_q128_d32", "natural_decoy-first_q128_d32"}
DISTANCES = [2, 4, 8, 16, 32, 64, 120]
POSITIONS = [32, 64, 128, 256, 512]


def design(n_primary: int = 16384, n_other: int = 1024) -> list[Cell]:
    """Every cell of the P1 design. Source-first needs d >= 5 (a decoy pair and a filler between source and query)."""
    qd = [(128, d) for d in DISTANCES] + [(q, 16) for q in POSITIONS if q != 128]
    cells = []
    for filler in ("random", "natural"):
        for order in ("decoy-first", "source-first"):
            for q, d in qd:
                if order == "source-first" and d < 5:
                    continue
                c = Cell(filler, order, q, d, 0)
                n = n_primary if c.name in PRIMARY else n_other
                cells.append(Cell(filler, order, q, d, n))
    return cells


def split(n_used: int) -> tuple[slice, slice]:
    """`select` = first 25% of the families used, `eval` = the rest (PLAN.md P1, fixed)."""
    k = n_used // 4
    return slice(0, k), slice(k, n_used)


# ---------------------------------------------------------------------------------------------- generation
def decoy_range(cell: Cell) -> tuple[int, int]:
    """Inclusive range of the decoy key position dk."""
    s = cell.q - cell.d
    if cell.order == "decoy-first":
        lo, hi = 1, s - 4            # dv = dk+1 <= s-3, at least one filler before the source key at s-1
    else:
        lo, hi = s + 2, cell.q - 3   # one filler after S, one before the query
    assert lo <= hi, (cell, lo, hi)
    return lo, hi


def generate(cell: Cell, pool: np.ndarray, rng: np.random.Generator, docs: list[np.ndarray] | None = None) -> dict:
    """Draw `cell.n` families. Returns arrays: tok (n, 6) [A,B,C,D,E,G], filler (n, W), dk (n,), doc, off (n,)."""
    n, W = cell.n, cell.W
    tok = np.zeros((n, 6), np.int64)
    filler = np.zeros((n, W), np.int64)
    doc = np.full(n, -1, np.int64)
    off = np.full(n, -1, np.int64)
    lo, hi = decoy_range(cell)
    dk = rng.integers(lo, hi + 1, size=n)
    if cell.filler == "random":
        for i in range(n):
            x = pool[rng.choice(len(pool), W + 6, replace=False)]
            tok[i], filler[i] = x[:6], x[6:]
    else:
        long = np.array([j for j, t in enumerate(docs) if len(t) >= W])
        assert len(long) >= n, f"only {len(long)} documents with >= {W} tokens for {cell.name}"
        pick = rng.choice(long, n, replace=False)          # one distinct document per family
        for i, j in enumerate(pick):
            o = int(rng.integers(0, len(docs[j]) - W + 1))
            win = docs[j][o:o + W]
            allowed = pool[~np.isin(pool, win)]
            tok[i] = allowed[rng.choice(len(allowed), 6, replace=False)]
            filler[i], doc[i], off[i] = win, j, o
    return dict(tok=tok, filler=filler, dk=dk, doc=doc, off=off)


def positions(cell: Cell, dk: np.ndarray) -> dict:
    """Slot positions per family: dk, dv, sk, s, mid (filler position in (s, q) nearest the midpoint), q."""
    n = len(dk)
    s = cell.q - cell.d
    pos = dict(dk=dk, dv=dk + 1, sk=np.full(n, s - 1), s=np.full(n, s), q=np.full(n, cell.q))
    mid = np.zeros(n, np.int64)
    cand = np.arange(s + 1, cell.q)
    for i in range(n):
        c = cand[(cand != dk[i]) & (cand != dk[i] + 1)]
        mid[i] = c[np.argmin(np.abs(c - (s + cell.q) / 2))]
    pos["mid"] = mid
    return pos


def render(cell: Cell, fam: dict, idx=None, bos: int = BOS) -> tuple[np.ndarray, dict]:
    """Token IDs (n, 6, T) in CONDITIONS order, and the slot positions, for families `idx` (default all); index 0 is `bos`."""
    idx = np.arange(len(fam["dk"])) if idx is None else np.asarray(idx)
    tok, filler, dk = fam["tok"][idx].astype(np.int64), fam["filler"][idx].astype(np.int64), fam["dk"][idx].astype(np.int64)
    n, T = len(idx), cell.T
    pos = positions(cell, dk)
    slot = np.zeros((n, T), bool)
    slot[:, 0] = True
    r = np.arange(n)
    for k in ("dk", "dv", "sk", "s", "q"):
        slot[r, pos[k]] = True
    base = np.zeros((n, T), np.int64)
    base[~slot] = filler.ravel()              # row-major: each row gets its W filler tokens in order
    base[:, 0] = bos
    out = np.repeat(base[:, None], 6, axis=1)
    for ci, c in enumerate(CONDITIONS):
        cond, S = c.split("-")
        kd, ks = KEYS[cond]
        Sidx = B if S == "B" else C
        out[r, ci, pos["dk"]] = tok[:, kd]
        out[r, ci, pos["dv"]] = tok[:, E]
        out[r, ci, pos["sk"]] = tok[:, ks]
        out[r, ci, pos["s"]] = tok[:, Sidx]
        out[r, ci, pos["q"]] = tok[:, A]
    return out, pos


# ---------------------------------------------------------------------------------------------- checks
def check_cell(cell: Cell, fam: dict, n_check: int | None = None, bos: int = BOS) -> dict:
    """Exact structural checks (PLAN.md P2 'exact checks'); raises AssertionError on any failure."""
    idx = np.arange(len(fam["dk"]) if n_check is None else min(n_check, len(fam["dk"])))
    toks, pos = render(cell, fam, idx, bos)
    assert np.all(toks[:, :, 0] == bos)
    tok = fam["tok"][idx].astype(np.int64)
    n = len(idx)
    r = np.arange(n)
    assert toks.shape == (n, 6, cell.T)
    # six distinct special tokens; E differs from B and C by construction
    assert all(len(set(t)) == 6 for t in tok.tolist())
    # match and control: identical multisets for the same S
    for S in (0, 1):
        assert np.array_equal(np.sort(toks[:, 0 + S], 1), np.sort(toks[:, 2 + S], 1))
    # filler free of A..G (positions other than bos and the five slots)
    slot = np.zeros((n, cell.T), bool)
    slot[:, 0] = True
    for k in ("dk", "dv", "sk", "s", "q"):
        slot[r, pos[k]] = True
    fill = toks[:, 0][~slot].reshape(n, -1)
    assert not np.any((fill[:, :, None] == tok[:, None, :]).any(-1))
    # designed tokens at designed positions
    assert np.all(toks[r, :, pos["q"]] == tok[:, [A]])
    assert np.all(toks[r, 0, pos["sk"]] == tok[:, A]) and np.all(toks[r, 2, pos["dk"]] == tok[:, A])
    assert np.all(toks[r, 0, pos["s"]] == tok[:, B]) and np.all(toks[r, 1, pos["s"]] == tok[:, C])
    # only the source token differs between the B and C prompts of a condition
    for c in range(3):
        diff = toks[:, 2 * c] != toks[:, 2 * c + 1]
        assert np.all(diff.sum(1) == 1) and np.all(diff[r, pos["s"]])
    # the query token occurs earlier in match and control, never in norepeat
    nA = (toks[:, :, 1:-1] == tok[:, None, None, A]).sum(-1)
    assert np.all(nA[:, :4] == 1) and np.all(nA[:, 4:] == 0)
    out = {"cell": cell.name, "n_checked": n}
    if cell.filler == "random":
        # no repeated token anywhere except the designed second A
        for ci in range(6):
            srt = np.sort(toks[:, ci, 1:], 1)
            dup = srt[:, 1:] == srt[:, :-1]
            assert np.all(dup.sum(1) == (1 if ci < 4 else 0))
            assert np.all(srt[:, 1:][dup] == np.repeat(tok[:, A], dup.sum(1)))
    return out


def decode_family(cell: Cell, fam: dict, i: int, decode, bos: int = BOS) -> str:
    toks, pos = render(cell, fam, [i], bos)
    names = {int(t): n for n, t in zip(TOK_NAMES, fam["tok"][i])}
    lines = [f"family {i} of {cell.name}: " + ", ".join(f"{n}={decode([int(t)])!r}({int(t)})" for n, t in zip(TOK_NAMES, fam["tok"][i]))
             + f"; positions " + ", ".join(f"{k}={int(v[0])}" for k, v in pos.items())]
    for ci, c in enumerate(CONDITIONS):
        parts = []
        for p, t in enumerate(toks[0, ci].tolist()):
            s = decode([t]).replace("\n", "\\n")
            parts.append(f"[{names[t]}:{s}]" if (t in names and p > 0) else s)
        lines.append(f"  {c:11s}| " + "".join(parts))
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------- storage
def save_manifest(path: str, cells: list[Cell], fams: dict, meta: dict) -> None:
    """Token ids are stored as uint16 when every id fits (Pythia, V = 50 277), else int32 (Llama-3.1 ids reach 128 255)."""
    arrs = {}
    for c in cells:
        f = fams[c.name]
        for k in ("tok", "filler"):
            x = np.asarray(f[k])
            dt = np.uint16 if x.min() >= 0 and x.max() < 2 ** 16 else np.int32
            arrs[f"{c.name}/{k}"] = x.astype(dt)
            assert np.array_equal(arrs[f"{c.name}/{k}"].astype(np.int64), x), (c.name, k)
        arrs[f"{c.name}/dk"] = f["dk"].astype(np.int16)
        arrs[f"{c.name}/doc"] = f["doc"].astype(np.int32)
        arrs[f"{c.name}/off"] = f["off"].astype(np.int32)
    meta = dict(meta, cells=[asdict(c) for c in cells])
    arrs["meta_json"] = np.frombuffer(json.dumps(meta).encode(), np.uint8)
    np.savez_compressed(path, **arrs)


def load_manifest(path: str) -> tuple[list[Cell], dict, dict]:
    """Load one manifest file, or a directory holding several `families_*.npz` (merged in sorted file order)."""
    import os

    paths = [os.path.join(path, f) for f in sorted(os.listdir(path)) if f.startswith("families_") and f.endswith(".npz")] \
        if os.path.isdir(path) else [path]
    cells, fams, meta = [], {}, None
    for p in paths:
        z = np.load(p)
        m = json.loads(bytes(z["meta_json"]).decode())
        cs = [Cell(**c) for c in m["cells"]]
        cells += cs
        fams.update({c.name: {k: z[f"{c.name}/{k}"] for k in ("tok", "filler", "dk", "doc", "off")} for c in cs})
        meta = m if meta is None else meta
    meta = dict(meta, cells=[asdict(c) for c in cells])
    return cells, fams, meta
