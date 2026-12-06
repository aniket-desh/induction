"""Next-token logits at every key of the rebinding task (rebind/data.py).

    python -m rebind.run --model EleutherAI/pythia-70m --out experiments/rebind-logits/pythia-70m

To avoid (batch, T, V) logits, each batch computes h = base_model(ids).last_hidden_state
(final norm included), gathers the key positions and unembeds only those rows:
logits = get_output_embeddings()(h[b, pos]). Check 2 verifies this equals model(ids).logits.
Right padding is safe because the model is causal; check 3 verifies it.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from rebind import data

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n1", default="1,2,4,8,16")
ap.add_argument("--n2", type=int, default=16)
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--gap", default="2,6")
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--device", default="cpu")
ap.add_argument("--dtype", default="float32")
ap.add_argument("--revision", default=None)
args = ap.parse_args()
n1s = [int(x) for x in args.n1.split(",")]
gap = tuple(int(x) for x in args.gap.split(","))

DT = dict(prompt=np.int32, n1=np.int16, n2=np.int16, key=np.int8, phase=np.int8, final=bool,
          a=np.int16, e=np.int16, c_old=np.int16, c_new=np.int16, pos=np.int32, old_id=np.int32,
          new_id=np.int32, logit_old=np.float32, logit_new=np.float32, lse=np.float32,
          logit_mean=np.float32, logit_max=np.float32, top1=np.int8)


def readout(ids, b, pos, old, new):
    """ids (B, T); rows at (b, pos) with value ids old, new -> per-row stats and the (R, V) logits."""
    h = model.base_model(input_ids=ids.to(args.device)).last_hidden_state
    z = unembed(h[b, pos]).float().cpu()                                  # (R, V)
    old, new = torch.as_tensor(old), torch.as_tensor(new)
    am = z.argmax(1)
    top1 = torch.where(am == old, 0, torch.where(am == new, 1, 2))
    return dict(logit_old=z.gather(1, old[:, None])[:, 0], logit_new=z.gather(1, new[:, None])[:, 0],
                lse=z.logsumexp(1), logit_mean=z.mean(1), logit_max=z.max(1).values, top1=top1), z


t0 = time.time()
torch.set_num_threads(2)
os.makedirs(args.out, exist_ok=True)
tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
# Load in the checkpoint's stored dtype, move, then cast: an 8B model stored in bf16 never needs 32 GB of host RAM,
# and widening to --dtype on the device is exact, so the weights equal a direct load in --dtype.
model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype="auto")
model = model.to(args.device).to(getattr(torch, args.dtype)).eval()
unembed = model.get_output_embeddings()
bos = tok.bos_token_id
P = data.pool(tok)
print(f"model {args.model}  bos={bos}  pool={len(P)}  ids {P[0]}..{P[-1]}", flush=True)

rows, prompts, checks, offset = [], [], {}, 0
with torch.inference_mode():
    for n1 in n1s:
        out = data.generate(n1, args.n2, args.n, P, np.random.default_rng([args.seed, n1]), gap, bos)
        data.check(out, n1, args.n2)                                       # check 1
        stats = []
        for s in range(0, args.n, args.batch):
            sel = (out["prompt"] >= s) & (out["prompt"] < s + args.batch)
            L = out["length"][s:s + args.batch]
            ids = torch.from_numpy(out["ids"][s:s + args.batch, :L.max()])
            b, pos = torch.from_numpy(out["prompt"][sel] - s), torch.from_numpy(out["pos"][sel])
            st, z = readout(ids, b, pos, out["old_id"][sel], out["new_id"][sel])
            if not checks:
                full = model(input_ids=ids.to(args.device)).logits[b, pos].float().cpu()
                checks["unembed_maxdiff"] = (full - z).abs().max().item()       # check 2
                i = int(L.argmin())                                       # most padded prompt
                m = (b == i).numpy()
                alone, _ = readout(ids[i:i + 1, :L[i]], torch.zeros(int(m.sum()), dtype=torch.long),
                                   pos[m], out["old_id"][sel][m], out["new_id"][sel][m])
                checks["padding_maxdiff"] = max((alone[k] - st[k][m]).abs().max().item()
                                                for k in ("logit_old", "logit_new", "lse"))  # check 3
                # fp32 SDPA reductions depend on sequence length T, so the absolute diff scales with
                # the logit magnitude (pythia-70m: |logit| up to ~1e3); in float64 it is ~1e-11.
                checks["padding_logit_scale"] = z[m].abs().max().item()
                checks["padding_reldiff"] = checks["padding_maxdiff"] / checks["padding_logit_scale"]
                print(f"check 1 data.check ok; check 2 unembed max|diff| {checks['unembed_maxdiff']:.2e}; "
                      f"check 3 padding (prompt len {L[i]} in batch T={L.max()}) max|diff| "
                      f"{checks['padding_maxdiff']:.2e}, / max|logit| {checks['padding_logit_scale']:.1f} "
                      f"= {checks['padding_reldiff']:.2e}", flush=True)
                # 1e-2 logits: above fp32 rounding on every model tried (<= 2.5e-3), far below a real leak from padding
                assert checks["unembed_maxdiff"] < 1e-3 and checks["padding_maxdiff"] < 1e-2
            stats.append({k: v.numpy() for k, v in st.items()})
        r = {k: out[k] for k in data.ROW_FIELDS}
        r["prompt"] = r["prompt"] + offset
        r["n1"], r["n2"] = np.full(len(r["pos"]), n1), np.full(len(r["pos"]), args.n2)
        r.update({k: np.concatenate([x[k] for x in stats]) for k in stats[0]})
        rows.append(r)
        prompts.append(dict(prompt_n1=np.full(args.n, n1), length=out["length"], tok4=out["tok4"],
                            ids=out["ids"]))
        offset += args.n
        print(f"n1={n1:3d}  prompts {args.n}  rows {len(r['pos'])}  T {out['length'].min()}..{out['length'].max()}"
              f"  elapsed {time.time() - t0:.0f}s", flush=True)

R = {k: np.concatenate([r[k] for r in rows]).astype(dt) for k, dt in DT.items()}
T = max(p["ids"].shape[1] for p in prompts)
ids = np.full((offset, T), -1, dtype=np.int32)
length = np.concatenate([p["length"] for p in prompts]).astype(np.int32)
for p, row in enumerate(r for q in prompts for r in q["ids"]):           # global prompt order
    ids[p, :length[p]] = row[:length[p]]

# check 4: at the first key of a prompt (neither value seen yet) B and E are exchangeable
m = (R["a"] == 0) & (R["e"] == 0) & (R["c_old"] == 0) & (R["c_new"] == 0)
d = (R["logit_new"] - R["logit_old"])[m].astype(np.float64)
null = dict(n=int(m.sum()), mean=d.mean(), se=d.std(ddof=1) / np.sqrt(len(d)))
null["z"] = null["mean"] / null["se"]
checks["null"] = null
print(f"check 4 symmetry null: n={null['n']}  mean LD={null['mean']:.4f}  SE={null['se']:.4f}  z={null['z']:.2f}"
      + ("" if null["n"] >= 100 else "  (n < 100: |z| assertion skipped)"), flush=True)
if null["n"] >= 100:
    assert abs(null["z"]) < 4

np.savez_compressed(os.path.join(args.out, "readouts.npz"), **R, ids=ids, length=length,
                    prompt_n1=np.concatenate([p["prompt_n1"] for p in prompts]).astype(np.int16),
                    tok4=np.concatenate([p["tok4"] for p in prompts]).astype(np.int32))
commit = getattr(model.config, "_commit_hash", None)
if commit is None and not os.path.isdir(args.model):  # transformers 5 dropped _commit_hash: the cached config.json
    from huggingface_hub import hf_hub_download         # sits at .../snapshots/<commit>/config.json
    commit = os.path.basename(os.path.dirname(
        hf_hub_download(args.model, "config.json", revision=args.revision, local_files_only=True)))
cfg = dict(vars(args), commit=commit, torch=torch.__version__,
           transformers=transformers.__version__, numpy=np.__version__, bos=bos, pool_size=len(P),
           n_rows=len(R["pos"]), n_prompts=offset, checks=checks, wall_s=time.time() - t0)
with open(os.path.join(args.out, "config.json"), "w") as f:
    json.dump(cfg, f, indent=1)
print(f"wrote {args.out}  rows {len(R['pos'])}  prompts {offset}  wall {cfg['wall_s']:.0f}s")
