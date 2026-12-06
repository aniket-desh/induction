"""Run every training checkpoint of a Pythia model on the mined natural-text manifests (GPU worker only).

Per checkpoint, manifest (context length), group and document it records at the prediction site (the last input
position): the target's log-probability, its rank among all output logits (0 = top-1), top-1 correctness and the
predictive entropy; and the activations at these sites (PLAN.md P0), all taken with forward hooks:

    emb             output of gpt_neox.embed_in (resid_pre_0; Pythia has rotary positions, no position embedding)
    resid_post_l    output of block l, l = 0..n_layers-1, before the final LayerNorm
    ln_final        output of gpt_neox.final_layer_norm, the input to the unembedding

HF `output_hidden_states` returns [emb, resid_post_0, ..., resid_post_{n-2}, ln_final]: its last entry is after the
final LayerNorm, so resid_post_{n-1} comes only from the hook. The checks below verify this correspondence. Li et
al. (§2) use "the representation of the final token at the last layer"; with HF that is hidden_states[-1], i.e.
ln_final here, and resid_post_{n-1} is the same state before the final norm.

From the activations it computes, per site and group, the spectral statistics of spectra.py on the full sample and
on the 32 delete-one-block jackknife replicates (blocks fixed in the manifest), and saves full-sample eigenvalues.
Results are written one file per checkpoint as soon as it finishes; existing files are skipped (resumable).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time

import numpy as np
import torch

from spectra import stats_from_eigs, unbiased_trace_moments

B_JACK = 32


def step_revisions(model_name):
    from huggingface_hub import HfApi

    refs = HfApi().list_repo_refs(model_name)
    revs = {b.name: b.target_commit for b in refs.branches if re.fullmatch(r"step\d+", b.name)}
    return dict(sorted(revs.items(), key=lambda kv: int(kv[0][4:])))


class Hooked:
    """A GPTNeoXForCausalLM with forward hooks that keep the last-position activation at every site."""

    def __init__(self, model):
        self.model = model
        self.unembed = model.get_output_embeddings()   # embed_out (renamed in newer transformers)
        nx = model.gpt_neox
        self.n_layers = len(nx.layers)
        self.sites = ["emb"] + [f"resid_post_{l}" for l in range(self.n_layers)] + ["ln_final"]
        self.cache, self.full = {}, False

        def keep(name):
            def hook(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                self.cache[name] = h if self.full else h[:, -1, :]
            return hook

        def keep_ln(mod, inp, out):
            self.cache["ln_final_in"] = inp[0] if self.full else inp[0][:, -1, :]
            self.cache["ln_final"] = out if self.full else out[:, -1, :]

        nx.embed_in.register_forward_hook(keep("emb"))
        for l, layer in enumerate(nx.layers):
            layer.register_forward_hook(keep(f"resid_post_{l}"))
        nx.final_layer_norm.register_forward_hook(keep_ln)

    @torch.no_grad()
    def run(self, ids):
        """ids: (n, T) long on GPU. Returns last-position logits (n, V) float32 and acts (n, n_sites, d)."""
        self.cache, self.full = {}, False
        self.model.gpt_neox(input_ids=ids)
        acts = torch.stack([self.cache[s] for s in self.sites], 1).float()
        logits = self.unembed(self.cache["ln_final"]).float()
        return logits, acts

    @torch.no_grad()
    def checks(self, ids):
        """Max |difference| between hooks, output_hidden_states and full-model logits on a few prompts."""
        self.cache, self.full = {}, True
        out = self.model(input_ids=ids, output_hidden_states=True)
        hs, c, L = out.hidden_states, self.cache, self.n_layers
        r = {"n_hidden_states": len(hs),
             "hs0_vs_emb": (hs[0] - c["emb"]).abs().max().item(),
             "hs_last_vs_ln_final": (hs[-1] - c["ln_final"]).abs().max().item(),
             "hs_last_vs_resid_post_last": (hs[-1] - c[f"resid_post_{L-1}"]).abs().max().item(),
             "ln_final_input_vs_resid_post_last": (c["ln_final_in"] - c[f"resid_post_{L-1}"]).abs().max().item(),
             "logits_vs_unembed_ln_final": (out.logits - self.unembed(c["ln_final"])).abs().max().item(),
             "logit_scale": out.logits.abs().max().item()}
        r["hs_l_plus_1_vs_resid_post_l"] = max((hs[l + 1] - c[f"resid_post_{l}"]).abs().max().item()
                                               for l in range(L - 1))
        self.full = False
        return r


def spectral(acts_g, block, dev):
    """acts_g: (N, S, d) float32 on GPU for one group. Returns stats (S, B+1, 6) and full eigenvalues (S, d)."""
    N, S, d = acts_g.shape
    blk = torch.as_tensor(block, device=dev)
    out_stats, out_eigs = [], []
    for s in range(S):
        X = acts_g[:, s, :].double()
        n = torch.zeros(B_JACK, device=dev, dtype=torch.float64).index_add_(0, blk, torch.ones(N, device=dev, dtype=torch.float64))
        s1 = torch.zeros(B_JACK, d, device=dev, dtype=torch.float64).index_add_(0, blk, X)
        s2 = torch.stack([X[blk == b].T @ X[blk == b] for b in range(B_JACK)])
        nn = torch.cat([n.sum()[None], n.sum() - n])
        S1 = torch.cat([s1.sum(0)[None], s1.sum(0)[None] - s1])
        S2 = torch.cat([s2.sum(0)[None], s2.sum(0)[None] - s2])
        mu = S1 / nn[:, None]
        covs = S2 / nn[:, None, None] - mu[:, :, None] * mu[:, None, :]
        lam = torch.linalg.eigvalsh(0.5 * (covs + covs.transpose(1, 2))).cpu().numpy()
        out_stats.append(stats_from_eigs(lam))
        out_eigs.append(lam[0][::-1].astype(np.float32))
    return np.stack(out_stats), np.stack(out_eigs)


def pr_vs_n(acts_g, seed=0):
    """PR, entropy rank (plug-in) and the unbiased-moment PR on nested random subsets of N/8, N/4, N/2, N rows."""
    N, S, d = acts_g.shape
    perm = torch.as_tensor(np.random.default_rng(seed).permutation(N), device=acts_g.device)
    rows = []
    for frac in (8, 4, 2, 1):
        n = N // frac
        sub = acts_g[perm[:n]].double()
        for s in range(S):
            X = sub[:, s, :]
            Xc = X - X.mean(0)
            lam = torch.linalg.eigvalsh(Xc.T @ Xc / n).cpu().numpy()
            pr, er = stats_from_eigs(lam)[:2]
            t1, t2 = unbiased_trace_moments(X.cpu().numpy(), seed=seed)
            rows.append((n, s, pr, er, t1**2 / t2))
    return np.array(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-70m")
    ap.add_argument("--manifests", nargs="+", required=True, help="manifest prefixes (mine.py --out)")
    ap.add_argument("--steps", default="all", help="'all' or comma-separated step numbers")
    ap.add_argument("--proc", type=int, default=0)
    ap.add_argument("--nprocs", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save_acts", default="0,512,1000,143000")
    ap.add_argument("--pr_vs_n", default="0,512,1000,143000")
    ap.add_argument("--check_steps", default="0,1000,143000")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--spec_sites", default="all",
                    help="'all' or comma-separated site names for the spectra (resid_post_last = the last block); "
                         "behaviour and saved activations always use every site")
    a = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = "cuda"
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(os.path.join(a.out, "acts"), exist_ok=True)
    revs = step_revisions(a.model)
    if a.proc == 0:
        json.dump(dict(model=a.model, revisions=revs), open(os.path.join(a.out, "revisions.json"), "w"), indent=1)
    steps = [int(k[4:]) for k in revs] if a.steps == "all" else [int(s) for s in a.steps.split(",")]
    missing = [s for s in steps if f"step{s}" not in revs]
    if missing:
        print(f"steps without a branch in {a.model}, skipped: {missing}", flush=True)
    steps = sorted(s for s in steps if f"step{s}" in revs)[a.proc::a.nprocs]
    save_acts = {int(s) for s in a.save_acts.split(",") if s}
    prn_steps = {int(s) for s in a.pr_vs_n.split(",") if s}
    check_steps = {int(s) for s in a.check_steps.split(",") if s}
    mans = []
    for m in a.manifests:
        z = np.load(m + ".npz")
        mans.append(dict(name=os.path.basename(m), tokens=z["tokens"].astype(np.int64), targets=z["targets"],
                         block=z["block"], samedoc=~z["ident_other_doc"], meta=json.load(open(m + ".json")),
                         first_avail=z["first_avail"] if "first_avail" in z.files else None,
                         first_tokens=z["first_tokens"].astype(np.int64) if "first_avail" in z.files else None))

    from transformers import GPTNeoXForCausalLM

    progress = os.environ.get("ORCH_PROGRESS")
    for k, step in enumerate(steps):
        path = os.path.join(a.out, f"step{step:06d}.npz")
        if os.path.exists(path):
            continue
        t0 = time.time()
        rev = f"step{step}"
        for attempt in range(5):  # transient Hub errors: retry with backoff, then let the process fail
            try:
                model = GPTNeoXForCausalLM.from_pretrained(a.model, revision=rev, torch_dtype=torch.float32).to(dev).eval()
                break
            except Exception as err:  # noqa: BLE001
                if attempt == 4:
                    raise
                print(f"load {rev} failed ({err!r}); retrying", flush=True)
                time.sleep(30 * (attempt + 1))
        t_load = time.time() - t0
        hk = Hooked(model)
        last = f"resid_post_{hk.n_layers - 1}"
        spec_names = hk.sites if a.spec_sites == "all" else \
            [last if n == "resid_post_last" else n for n in a.spec_sites.split(",")]
        si = [hk.sites.index(n) for n in spec_names]
        # info["sites"] names the sites of every stats array; act_sites those of the saved activations
        res, info = {}, dict(model=a.model, revision=rev, commit=revs.get(rev), load_s=round(t_load, 1),
                             sites=spec_names, act_sites=hk.sites, groups=["repeat", "random_nonrepeat", "ident_target"])
        if step in check_steps:
            ids = torch.as_tensor(mans[0]["tokens"][0, :16], device=dev)
            info["checks"] = hk.checks(ids)
        for man in mans:
            tag = man["name"]
            G, N, T = man["tokens"].shape
            ids_all = torch.as_tensor(man["tokens"].reshape(G * N, T))
            tgt_all = torch.as_tensor(man["targets"].reshape(G * N), device=dev)
            acts = torch.empty(G * N, len(hk.sites), model.config.hidden_size, device=dev)
            lp = torch.empty(G * N, device=dev); rank = torch.empty(G * N, device=dev, dtype=torch.long)
            ent = torch.empty(G * N, device=dev)
            def behaviour(ids, tgt):
                """Last-position activations, target log-prob, target rank (0 = top-1), predictive entropy."""
                logits, ac = hk.run(ids)
                logp = torch.log_softmax(logits, -1)
                lt = logits.gather(1, tgt[:, None])
                return (ac, logp.gather(1, tgt[:, None])[:, 0], (logits > lt).sum(1), -(logp.exp() * logp).sum(1))

            for i in range(0, G * N, a.batch):
                sl = slice(i, i + a.batch)
                acts[sl], lp[sl], rank[sl], ent[sl] = behaviour(ids_all[sl].to(dev), tgt_all[sl])
            acts = acts.view(G, N, len(hk.sites), -1)
            st, eg = zip(*[spectral(acts[g][:, si], man["block"], dev) for g in range(G)])
            res[f"{tag}/logprob"] = lp.view(G, N).cpu().numpy()
            res[f"{tag}/rank"] = rank.view(G, N).cpu().numpy().astype(np.int32)
            res[f"{tag}/entropy"] = ent.view(G, N).cpu().numpy()
            res[f"{tag}/stats"] = np.stack(st, 1)   # (S, G, B+1, 6); replicate 0 = full sample
            res[f"{tag}/eigs"] = np.stack(eg, 1)    # (S, G, d)
            # sensitivity subset fixed before the full run: documents whose identical-target control is from the
            # same document (all three groups restricted to those documents, same blocks)
            msk = torch.as_tensor(man["samedoc"], device=dev)
            st2, _ = zip(*[spectral(acts[g][msk][:, si], man["block"][man["samedoc"]], dev) for g in range(G)])
            res[f"{tag}/stats_samedoc"] = np.stack(st2, 1)
            if man["first_avail"] is not None:
                # first-occurrence control on the documents where it exists; spectra of all four groups on those rows
                fa = man["first_avail"]
                ids_f = torch.as_tensor(man["first_tokens"][fa])
                tgt_f = torch.as_tensor(man["targets"][0][fa], device=dev)
                outs = [behaviour(ids_f[i:i + a.batch].to(dev), tgt_f[i:i + a.batch]) for i in range(0, len(ids_f), a.batch)]
                acts_f = torch.cat([o[0] for o in outs])
                res[f"{tag}/first_logprob"] = torch.cat([o[1] for o in outs]).cpu().numpy()
                res[f"{tag}/first_rank"] = torch.cat([o[2] for o in outs]).cpu().numpy().astype(np.int32)
                res[f"{tag}/first_entropy"] = torch.cat([o[3] for o in outs]).cpu().numpy()
                fmask = torch.as_tensor(fa, device=dev)
                four = [acts[g][fmask] for g in range(G)] + [acts_f]
                st3, _ = zip(*[spectral(x[:, si], man["block"][fa], dev) for x in four])
                res[f"{tag}/stats_firstocc"] = np.stack(st3, 1)   # (S, 4, B+1, 6): repeat, random, ident, first
                if step in save_acts:
                    np.save(os.path.join(a.out, "acts", f"{tag}_first_step{step:06d}.npy"), acts_f.half().cpu().numpy())
                del acts_f, four
            if step in prn_steps:
                res[f"{tag}/pr_vs_n"] = np.stack([pr_vs_n(acts[g][:, si]) for g in range(G)])  # (G, rows, 5)
            if step in save_acts:
                np.save(os.path.join(a.out, "acts", f"{tag}_step{step:06d}.npy"), acts.half().cpu().numpy())
        info["seconds"] = round(time.time() - t0, 1)
        np.savez_compressed(path + ".tmp.npz", info=json.dumps(info), **res)
        os.replace(path + ".tmp.npz", path)
        print(json.dumps({k2: v for k2, v in info.items() if k2 != "sites"}), flush=True)
        if progress:
            n_done = len([f for f in os.listdir(a.out) if f.startswith("step") and f.endswith(".npz") and "tmp" not in f])
            with open(progress, "w") as fh:
                fh.write(f"{n_done} of {len(revs)} checkpoint files written (proc {a.proc} last did step {step} in {info['seconds']} s)\n")
        del model, hk, acts
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
