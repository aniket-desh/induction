"""Pythia (GPT-NeoX) forward pass with named hook sites, loaded from Hugging Face checkpoint branches.

The forward pass is written out here instead of hooking `transformers` internals, so the hook sites do not depend
on the installed library version. `checks.py` verifies it reproduces `GPTNeoXForCausalLM` logits and hidden states
at three revisions.

Block l of GPT-NeoX with parallel residual (all Pythia models):

    x_{l+1} = x_l + Attn_l(LN1_l(x_l)) + MLP_l(LN2_l(x_l))
    Attn:  q, k, v = per-head slices of W_qkv h + b_qkv;  rotary on the first `rd` dims of q and k;
           A = softmax(q k^T / sqrt(hs) + causal mask);  z = A v;  out = W_O concat_h(z_h) + b_O
    MLP:   W_out gelu(W_in h + b_in) + b_out          (exact erf gelu)
    logits = W_U LN_f(x_L)                             (untied unembedding, no bias)

Hook sites (names used by `forward`'s `hooks` and `cache` arguments):

    resid_pre.{l}   (b, t, d)       residual stream entering block l, l = 0..L; resid_pre.0 is the token embedding
                                    (Pythia has rotary positions, no learned position embedding), and
                                    resid_pre.L is the residual after the last block, before the final LayerNorm.
    k.{l}           (b, nh, t, hs)  key vectors of layer l, after rotary
    v.{l}           (b, nh, t, hs)  value vectors of layer l
    pattern.{l}     (b, nh, tq, tk) attention probabilities of layer l
    z.{l}           (b, nh, t, hs)  per-head attention mix  z = pattern @ v, before the output projection
    attn_out.{l}    (b, t, d)       attention block output (after W_O, b_O)
    mlp_out.{l}     (b, t, d)       MLP block output
    ln_final        (b, d)          final LayerNorm output at the readout positions only (input to W_U)

The plan's names map as: resid_pre_0 = resid_pre.0, resid_post_l = resid_pre.{l+1}, ln_final = ln_final.
A hook is `fn(x, ctx) -> x | None`; ctx holds the tensors already computed in the current block (keys 'v',
'pattern', 'z', ...) plus 'layer'. Returning a tensor replaces the activation.
"""
from __future__ import annotations

import shutil
import tempfile

import torch
import torch.nn.functional as F

from .common import checkpoint_steps, site_names  # noqa: F401 (re-exported)

def site_to_hook(name: str) -> str:
    if name == "resid_pre_0":
        return "resid_pre.0"
    if name.startswith("resid_post_"):
        return f"resid_pre.{int(name.split('_')[-1]) + 1}"
    if name == "ln_final":
        return "ln_final"
    raise KeyError(name)


def revision_hashes(model_name: str) -> dict[str, str]:
    """Branch name -> commit hash for every branch of the Hub repo."""
    from huggingface_hub import HfApi

    refs = HfApi().list_repo_refs(model_name)
    return {b.name: b.target_commit for b in refs.branches}


class Pythia:
    def __init__(self, sd: dict, cfg, device="cuda"):
        g = lambda k: sd[k].to(device=device, dtype=torch.float32)
        self.cfg = cfg
        self.L, self.d, self.nh = cfg.num_hidden_layers, cfg.hidden_size, cfg.num_attention_heads
        self.hs = self.d // self.nh
        self.rd = int(self.hs * cfg.rotary_pct)
        self.eps = cfg.layer_norm_eps
        assert cfg.use_parallel_residual and cfg.hidden_act == "gelu"
        self.device = device
        self.W_E = g("gpt_neox.embed_in.weight")                     # (V, d)
        self.W_U = g("embed_out.weight")                             # (V, d)
        self.lnf = (g("gpt_neox.final_layer_norm.weight"), g("gpt_neox.final_layer_norm.bias"))
        self.blocks = []
        for l in range(self.L):
            p = f"gpt_neox.layers.{l}."
            self.blocks.append(dict(
                ln1=(g(p + "input_layernorm.weight"), g(p + "input_layernorm.bias")),
                ln2=(g(p + "post_attention_layernorm.weight"), g(p + "post_attention_layernorm.bias")),
                # fused (3d, d): output viewed as (nh, 3, hs) = per head [q, k, v]. Kept fused like HF, because at
                # late checkpoints attention scores are large and separate q/k matmuls change them visibly.
                Wqkv=g(p + "attention.query_key_value.weight"), bqkv=g(p + "attention.query_key_value.bias"),
                WO=g(p + "attention.dense.weight"), bO=g(p + "attention.dense.bias"),
                Win=g(p + "mlp.dense_h_to_4h.weight"), bin=g(p + "mlp.dense_h_to_4h.bias"),
                Wout=g(p + "mlp.dense_4h_to_h.weight"), bout=g(p + "mlp.dense_4h_to_h.bias"),
            ))
        self._rot = {}

    # ---------------------------------------------------------------- pieces
    def _ln(self, x, wb):
        return F.layer_norm(x, (self.d,), wb[0], wb[1], self.eps)

    def _rotary(self, T):
        """cos, sin of shape (T, rd): inv_freq_i = base^(-2i/rd), angle = position * inv_freq, duplicated halves."""
        if T not in self._rot:
            inv = 1.0 / (self.cfg.rotary_emb_base ** (torch.arange(0, self.rd, 2, device=self.device).float() / self.rd))
            ang = torch.outer(torch.arange(T, device=self.device).float(), inv)
            emb = torch.cat([ang, ang], -1)
            self._rot[T] = (emb.cos(), emb.sin())
        return self._rot[T]

    def _apply_rot(self, x, cos, sin):
        """Rotate the first rd dims: x_rot * cos + rotate_half(x_rot) * sin, rotate_half(u) = [-u2, u1]."""
        xr, xp = x[..., : self.rd], x[..., self.rd:]
        h = self.rd // 2
        rh = torch.cat([-xr[..., h:], xr[..., :h]], -1)
        return torch.cat([xr * cos + rh * sin, xp], -1)

    @staticmethod
    def _hook(name, x, hooks, cache, ctx):
        if hooks and name in hooks:
            y = hooks[name](x, ctx)
            if y is not None:
                x = y
        if cache is not None and name in cache:
            cache[name] = x
        return x

    def block(self, l, x, hooks=None, cache=None):
        P = self.blocks[l]
        b, T, _ = x.shape
        ctx = {"layer": l}
        h = self._ln(x, P["ln1"])
        qkv = F.linear(h, P["Wqkv"], P["bqkv"]).view(b, T, self.nh, 3, self.hs).permute(3, 0, 2, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]                              # (b, nh, t, hs)
        cos, sin = self._rotary(T)
        q, k = self._apply_rot(q, cos, sin), self._apply_rot(k, cos, sin)
        k = self._hook(f"k.{l}", k, hooks, cache, ctx)
        v = self._hook(f"v.{l}", v, hooks, cache, ctx); ctx["v"] = v
        scores = torch.matmul(q, k.transpose(-1, -2)) * (self.hs ** -0.5)
        mask = torch.ones(T, T, dtype=torch.bool, device=x.device).triu(1)
        pattern = scores.masked_fill(mask, float("-inf")).softmax(-1)
        pattern = self._hook(f"pattern.{l}", pattern, hooks, cache, ctx); ctx["pattern"] = pattern
        z = torch.matmul(pattern, v)
        z = self._hook(f"z.{l}", z, hooks, cache, ctx); ctx["z"] = z
        attn = F.linear(z.permute(0, 2, 1, 3).reshape(b, T, self.d), P["WO"], P["bO"])
        attn = self._hook(f"attn_out.{l}", attn, hooks, cache, ctx)
        m = F.linear(F.gelu(F.linear(self._ln(x, P["ln2"]), P["Win"], P["bin"])), P["Wout"], P["bout"])
        m = self._hook(f"mlp_out.{l}", m, hooks, cache, ctx)
        return x + attn + m

    # ---------------------------------------------------------------- forward
    @torch.no_grad()
    def forward(self, tokens=None, readout_pos=None, hooks=None, cache=None, resid=None, start_layer=0):
        """Run blocks start_layer..L-1 and return logits (b, V) at `readout_pos` (b,) (or at every position if None).

        Either `tokens` (b, t) from layer 0, or `resid` = resid_pre.{start_layer} (b, t, d) to resume mid-network:
        a patch at resid_pre.l leaves all earlier layers unchanged, so resuming from l is exact and cheaper.
        `cache` is a dict whose keys name the sites to store; values are filled in place.
        """
        if resid is None:
            assert start_layer == 0
            x = self.W_E[tokens]
        else:
            x = resid
        for l in range(start_layer, self.L):
            x = self._hook(f"resid_pre.{l}", x, hooks, cache, {"layer": l})
            x = self.block(l, x, hooks, cache)
        x = self._hook(f"resid_pre.{self.L}", x, hooks, cache, {"layer": self.L})
        if readout_pos is not None:
            x = x[torch.arange(x.shape[0], device=x.device), readout_pos]
        h = self._ln(x, self.lnf)
        h = self._hook("ln_final", h, hooks, cache, {"layer": self.L})
        return h @ self.W_U.T


    @torch.no_grad()
    def forward_rows(self, x, p0: int, start_layer: int, kv: dict, hooks=None):
        """Recompute only positions p0 .. p0+r-1 from resid_pre.{start_layer}, reusing cached keys and values.

        x: (b, r, d) residual rows at resid_pre.{start_layer} for positions p0..p0+r-1; kv[l] = (k, v) of shape
        (b, nh, T, hs) from an unpatched run of the same prompts. Exact when nothing before p0 differs from that run
        (causal attention: positions < p0 never read positions >= p0), which holds for a patch at position >= p0.
        Returns logits (b, V) at the last row. Hooks on 'z.{l}' see ctx 'v' and 'pattern' over all T' = p0 + r keys
        for the r query rows (pattern (b, nh, r, T')), and 'rows_p0' = p0.
        """
        b, r, _ = x.shape
        for l in range(start_layer, self.L):
            P = self.blocks[l]
            h = self._ln(x, P["ln1"])
            qkv = F.linear(h, P["Wqkv"], P["bqkv"]).view(b, r, self.nh, 3, self.hs).permute(3, 0, 2, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            cos, sin = self._rotary(p0 + r)
            q, k = self._apply_rot(q, cos[p0:], sin[p0:]), self._apply_rot(k, cos[p0:], sin[p0:])
            K = torch.cat([kv[l][0][:, :, :p0], k], 2)
            Vv = torch.cat([kv[l][1][:, :, :p0], v], 2)
            scores = torch.matmul(q, K.transpose(-1, -2)) * (self.hs ** -0.5)              # (b, nh, r, p0 + r)
            mask = torch.ones(r, p0 + r, dtype=torch.bool, device=x.device).triu(p0 + 1)
            pattern = scores.masked_fill(mask, float("-inf")).softmax(-1)
            z = torch.matmul(pattern, Vv)
            if hooks and f"z.{l}" in hooks:
                y = hooks[f"z.{l}"](z, {"layer": l, "v": Vv, "pattern": pattern, "rows_p0": p0})
                z = z if y is None else y
            attn = F.linear(z.permute(0, 2, 1, 3).reshape(b, r, self.d), P["WO"], P["bO"])
            m = F.linear(F.gelu(F.linear(self._ln(x, P["ln2"]), P["Win"], P["bin"])), P["Wout"], P["bout"])
            x = x + attn + m
        return self._ln(x[:, -1], self.lnf) @ self.W_U.T


def load_hf(model_name: str, revision: str, cache_dir: str | None = None, attn_implementation: str = "eager"):
    """Plain HF model (float32, eval, eager attention by default) and the commit hash it was loaded from."""
    from transformers import GPTNeoXForCausalLM

    hf = GPTNeoXForCausalLM.from_pretrained(model_name, revision=revision, torch_dtype=torch.float32, cache_dir=cache_dir,
                                            attn_implementation=attn_implementation)
    return hf.eval(), getattr(hf.config, "_commit_hash", None)


def load(model_name: str, step: int, device="cuda", keep_hf=False, ckpt_root: str | None = None):
    """Load checkpoint `step{step}` into a `Pythia`. Returns (model, info[, hf]).

    Hub (default): branch `step{step}` of `model_name`, downloaded to a temp dir that is deleted afterwards; info has
    the commit hash. Local: `<ckpt_root>/step{step}/` (an HF `save_pretrained` folder); info has the path and the
    SHA-256 of each weight file instead of a commit."""
    if ckpt_root:
        import os

        from .common import weights_sha256

        path = os.path.join(ckpt_root, f"step{step}")
        hf, _ = load_hf(path, None)
        model = Pythia(hf.state_dict(), hf.config, device)
        info = dict(model=model_name, revision=f"step{step}", step=step, commit=None, path=os.path.abspath(path),
                    weights_sha256=weights_sha256(path))
        if keep_hf:
            return model, info, hf
        return model, info
    tmp = tempfile.mkdtemp(prefix="pythia_ckpt_")
    try:
        hf, commit = load_hf(model_name, f"step{step}", cache_dir=tmp)
        model = Pythia(hf.state_dict(), hf.config, device)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    info = dict(model=model_name, revision=f"step{step}", step=step, commit=commit)
    if keep_hf:
        return model, info, hf
    del hf
    return model, info
