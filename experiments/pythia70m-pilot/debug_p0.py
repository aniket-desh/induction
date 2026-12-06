"""Locate where model.Pythia diverges from HF eager at step 143000: per-layer, per-position relative error of the
residual stream and of each block's attention and MLP outputs, plus magnitudes."""
import sys

import numpy as np
import torch

sys.path.insert(0, "induction")
from pythia import prompts as P
from pythia.model import load

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
man = sys.argv[1]
step = int(sys.argv[2]) if len(sys.argv) > 2 else 143000
cells, fams, _ = P.load_manifest(man)
c = [c for c in cells if c.name == "random_decoy-first_q128_d32"][0]
t, _ = P.render(c, fams[c.name], np.arange(4))
x = torch.as_tensor(t[:, 0], device="cuda")
model, info, hf = load("EleutherAI/pythia-70m", step, keep_hf=True)
hf = hf.cuda()
store = {}
hooks = []
for l, layer in enumerate(hf.gpt_neox.layers):
    hooks.append(layer.attention.register_forward_hook(lambda m, i, o, l=l: store.__setitem__(f"attn{l}", o[0])))
    hooks.append(layer.mlp.register_forward_hook(lambda m, i, o, l=l: store.__setitem__(f"mlp{l}", o)))
with torch.no_grad():
    ho = hf(x, output_hidden_states=True)
cache = {f"resid_pre.{l}": None for l in range(7)} | {f"attn_out.{l}": None for l in range(6)} | {f"mlp_out.{l}": None for l in range(6)}
model.forward(x, cache=cache)
rel = lambda a, b: ((a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-6))
for l in range(6):
    r = rel(cache[f"resid_pre.{l}"], ho.hidden_states[l])
    ra = rel(cache[f"attn_out.{l}"], store[f"attn{l}"])
    rm = rel(cache[f"mlp_out.{l}"], store[f"mlp{l}"])
    print(f"layer {l}: resid_pre rel max {r.max():.2e} at pos {r.argmax() % x.shape[1]}, attn_out rel max {ra.max():.2e} "
          f"(pos {ra.argmax() % x.shape[1]}), mlp_out rel max {rm.max():.2e}; |resid| max {ho.hidden_states[l].norm(dim=-1).max():.1f} "
          f"median {ho.hidden_states[l].norm(dim=-1).median():.1f}; |attn| median {store[f'attn{l}'].norm(dim=-1).median():.2f}")
# feed HF's own residual into our block l to isolate per-block differences
for l in range(6):
    xin = ho.hidden_states[l]
    ours = model.block(l, xin)
    ref = ho.hidden_states[l + 1] if l < 5 else None
    if ref is not None:
        print(f"block {l} alone (HF input): rel max {rel(ours, ref).max():.2e}")
# attention patterns: max score magnitude per layer
for l in range(6):
    P_ = {}
    model.forward(x, hooks={f"pattern.{l}": lambda p, ctx: P_.__setitem__("p", p)})
    print(f"layer {l}: max attention prob {P_['p'].max():.4f}")
print("config", hf.config)
