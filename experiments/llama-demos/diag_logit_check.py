"""Diagnose the singlesrc bfloat16 logit check (2026-12-04). It failed on the first batch of the natural cell:
z from a batch of 16 families (96 prompts) against model(ids[:6]).logits, the first family's six prompts alone.
Here, for that natural-cell batch and for the random cell's, with z32(x) = base_model(x)[:, -1].float() @ W.float().T:
  z96_vs_z6       z32 of the first six prompts computed inside the 96-prompt batch vs computed alone (batch shape only)
  z6_vs_default6  z32 alone vs model(ids[:6]).logits in bfloat16 (the head alone)
  z96_vs_default6 the comparison the failed check made
  z96_vs_fp32, z6_vs_fp32, default6_vs_fp32   each against the same six prompts with the whole model in float32
  L_SE drift      max |change| of z_S - z_E over all 96 prompts between bfloat16 (batch 96) and float32
"""
import json, sys
import numpy as np, torch
from transformers import AutoModelForCausalLM
from pythia import prompts as P

M, MAN = "meta-llama/Llama-3.1-8B", "experiments/llama-demos/manifest"
cells, fams, meta = P.load_manifest(MAN)
res = {}
d = lambda a, b: float((a - b).abs().max())
batches = {}
for c in cells:
    toks, _ = P.render(c, fams[c.name], np.arange(16), meta["bos_id"])
    batches[c.name] = (torch.as_tensor(toks.reshape(-1, c.T), device="cuda"), fams[c.name]["tok"][:16].astype(np.int64))
with torch.inference_mode():
    m = AutoModelForCausalLM.from_pretrained(M, dtype="auto").to("cuda").to(torch.bfloat16).eval()
    W = m.get_output_embeddings().weight.float()
    z32 = lambda x: m.base_model(x).last_hidden_state[:, -1].float() @ W.T
    bf = {k: dict(z96=z32(ids), z6=z32(ids[:6]), default6=m(ids[:6]).logits[:, -1].float()) for k, (ids, _) in batches.items()}
    del m; torch.cuda.empty_cache()
    m = AutoModelForCausalLM.from_pretrained(M, dtype="auto").to("cuda").to(torch.float32).eval()
    fp = {k: torch.cat([m(ids[i:i + 24]).logits[:, -1].float() for i in range(0, 96, 24)]) for k, (ids, _) in batches.items()}
for k, (ids, tok) in batches.items():
    b, f = bf[k], fp[k]
    S = np.tile([P.B, P.C], 3)
    tS = torch.as_tensor(tok[:, S].reshape(-1), device="cuda"); tE = torch.as_tensor(np.repeat(tok[:, P.E], 6), device="cuda")
    r = torch.arange(96, device="cuda")
    lse = lambda z: z[r, tS] - z[r, tE]
    res[k] = dict(max_abs_logit=float(f[:6].abs().max()), z96_vs_z6=d(b["z96"][:6], b["z6"]), z6_vs_default6=d(b["z6"], b["default6"]),
                  z96_vs_default6=d(b["z96"][:6], b["default6"]), z96_vs_fp32=d(b["z96"][:6], f[:6]), z6_vs_fp32=d(b["z6"], f[:6]),
                  default6_vs_fp32=d(b["default6"], f[:6]), LSE_drift_max=d(lse(b["z96"]), lse(f)),
                  LSE_drift_mean=float((lse(b["z96"]) - lse(f)).abs().mean()))
print(json.dumps(res, indent=1)); json.dump(res, open(sys.argv[1], "w"), indent=1)
