"""Compare one checkpoint run in float32 (TF32 off) and with TF32 on: per-family Delta and I, PR, patch effects."""
import json
import sys

import numpy as np

a, b = sys.argv[1], sys.argv[2]           # step folders: fp32, tf32
out = {}
for f in ("behaviour", "spectra", "patch"):
    za, zb = np.load(f"{a}/{f}.npz"), np.load(f"{b}/{f}.npz")
    for k in za.files:
        x, y = za[k].astype(np.float64), zb[k].astype(np.float64)
        if f == "behaviour" and k.endswith("/logit_B"):
            c = k.split("/")[0]
            m = lambda z: z[f"{c}/logit_C"].astype(np.float64) - z[f"{c}/logit_B"].astype(np.float64)
            ma, mb = m(za), m(zb)
            Da, Db = ma[:, 1::2] - ma[:, 0::2], mb[:, 1::2] - mb[:, 0::2]
            Ia, Ib = Da[:, 0] - Da[:, 1], Db[:, 0] - Db[:, 1]
            out[f"{c}/Delta"] = dict(max_abs_diff=float(np.abs(Da - Db).max()), mean_abs_Delta=float(np.abs(Da).mean()))
            out[f"{c}/I_mean"] = dict(fp32=float(Ia.mean()), tf32=float(Ib.mean()), se_fp32=float(Ia.std() / np.sqrt(len(Ia))))
        if f == "spectra" and k.endswith("/pr"):
            out[k] = dict(max_rel_diff=float(np.nanmax(np.abs(x - y) / np.abs(x))))
        if f == "patch":
            out[k] = dict(max_abs_diff=float(np.nanmax(np.abs(x - y))), max_abs_effect=float(np.nanmax(np.abs(x))))
print(json.dumps(out, indent=1))
