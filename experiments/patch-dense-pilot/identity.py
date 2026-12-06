"""Identity checks of patch-dense-pilot against patch70m-main (numpy only; run from induction/ on the coordinator).

    python experiments/patch-dense-pilot/identity.py    -> identity.json beside this file
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PIL, OLD = "runs/patch-dense-pilot", "runs/patch70m-main"
CELLS = ["random_decoy-first_q128_d32", "natural_decoy-first_q128_d32"]
DENSE = {"HV": [2, 3, 4, 5], "HK": [2, 3, 4, 5], "KEY": [1, 2, 3, 4, 5], "KZS": [0, 1, 2]}
TOL_P5 = 1e-4
out, ok = {}, True


def cmp(a, b):
    return float(np.nanmax(np.abs(a.astype(np.float64) - b.astype(np.float64)))) if a.size else 0.0


for c in CELLS:
    old = np.load(f"{OLD}/p5/step1000/p5_{c}.npz")
    new = np.load(f"{PIL}/p5_dense/step1000/p5_{c}.npz")
    s2 = np.load(f"{PIL}/p5_dense_s2/step1000/p5_{c}.npz")
    sel = np.load(f"{PIL}/p5_sel/step1000/p5_{c}.npz")
    e = {"groups_present": sorted(k for k in new.files if k in ("R", "Rshuf", "KEY", "KEYsk", "HQ", "HV", "HK", "KZS", "KES"))}
    e["groups_ok"] = e["groups_present"] == sorted(DENSE)
    for g, ls in DENSE.items():
        nl = [l for l in range(new[g].shape[2]) if l not in ls]
        e[f"{g}_vs_old"] = cmp(new[g][:, :, ls], old[g][:, :, ls])
        e[f"{g}_unlisted_all_nan"] = bool(np.isnan(new[g][:, :, nl]).all()) if nl else True
        fi = s2["fam_idx"]
        e[f"{g}_stride2_vs_full"] = cmp(s2[g][:, :, ls], new[g][fi][:, :, ls])
        fs = sel["fam_idx"]
        e[f"{g}_sel_vs_full"] = cmp(sel[g][:, :, ls], new[g][fs][:, :, ls])
        ok &= e[f"{g}_vs_old"] <= TOL_P5 and e[f"{g}_unlisted_all_nan"] and e[f"{g}_stride2_vs_full"] <= TOL_P5 \
            and e[f"{g}_sel_vs_full"] <= TOL_P5
    e["m0_vs_old"] = cmp(new["m0"], old["m0"])
    e["HQ_sel_vs_old"] = cmp(sel["HQ"], old["HQ"][sel["fam_idx"]])
    e["fam_idx_stride2_ok"] = bool((s2["fam_idx"] == np.arange(0, int(s2["F_cell"]), 2)).all())
    e["fam_idx_sel_ok"] = bool((sel["fam_idx"] == np.arange(int(sel["F_cell"]) // 4)).all())
    ok &= e["m0_vs_old"] <= TOL_P5 and e["HQ_sel_vs_old"] <= TOL_P5 and e["fam_idx_stride2_ok"] and e["fam_idx_sel_ok"] \
        and e["groups_ok"]
    out[f"p5/{c}"] = e

old = np.load(f"{OLD}/p6/step1000/p6.npz")
new = np.load(f"{PIL}/p6_nolight/step1000/p6.npz")
worst, missing = 0.0, []
for k in old.files:
    if k.endswith("/patch"):
        continue
    if k not in new.files:
        missing.append(k)
        continue
    a, b = old[k], new[k]
    if a.dtype == bool or a.dtype.kind in "iu":
        d = float((a != b).mean())
    else:
        d = cmp(a, b) / max(float(np.nanmax(np.abs(a.astype(np.float64)))), 1e-12)
    worst = max(worst, d)
extra = [k for k in new.files if k not in old.files]
out["p6"] = {"max_rel_diff": worst, "missing_keys": missing, "extra_keys": extra,
             "no_patch_keys": not any(k.endswith("/patch") for k in new.files)}
ok &= worst <= 1e-5 and not missing and out["p6"]["no_patch_keys"]

for tag, fn in (("rep_p5", "p5_random_decoy-first_q128_d32.npz"), ("rep_p6", "p6.npz")):
    d = f"{PIL}/{tag}/step0"
    info = json.load(open(f"{d}/info.json"))
    z = np.load(f"{d}/{fn}")
    fin = all(np.isfinite(z[k]).all() for k in z.files if z[k].dtype.kind == "f" and k not in DENSE and "dec_" not in k)
    out[tag] = {"done": os.path.exists(f"{d}/DONE"), "path_recorded": "weights_sha256" in info, "finite": bool(fin)}
    ok &= out[tag]["done"] and out[tag]["path_recorded"]
out["all_pass"] = bool(ok)
json.dump(out, open(f"{HERE}/identity.json", "w"), indent=1)
print(json.dumps(out, indent=1))
