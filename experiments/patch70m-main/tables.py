"""Markdown tables for the write-up, generated from results/patch/onsets.json (numpy-free). Run from induction/."""
import json
t = json.load(open("results/patch/onsets.json"))
MEAS = [("I", "I (logits)"), ("edge l3 m-c", "value patch ℓ*=3 (logits)"), ("dec_WU m-c", "decoder W_U (acc.)"),
        ("a_src m-c", "paired-diff. alignment"), ("dcross m-c", "paired-diff. cross-layer"),
        ("c_src m-c", "source-aligned c(d)"), ("cross m-c", "cross-layer c"), ("cpool m-c", "fixed-lag pooled c(τ=d)"),
        ("chipool m-c", "integrated autocorr., pooled")]
UN = [("band_le8", "d ≤ 8"), ("band_16_32", "16 ≤ d ≤ 32 †"), ("band_ge64", "d ≥ 64"), ("prim", "primary cell (d = 32)")]
fmt = lambda v: f"{v[0]:.3g} [{v[1]:.3g}, {v[2]:.3g}]"
iv = lambda o: "–" if o is None else f"{o[0]}–{o[1]}"
for filler in ("random", "natural"):
    print(f"\n#### {filler} filler: match − control (lag measures as change since step 0)\n")
    for u, ul in UN:
        d = t["p6"].get(f"{filler}/{u}")
        if d is None:
            continue
        print(f"\n**{ul}**\n\n| measure | step 1000 | step 143000 | extreme | onset | half-rise |\n|---|---|---|---|---|---|")
        for k, kl in MEAS:
            if k == "I":
                k2 = "I"
            else:
                k2 = k
            if k2 not in d or d[k2] is None:
                continue
            e = d[k2]
            print(f"| {kl} | {fmt(e['at1000'])} | {fmt(e['last'])} | {'+' if e['extreme_sign'] > 0 else '−'} | {iv(e['onset'])} | {iv(e['half'])} |")
    print(f"\n**Dilution test ({filler}):** (pooled m − c) − (aligned m − c)/7, since step 0\n\n| band | step 1000 | departs | step 143000 | departs |\n|---|---|---|---|---|")
    for u, ul in UN[:3]:
        dl = t["p6"][f"{filler}/{u}"]["dilution (since step 0)"]
        a, b = dl["1000"], dl["143000"]
        print(f"| {ul} | {fmt(a['difference [est, lo, hi]'])} | {'yes' if a['departs_from_dilution'] else 'no'} | "
              f"{fmt(b['difference [est, lo, hi]'])} | {'yes' if b['departs_from_dilution'] else 'no'} |")
