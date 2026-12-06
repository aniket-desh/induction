"""Numbers for the hybrid-RHM write-up: Q1-Q3 decision tables (DESIGN.md sections 6, 11) and the per-stage
"which measurement marks it" table, from pack files. Writes <out>/summary.json and prints markdown tables.
Usage: python report.py --runs '../runs/rhm-main/*.npz' --out ../results/rhm
"""
import argparse, json, os
import numpy as np
import analyze as A


def sel(runs, cond, arm, tau=0.1):
    return [r for r in runs if r["cond"] == cond and r["arm"] == arm and abs(r["tau"] - tau) < 1e-9]


def q1q2(runs, cond):
    rs = sel(runs, cond, "A")
    out = {}
    for q, pref, levels in (("Q1", "F", ("rel0.1", "rel0.5", "abs0.05", "abs0.25", "absF0.25", "absF0.5")),
                            ("Q2", "G", ("rel0.1", "rel0.5", "abs0.1", "abs0.5"))):
        out[q] = {lv: A.order_contrast(rs, f"{pref}_sym_{lv}", f"{pref}_attr_{lv}") for lv in levels}
    # is each latent decodable beyond the token baseline at all? (max dF interval above 0.02)
    S = [A.summarize(r)[0] for r in rs]
    g = np.array([r["grammar"] for r in rs])
    for lat in ("sym", "attr"):
        v = np.array([s.get(f"F_{lat}_max", np.nan) for s in S])
        est, lo, hi, _ = A.boot_by_grammar(v, g)
        out[f"dFmax_{lat}"] = dict(est=est, lo=lo, hi=hi, decodable=bool(lo > 0.02))
        v = np.array([s.get(f"F_{lat}_init", np.nan) for s in S])
        est, lo, hi, _ = A.boot_by_grammar(v, g)
        out[f"Finit_{lat}"] = dict(est=est, lo=lo, hi=hi)
    return out


def deepest_stage(runsA, part, L):
    """h* = deepest stage crossed (uncensored) by every A run of the condition."""
    hstar = 0
    for h in range(1, L + 1):
        if all(not A.summarize(r)[1].get(f"t_{part}_{h}", True) for r in runsA):
            hstar = h
        else:
            break
    return hstar


def q3(runs, cond, L):
    rA = sel(runs, cond, "A")
    out = {}
    hs_sym = deepest_stage(rA, "sym", L); hs_attr = deepest_stage(rA, "attr", L)
    out["h_star_sym"], out["h_star_attr"] = hs_sym, hs_attr
    sym_h = list(range(2, hs_sym + 1)); attr_h = list(range(1, hs_attr + 1))
    for arm, controls, part, hs in (("T", ["Ts"], "sym", sym_h), ("P", ["Ps", "Pp"], "sym", sym_h),
                                    ("Y", ["Ys"], "attr", attr_h)):
        rX = sel(runs, cond, arm)
        if not rX or not hs:
            continue
        sX = A.speedup(rA, rX, part, hs)
        cs = [A.speedup(sel(runs, cond, c), rX, part, hs) for c in controls if sel(runs, cond, c)]
        res = dict(endpoint=f"{part} stages {hs}", S=sX, controls=dict(zip(controls, cs)),
                   verdict=A.q3_verdict(sX, cs))
        # reported alongside: stage-1 and per-stage speedups, the other part (manipulation check), joint loss
        res["per_stage"] = {h: A.speedup(rA, rX, part, [h]) for h in range(1, L + 1)}
        other = "attr" if part == "sym" else "sym"
        hs_o = attr_h if other == "attr" else sym_h
        if hs_o:
            res["other_part"] = A.speedup(rA, rX, other, hs_o)
        out[arm] = res
        for tau in (0.5,):
            r5 = sel(runs, cond, arm, tau)
            if r5:
                c5 = [A.speedup(sel(runs, cond, c, tau), r5, part, hs) for c in controls if sel(runs, cond, c, tau)]
                s5 = A.speedup(rA, r5, part, hs)
                out[f"{arm}@{tau}"] = dict(S=s5, controls=dict(zip(controls, c5)), verdict=A.q3_verdict(s5, c5))
    return out


def natural(runs, L):
    """Secondary Q3: indep vs plain on symbol stages (paired on symbol trees), indep vs attr on attribute stages."""
    out = {}
    pairs = (("indep", "plain", "sym"), ("indep", "attr", "attr"), ("coupled1", "indep", "sym"),
             ("coupled05", "indep", "sym"), ("coupled2", "indep", "sym"), ("indep07", "plain", "sym"))
    for x, base, part in pairs:
        rX, rB = sel(runs, x, "A"), sel(runs, base, "A")
        if not rX or not rB:
            continue
        h0 = 2 if part == "sym" else 1
        hs = list(range(h0, min(deepest_stage(rB, part, L), deepest_stage(rX, part, L)) + 1))
        if hs:
            s = A.speedup(rB, rX, part, hs)
            v = ("inconclusive (censored)" if s["censored"] > 0.05 else f"{x} faster" if s["lo"] > 1.25 else
                 f"{x} slower" if s["hi"] < 0.8 else "no measurable difference" if s["lo"] >= 0.8 and s["hi"] <= 1.25
                 else "inconclusive")
            out[f"{x}_vs_{base}_{part}"] = dict(S=s, stages=hs, verdict=v)
    return out


def stage_table(runs, cond="indep"):
    """Coordinator item 3: per stage h and latent, onset / half-rise intervals of five measurements on grammar-mean
    curves (PLAN P2 rule), pointwise intervals by bootstrap over grammar draws."""
    rs = sel(runs, cond, "A")
    if not rs or "spec" not in rs[0]:
        return {}
    L = rs[0]["L"]; T = 2 ** L
    g = np.array([r["grammar"] for r in rs])
    selg = np.isin(g, np.unique(g)[: max(1, len(np.unique(g)) // 2)])           # layer selection on half the draws
    rep = ~selg if (~selg).any() else selg
    t, pt = rs[0]["step"], rs[0]["pstep"]
    nP = min(len(r["pstep"]) for r in rs); pt = pt[:nP]
    nE = min(len(r["step"]) for r in rs); t = t[:nE]

    def interval(tt, Y, gg):
        est, lo, hi, _ = A.boot_by_grammar(Y, gg, n_boot=2000)
        return dict(onset=A.onset_interval(tt, est, lo, hi, 0.1), half=A.onset_interval(tt, est, lo, hi, 0.5))

    def pick_layer(Yl):                       # Yl [n_runs, n_P, Ly]: layer with the largest mean |change|
        return int(np.nanargmax(np.nanmean(np.abs(Yl[selg]), (0, 1))))

    pos = np.arange(1, T)                     # positions 1..T-1 hold leaves 0..T-2
    D = np.array([[A_tree(i - 1, j - 1) for j in pos] for i in pos])
    out = {}
    for part in ("sym", "attr"):
        for h in range(1, L + 1):
            row = {}
            Y = np.stack([1 - A.stage_r(r, part, h)[:nE] for r in rs])
            row["loss stage progress"] = interval(t, Y[rep], g[rep])
            for name, k in (("PR", 0), ("entropy rank", 1)):
                Yl = np.stack([r["spec"][:nP, :, k] - r["spec"][0, :, k] for r in rs])
                l = pick_layer(Yl)
                row[f"{name} (layer {l})"] = interval(pt, np.abs(Yl[rep, :, l]), g[rep])
            lags = list(range(2 ** (h - 1), min(2 ** h - 1, T - 2) + 1))
            Yl = np.stack([np.stack([r["acf"][:nP, :, T - 2 - tau, T - 2] for tau in lags], -1).mean(-1)
                           - np.stack([r["acf"][0, :, T - 2 - tau, T - 2] for tau in lags], -1).mean(-1)
                           for r in rs])
            l = pick_layer(Yl)
            row[f"lag autocorr τ∈[{lags[0]},{lags[-1]}] (layer {l})"] = interval(pt, np.abs(Yl[rep, :, l]), g[rep])
            mask = D == 2 * h
            Yl = np.stack([r["acf"][:nP][:, :, mask].mean(-1) - r["acf"][0][:, mask].mean(-1) for r in rs])
            l = pick_layer(Yl)
            row[f"tree-distance corr d={2 * h} (layer {l})"] = interval(pt, np.abs(Yl[rep, :, l]), g[rep])
            Fh = []
            for r in rs:
                pf = A.probe_F(r, part)
                Fh.append(None if pf is None else pf["F_h"][:nP, h - 1] - pf["F_h"][0, h - 1])
            if all(f is not None for f in Fh):
                row[f"probe ΔF height {h}"] = interval(pt, np.stack(Fh)[rep], g[rep])
            out[f"{part} stage {h}"] = row
    return out


def A_tree(i, j):
    h = 0
    while (i >> h) != (j >> h):
        h += 1
    return 2 * h


def primary(S):
    """The pre-registered primary readings (rhm-main definition, Fixed rules): one answer per question, plus the
    secondary readings that agree or disagree with it. Returns a dict of plain-text answers and their numbers."""
    out = {}
    o = S.get("order_indep")
    if o:
        q1, q2 = o["Q1"]["rel0.1"], o["Q2"]["rel0.1"]
        fi = o["Finit_attr"]
        init = bool(fi["lo"] > 0.5)                    # DESIGN 11.6: attribute decodable from initialisation
        others1 = {lv: c["verdict"] for lv, c in o["Q1"].items() if lv != "rel0.1"}
        others2 = {lv: c["verdict"] for lv, c in o["Q2"].items() if lv != "rel0.1"}
        decisive = lambda d: {v for v in d.values() if v in ("attribute first", "symbol first",
                                                             "simultaneous within resolution")}
        out["Q1"] = dict(verdict=q1["verdict"], D=q1, attr_F_at_init=fi, attr_decodable_at_init=init,
                         sym_absF0_5=o["Q1"].get("absF0.5"), other_rules=others1,
                         depends_on_rule=bool(decisive(others1) - {q1["verdict"]}))
        out["Q2"] = dict(verdict=q2["verdict"], D=q2, other_rules=others2,
                         depends_on_rule=bool(decisive(others2) - {q2["verdict"]}))
    q = S.get("q3_indep", {})
    arms = {a: q[a]["verdict"] for a in ("T", "P", "Y") if a in q}
    out["Q3"] = dict(attr_to_sym={a: arms.get(a) for a in ("T", "P")}, sym_to_attr=arms.get("Y"),
                     coupled_secondary={a: S.get("q3_coupled1", {}).get(a, {}).get("verdict") for a in ("T", "P", "Y")},
                     tau05_sensitivity={a: q.get(f"{a}@0.5", {}).get("verdict") for a in ("T", "P")})
    yes = [a for a, v in arms.items() if v == "accelerates, specific to the supplied latent"]
    out["direct"] = dict(answer="yes" if yes else "no", arms_with_specific_acceleration=yes, all_primary_arms=arms,
                         natural=S.get("natural", {}))
    return out


def to_py(o):
    if isinstance(o, dict):
        return {str(k): to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_py(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True); ap.add_argument("--max_step", type=float, default=None); ap.add_argument("--out", default="../results/rhm")
    a = ap.parse_args()
    runs = A.load(a.runs, a.max_step)
    L = runs[0]["L"]
    S = dict(n_runs=len(runs), packs=sorted({r["file"] for r in runs}))
    for cond in ("indep", "coupled1", "indep07", "coupled05", "coupled2"):
        if sel(runs, cond, "A"):
            S[f"order_{cond}"] = q1q2(runs, cond)
    for cond in ("indep", "coupled1"):
        if sel(runs, cond, "A"):
            S[f"q3_{cond}"] = q3(runs, cond, L)
    S["natural"] = natural(runs, L)
    S["stage_table"] = stage_table(runs)
    S["primary"] = primary(S)
    os.makedirs(a.out, exist_ok=True)
    json.dump(to_py(S), open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    for cond in ("indep", "coupled1"):
        o = S.get(f"order_{cond}")
        if o:
            print(f"\n## Learning order, {cond} A")
            for q in ("Q1", "Q2"):
                for lv, c in o[q].items():
                    print(f"{q} {lv:8s} D={c['D']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}] -> {c['verdict']}"
                          f" (censored {c['censored']:.2f}, n={c['n']})")
        q = S.get(f"q3_{cond}")
        if q:
            print(f"\n## Q3, {cond}: h*_sym={q['h_star_sym']} h*_attr={q['h_star_attr']}")
            for arm, res in q.items():
                if isinstance(res, dict) and "S" in res:
                    s = res["S"]
                    cs = ", ".join(f"vs {k} {v['S']:.2f} [{v['lo']:.2f}, {v['hi']:.2f}]"
                                   for k, v in res.get("controls", {}).items())
                    print(f"{arm:6s} S={s['S']:.2f} [{s['lo']:.2f}, {s['hi']:.2f}] {cs} -> {res['verdict']}")
    for k, v in S["natural"].items():
        print(f"natural {k}: S={v['S']['S']:.2f} [{v['S']['lo']:.2f}, {v['S']['hi']:.2f}] stages {v['stages']} -> {v['verdict']}")
    P = S["primary"]
    print("\n## Primary readings (pre-registered)")
    if "Q1" in P:
        q = P["Q1"]; d = q["D"]
        print(f"Q1 (indep A, relative onset 0.1): {q['verdict']}, D1 = {d['D']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}];"
              f" attribute F at step 0 = {q['attr_F_at_init']['est']:.2f} [{q['attr_F_at_init']['lo']:.2f},"
              f" {q['attr_F_at_init']['hi']:.2f}]{' -> decodable from initialisation' if q['attr_decodable_at_init'] else ''}"
              f"{'; DEPENDS ON THE RULE' if q['depends_on_rule'] else ''}")
        q = P["Q2"]; d = q["D"]
        print(f"Q2 (indep A, relative onset 0.1): {q['verdict']}, D2 = {d['D']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]"
              f"{'; DEPENDS ON THE RULE' if q['depends_on_rule'] else ''}")
    print(f"Q3 attribute -> symbol (indep, tau 0.1): {P['Q3']['attr_to_sym']}; symbol -> attribute: {P['Q3']['sym_to_attr']}")
    print(f"Direct question: {P['direct']['answer']} (arms with specific acceleration: {P['direct']['arms_with_specific_acceleration']})")
    print("\nwrote", os.path.join(a.out, "summary.json"))
