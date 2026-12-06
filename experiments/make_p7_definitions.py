"""Write the P7 experiment definitions (one per model or group) from one shared design text.
Run on the coordinator: python3 experiments/make_p7_definitions.py (from induction/). Re-running overwrites drafts only."""
import os
import re

RUNS = {
    # name: (models, n_primary, extra run args, count, hours, budget, gpu_h, seconds_note)
    "pythia160m-main": (["pythia-160m"], 8192, "--cells primary --spectra_cells primary --jack_eig 0", 4, 7, 150, 16,
                        "376 s per checkpoint"),
    "pythia160m-deduped-main": (["pythia-160m-deduped"], 8192, "--cells primary --spectra_cells primary --jack_eig 0", 4, 7, 150, 16,
                                "376 s per checkpoint (measured on pythia-160m; same architecture)"),
    "pythia70m-seeds-main": ([f"pythia-70m-seed{k}" for k in range(1, 10)], 8192,
                             "--cells primary --spectra_cells primary --jack_eig 1", 4, 8, 170, 23,
                             "59 s per checkpoint per seed (measured on pythia-70m-deduped, same architecture)"),
    "pythia410m-main": (["pythia-410m"], 8192,
                        "--cells primary --spectra_cells primary --jack_eig 0 --n_patch 4096 --patch_steps reduced", 4, 8, 170, 21,
                        "about 280 s per checkpoint without patching and about 890 s more at each of the 35 patching checkpoints "
                        "(from 2053 s with all 8192 families patched)"),
    "pythia410m-deduped-main": (["pythia-410m-deduped"], 8192,
                                "--cells primary --spectra_cells primary --jack_eig 0 --n_patch 4096 --patch_steps reduced", 4, 8, 170, 21,
                                "as pythia410m-main"),
    "pythia1b-main": (["pythia-1b"], 16384,
                      "--cells primary --spectra_cells primary --jack_eig 0 --n_patch 6144 --patch_steps reduced20k", 4, 22, 470, 75,
                      "About 1170-1470 s per checkpoint without patching (154 checkpoints, 50-63 GPU-hours) and 2000-2550 s "
                      "more at each of the 23 patching checkpoints (steps <= 4000, every 20000th, 143000; 6144 families: "
                      "select 4096, eval 2048; coordinator note 004), 13-16 GPU-hours, so 63-79 GPU-hours. 1b fp32 was not "
                      "timed; this is projected from the FLOP count of the clean pass and the row-restricted patches at the "
                      "27-30 TFLOP/s fp32 throughput measured for 160m and 410m (TF32 throughput still rises with size while "
                      "fp32 is already compute-bound, so the 410m fp32/TF32 ratio would understate it). The time below uses "
                      "75 GPU-hours; the upper end, 79, is 20.3 h on 4 GPUs and still fits the cap"),
}

# (L + 2) * d_model per model: the query-activation row size for the host-memory estimate
HOST = {"pythia-70m": 8 * 512, "pythia-160m": 14 * 768, "pythia-410m": 26 * 1024, "pythia-1b": 18 * 2048}

TEMPLATE = open(os.path.join(os.path.dirname(__file__), "p7_template.md")).read()

for name, (models, npri, extra, count, hours, budget, gph, secs) in RUNS.items():
    path = os.path.join(os.path.dirname(__file__), name, "EXPERIMENT.md")
    if os.path.exists(path) and not re.search(r"^status: draft", open(path).read(), re.M):
        print("skip (not a draft):", path)
        continue
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cmds = "\n".join(
        f"R=\"bash pythia/run_shards.sh EleutherAI/{m} runs/{name}/{m} {count} $E --n_primary {npri} {extra}\"\n"
        f"$R 2>&1 | tee -a $E/run.log || $R 2>&1 | tee -a $E/run.log || true\n"
        f"python3 -c \"from pythia.common import checkpoint_steps as c; import os; "
        f"print(*[s for s in c() if not os.path.exists(f'runs/{name}/{m}/step{{s}}/DONE')])\" > $E/missing_{m}.txt\n"
        f"python3 -m pythia.analyze --run runs/{name}/{m} --manifest results/pythia/manifest --out $E/summary/{m} \\\n"
        f"    --n_primary {npri} --boot_out runs/{name}/{m}/analysis 2>&1 | tee -a $E/analyze.log" for m in models)
    dedup = any("deduped" in m for m in models)
    text = TEMPLATE.format(
        name=name, models=", ".join(f"`EleutherAI/{m}`" for m in models), count=count, hours=hours, budget=budget,
        npri=npri, extra=extra, gph=gph, secs=secs[0].upper() + secs[1:], cmds=cmds, wall=round(gph / count + 0.5, 1),
        worst=round(count * 5.29 * hours),
        seednote=("The seeds run in the order 1, 2, 3 (the seeds of ind-natural's natural-text replication), then 4-9. The "
                  "write-up gives one table of the per-seed onset and half-rise intervals of I, of the source->query patch "
                  "at each seed's l* (match - control), and of the match - norepeat relative PR difference at ln_final, with "
                  "pythia-70m (pythia70m-main) as the first row (coordinator note 004).\n\n" if "seeds" in name else ""),
        hostgb=round(npri * 6 * HOST[models[0].split("-seed")[0].replace("-deduped", "")] * 4 / 1e9, 1),
        dedup=("These are deduplicated-data runs: every file and figure says so, and they are never pooled with the "
               "non-deduplicated ones." if dedup else "Deduplicated and non-deduplicated runs are never pooled."))
    with open(path, "w") as f:
        f.write(text)
    print("wrote", path)
