"""Run pack commands across the GPUs of one worker, longest first.

Input lines: "<estimated cost>\t<command>". Slots = GPUs x --per_gpu; each slot runs its commands one after another
with CUDA_VISIBLE_DEVICES set, greedy longest-processing-time assignment. Logs go to $EXP_DIR/logs/<--out with / replaced by _>.log.
Usage: python3 queue_runs.py jobs.tsv --per_gpu 2
"""
import argparse, os, subprocess, sys, threading, time
import torch

ap = argparse.ArgumentParser()
ap.add_argument("jobs")
ap.add_argument("--per_gpu", type=int, default=2)
ap.add_argument("--min_free_gb", type=float, default=0, help="start a job only once its GPU has this much free memory")
a = ap.parse_args()
jobs = [l.rstrip("\n").split("\t", 1) for l in open(a.jobs) if l.strip() and not l.startswith("#")]
jobs = sorted(((float(c), cmd) for c, cmd in jobs), reverse=True)
n_gpu = torch.cuda.device_count()
devs = os.environ.get("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(n_gpu)))).split(",")   # respect a restricted set
slots = [dict(gpu=i % n_gpu, load=0.0, cmds=[]) for i in range(n_gpu * a.per_gpu)]
for c, cmd in jobs:
    s = min(slots, key=lambda s: s["load"]); s["load"] += c; s["cmds"].append(cmd)
LOG = os.path.join(os.environ.get("EXP_DIR", "."), "logs")
os.makedirs(LOG, exist_ok=True)
threads_per = max(1, int(os.environ.get("ORCH_CPUS", "8")) // len(slots))
failed = []


def free_gb(dev):
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", dev],
                         capture_output=True, text=True).stdout
    return float(out.strip()) / 1024


lock = threading.Lock()


def run(slot):
    for cmd in slot["cmds"]:
        while a.min_free_gb:                      # wait for memory; one launch per GPU at a time
            with lock:
                if free_gb(devs[slot["gpu"]]) >= a.min_free_gb:
                    break
            time.sleep(120)
        out = cmd.split("--out ")[1].split()[0]
        os.makedirs(os.path.dirname(out), exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=devs[slot["gpu"]], OMP_NUM_THREADS=str(threads_per))
        with open(f"{LOG}/{os.path.basename(out)}.log", "w") as f:
            p = subprocess.Popen(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT, env=env)
            if a.min_free_gb:
                time.sleep(240)                            # let it allocate before another job checks this GPU
            rc = p.wait()
        print(f"[gpu {slot['gpu']}] rc={rc} {cmd}", flush=True)
        if rc:
            failed.append(cmd)


ts = [threading.Thread(target=run, args=(s,)) for s in slots if s["cmds"]]
for t in ts:
    t.start()
for t in ts:
    t.join()
print(f"done; {len(failed)} failed", flush=True)
sys.exit(1 if failed else 0)
