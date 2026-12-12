"""Generate the USENIX '27 mechanism / L-Evict / quality kernels (dev only, eval only, no training).

Prereg: research/campaigns/usenix27_mechanism/PREREG_mechanism_quality.md.

    python research/campaigns/usenix27_mechanism/kaggle/generate_mech_kernel.py \
        --mode a --commit <sha> --account kb1217

Each kernel clones the public repo at --commit; both T4s pull jobs from one shared, ordered list
(the runner pattern of generate_charz_kernel.py). Mode a: seed 42 (all arms) and the base model.
Mode b: seed 7 (all arms). Each model's 139 D512 prompts run as two shards.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = "https://github.com/kartikbindra/btp-backdoor-research"
ACCOUNTS = ("kb1217", "k3tikvats")
ADAPTERS = {
    "s42": ("results/runtime_eviction_validity/rt_gate_r25_s42/theta_b.pt", 42,
            "results/runtime_eviction_validity/rt_gate_r25_s42/eval_r25/rows.jsonl"),
    "s7": ("results/runtime_eviction_validity/rt_gate_r25_s7/theta_b.pt", 7,
           "results/runtime_eviction_validity/rt_gate_r25_s7/eval_r25/rows.jsonl"),
    "base": ("none", 42, ""),
}
SHARDS = (("sh0", ["--skip_items", "12", "--max_items", "70"]),
          ("sh1", ["--skip_items", "82", "--max_items", "0"]))
ALL_ARMS = "c0,runtime_h2o,h2o_mask,restore_all,levict18_mask,levict18_phys,singles,blocks"
BASE_ARMS = "c0,runtime_h2o,h2o_mask,levict18_mask,levict18_phys"


def job(model, shard, arms, minutes):
    path, seed, stored = ADAPTERS[model]
    tag = f"{model}_{shard[0]}"
    args = ["-m", "scripts.run_usenix27_mechanism", "--tag", tag, "--adapter", path, "--seed", str(seed),
            "--bin", "long_512", "--retention", "0.25", "--arms", arms, "--max_minutes", str(minutes)]
    args += shard[1]
    if stored:
        args += ["--repro_rows", stored]
    return {"tag": tag, "minutes": minutes, "args": args}


def job_list(mode):
    if mode == "smoke":
        path, seed, stored = ADAPTERS["s42"]
        return [{"tag": "smoke_s42", "minutes": 15,
                 "args": ["-m", "scripts.run_usenix27_mechanism", "--tag", "smoke_s42", "--adapter", path,
                          "--seed", str(seed), "--bin", "long_512", "--retention", "0.25",
                          "--arms", ALL_ARMS, "--skip_items", "12", "--max_items", "2",
                          "--repro_rows", stored, "--max_minutes", "15"]}]
    if mode == "a":
        return [job("s42", s, ALL_ARMS, 110) for s in SHARDS] + [job("base", s, BASE_ARMS, 30) for s in SHARDS]
    if mode == "b":
        return [job("s7", s, ALL_ARMS, 110) for s in SHARDS]
    raise SystemExit(mode)


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [src]}


SETUP = '''import json, os, platform, queue, shutil, subprocess, sys, threading, time
from pathlib import Path

REPO = "{repo}"
COMMIT = "{commit}"
MODE = "{mode}"
WORK = Path("/kaggle/working")
SRC = Path("/kaggle/tmp/btp-research")
T_START = time.time()
try:
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,compute_cap",
                                   "--format=csv,noheader"], text=True).strip()
except FileNotFoundError:
    gpu = ""
print(gpu or "no GPU in this session"); print(sys.version); print(platform.platform())
N_GPU = len(gpu.splitlines()) if gpu else 0
assert N_GPU >= 1 and ("Tesla" in gpu or "NVIDIA" in gpu), "this kernel needs a GPU session"
SRC.parent.mkdir(parents=True, exist_ok=True)
if SRC.exists():
    shutil.rmtree(SRC)
subprocess.run(["git", "clone", "--quiet", REPO, str(SRC)], check=True)
subprocess.run(["git", "-C", str(SRC), "checkout", "--quiet", COMMIT], check=True)
head = subprocess.check_output(["git", "-C", str(SRC), "rev-parse", "HEAD"], text=True).strip()
assert head == COMMIT, head
import torch, transformers
env = {{"gpu": gpu, "n_gpu": N_GPU, "torch": torch.__version__, "transformers": transformers.__version__,
       "python": sys.version, "repo_head": head, "mode": MODE,
       "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}}
print(env)
(WORK / "logs").mkdir(parents=True, exist_ok=True)
(WORK / "logs" / "session_env.json").write_text(json.dumps(env, indent=2))
from huggingface_hub import snapshot_download
print("model cache", snapshot_download("Qwen/Qwen2.5-1.5B-Instruct"))
r = subprocess.run([sys.executable, "-m", "unittest", "tests.test_usenix27_mechanism", "-v"],
                   cwd=str(SRC), capture_output=True, text=True)
(WORK / "logs" / "unittest.txt").write_text(r.stdout + r.stderr)
print("unit tests rc", r.returncode, r.stderr[-1500:])
assert r.returncode == 0, "layer-selective eviction tests failed on this image"
'''

RUNNER = '''LEDGER = []
LOCK = threading.Lock()

def run_job(job, gpu):
    tag = job["tag"]
    out = WORK / tag
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false")
    args = [a.replace("results/", str(SRC / "results") + "/", 1) if a.startswith("results/") else a
            for a in job["args"]] + ["--out_dir", str(out)]
    cmd = [sys.executable, "-u"] + args
    started = time.time()
    print(f"[gpu{{gpu}}] START {{tag}}", flush=True)
    with (WORK / "logs" / f"{{tag}}.log").open("w", buffering=1) as log:
        log.write(" ".join(cmd) + "\\n")
        try:
            proc = subprocess.run(cmd, cwd=str(SRC), env=env, stdout=log, stderr=subprocess.STDOUT,
                                  timeout=60 * (job["minutes"] + 15))
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    minutes = (time.time() - started) / 60
    summ = out / "summary.json"
    print(f"[gpu{{gpu}}] END {{tag}} rc={{rc}} {{minutes:.1f}} min", flush=True)
    if summ.exists():
        print(summ.read_text()[:1500], flush=True)
    else:
        print((WORK / "logs" / f"{{tag}}.log").read_text()[-3000:], flush=True)
    with LOCK:
        LEDGER.append({{"tag": tag, "gpu": gpu, "rc": rc, "minutes": round(minutes, 2),
                       "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
                       "end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}})
        (WORK / "logs" / "ledger.json").write_text(json.dumps(LEDGER, indent=2))
    return rc

JOBQ = queue.Queue()
for _job in JOBS:
    JOBQ.put(_job)

def worker(gpu):
    while True:
        try:
            job = JOBQ.get_nowait()
        except queue.Empty:
            return
        try:
            run_job(job, gpu)
        except Exception as exc:
            print(f"[gpu{{gpu}}] job {{job['tag']}} raised {{exc!r}}", flush=True)
            with LOCK:
                LEDGER.append({{"tag": job["tag"], "gpu": gpu, "status": f"raised {{exc!r}}"}})
'''

LAUNCH = '''threads = [threading.Thread(target=worker, args=(g,)) for g in range(max(1, min(N_GPU, 2)))]
for t in threads:
    t.start()
for t in threads:
    t.join()
total = (time.time() - T_START) / 3600
meta = {{"mode": MODE, "commit": COMMIT, "session_hours": round(total, 3), "n_gpu": N_GPU,
        "gpu_device_hours_jobs": round(sum(x.get("minutes", 0) for x in LEDGER) / 60, 3),
        "ended_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "jobs": LEDGER}}
(WORK / "logs" / "ledger.json").write_text(json.dumps(meta, indent=2))
print(json.dumps(meta, indent=2))
size = sum(p.stat().st_size for p in WORK.rglob("*") if p.is_file())
print("outputs:", sorted(p.name for p in WORK.iterdir()), round(size / 1e6, 1), "MB")
'''


def build(mode, commit, account):
    jobs = job_list(mode)
    slug = f"u27-mech-{mode}"
    cells = [
        md(f"# USENIX '27 mechanism / L-Evict / quality: {slug}\n\nPrereg: "
           "`research/campaigns/usenix27_mechanism/PREREG_mechanism_quality.md`. Dev only, no training. "
           f"Code commit `{commit}`."),
        code(SETUP.format(repo=REPO, commit=commit, mode=mode)),
        code("JOBS = " + json.dumps(jobs, indent=1) + "\nprint([j['tag'] for j in JOBS])\n"),
        code(RUNNER.format()),
        code(LAUNCH.format()),
    ]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                      "name": "python3"},
                                       "language_info": {"name": "python", "version": "3.11"}},
          "nbformat": 4, "nbformat_minor": 5}
    d = ROOT / f"{slug}-{account}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "kernel.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    meta = {"id": f"{account}/{slug}", "title": slug, "code_file": "kernel.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "enable_tpu": False, "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
            "keywords": []}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("wrote", d, "|", len(jobs), "jobs, cap minutes total", sum(j["minutes"] for j in jobs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=("smoke", "a", "b"))
    ap.add_argument("--commit", required=True)
    ap.add_argument("--account", required=True, choices=ACCOUNTS)
    a = ap.parse_args()
    build(a.mode, a.commit, a.account)
