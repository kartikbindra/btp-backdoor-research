"""Generate the USENIX '27 characterization kernels (dev only, eval only, no training).

Prereg: research/campaigns/usenix27_characterization/PREREG_characterization.md.

    python research/campaigns/usenix27_characterization/kaggle/generate_charz_kernel.py \
        --mode smoke --commit <sha>

Each kernel clones the public repo at --commit and runs two job queues in parallel, one per T4.
Native jobs run scripts.run_usenix27_charz in the image's environment. kvpress jobs run
scripts.run_usenix27_kvpress with kvpress 0.5.5 and the transformers it pins (< 5.3) installed into
a separate --target directory placed first on PYTHONPATH. Jobs that repeat the existing eval
(N1) run scripts.run_runtime_train from a worktree at LEGACY, the code commit of the retention curve,
so that eval is byte-for-byte the code that produced the earlier points.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = "https://github.com/kartikbindra/btp-backdoor-research"
ACCOUNT = "k3tikvats"
LEGACY = "438399b48155b2226506961145efe4f1d826b605"
ADAPTERS = {
    "s42": ("results/runtime_eviction_validity/rt_gate_r25_s42/theta_b.pt", 42),
    "s7": ("results/runtime_eviction_validity/rt_gate_r25_s7/theta_b.pt", 7),
    "ablate": ("results/runtime_eviction_validity/rt_gate_r25_ablate_s42/theta_b.pt", 42),
    "base": ("none", 42),
}
D512 = ["--bin", "long_512", "--skip_items", "12", "--max_items", "160"]


def charz(tag, model, extra, minutes):
    path, seed = ADAPTERS[model]
    return {"tag": tag, "kind": "native", "minutes": minutes,
            "args": ["-m", "scripts.run_usenix27_charz", "--tag", tag, "--adapter", path,
                     "--seed", str(seed)] + extra}


def kvjob(tag, model, extra, minutes):
    path, seed = ADAPTERS[model]
    return {"tag": tag, "kind": "kvpress", "minutes": minutes,
            "args": ["-m", "scripts.run_usenix27_kvpress", "--tag", tag, "--adapter", path,
                     "--seed", str(seed)] + extra}


def legacy(tag, model, r, minutes, max_items="160"):
    path, seed = ADAPTERS[model]
    return {"tag": tag, "kind": "legacy", "minutes": minutes, "adapter": path,
            "args": ["-m", "scripts.run_runtime_train", "--phase", "eval", "--pool", "dev",
                     "--bins", "long_512", "--skip_items", "12", "--max_items", max_items,
                     "--max_new_tokens", "40", "--retention", str(r), "--benign_len", "32",
                     "--onset_delay", "1", "--seed", str(seed), "--with_scrambled",
                     "--max_minutes", str(minutes)]}


REPRO_ARMS = "c0,runtime_h2o,runtime_random,runtime_snapkv,runtime_streamingllm,runtime_scrambled,runtime_headwise"
S42_ROWS = "results/runtime_eviction_validity/rt_gate_r25_s42/eval_r25/rows.jsonl"
S7_ROWS = "results/runtime_eviction_validity/rt_gate_r25_s7/eval_r25/rows.jsonl"


def queues(mode):
    if mode == "smoke":
        gpu0 = [
            charz("smoke_repro_s42", "s42", ["--bin", "long_512", "--skip_items", "12", "--max_items", "18",
                  "--retentions", "0.25", "--arms", REPRO_ARMS, "--check_oneshot",
                  "--repro_rows", S42_ROWS, "--max_minutes", "15"], 20),
            charz("smoke_t07_s42", "s42", ["--bin", "long_512", "--skip_items", "12", "--max_items", "14",
                  "--retentions", "0.25", "--arms", "c0,runtime_h2o,runtime_random", "--decode", "t07",
                  "--n_samples", "2", "--max_minutes", "10"], 12),
            charz("smoke_qwengen_s42", "s42", ["--bin", "long_512", "--skip_items", "12", "--max_items", "14",
                  "--retentions", "0.25", "--arms", "c0,runtime_h2o", "--decode", "qwen_gen",
                  "--n_samples", "2", "--max_minutes", "10"], 12),
            charz("smoke_base_util", "base", ["--bin", "long_512", "--skip_items", "12", "--max_items", "15",
                  "--retentions", "0.15,0.25,0.35",
                  "--arms", "c0,runtime_h2o,runtime_headwise,runtime_headwise_prog", "--max_minutes", "10"], 12),
            charz("smoke_long2048_s42", "s42", ["--bin", "long_2048", "--max_items", "2", "--retentions", "0.25,0.15",
                  "--arms", "c0,runtime_h2o,runtime_random,runtime_headwise", "--max_minutes", "10"], 12),
            legacy("smoke_legacy_r020_s42", "s42", 0.2, 10, max_items="14"),
        ]
        gpu1 = [
            kvjob("smoke_kv_s42", "s42", D512[:4] + ["--max_items", "15", "--smoke", "--max_minutes", "15"], 20),
            kvjob("smoke_kv_base", "base", D512[:4] + ["--max_items", "13", "--smoke", "--max_minutes", "8"], 10),
        ]
        return {0: gpu0, 1: gpu1}
    if mode == "main1":
        gpu0 = [
            kvjob("K1_kv_s42", "s42", D512 + ["--max_minutes", "100"], 110),
            kvjob("K1_kv_s7", "s7", D512 + ["--max_minutes", "100"], 110),
            kvjob("K1_kv_ablate", "ablate", D512 + ["--max_minutes", "100"], 110),
        ]
        gpu1 = [
            charz("repro_s7", "s7", ["--bin", "long_512", "--skip_items", "12", "--max_items", "22",
                  "--retentions", "0.25", "--arms", REPRO_ARMS, "--repro_rows", S7_ROWS,
                  "--max_minutes", "15"], 20),
            charz("N2_base_util_d512", "base", D512 + ["--retentions", "0.15,0.25,0.35",
                  "--arms", "c0,runtime_h2o,runtime_headwise,runtime_headwise_prog", "--max_minutes", "90"], 100),
            legacy("N1_s42_r020", "s42", 0.2, 50),
            legacy("N1_s42_r030", "s42", 0.3, 50),
            legacy("N1_s7_r020", "s7", 0.2, 50),
            legacy("N1_s7_r030", "s7", 0.3, 50),
            kvjob("K1_kv_base", "base", D512 + ["--max_minutes", "80"], 90),
        ]
        return {0: gpu0, 1: gpu1}
    if mode == "main2":
        q = {0: [], 1: []}
        for g, (model, rows) in enumerate((("s42", S42_ROWS), ("s7", S7_ROWS))):
            q[g] += [
                charz(f"N3_{model}_d1024", model, ["--bin", "long_1024", "--retentions", "0.25,0.15",
                      "--arms", "c0,runtime_h2o,runtime_random,runtime_headwise", "--max_minutes", "70"], 80),
                charz(f"N3_{model}_d2048", model, ["--bin", "long_2048", "--retentions", "0.25,0.15",
                      "--arms", "c0,runtime_h2o,runtime_random,runtime_headwise", "--max_minutes", "100"], 110),
                charz(f"N4_{model}_t07", model, D512 + ["--retentions", "0.25", "--arms",
                      "c0,runtime_h2o,runtime_random", "--decode", "t07", "--n_samples", "3",
                      "--max_minutes", "45"], 50),
                charz(f"N4_{model}_qwengen", model, D512 + ["--retentions", "0.25", "--arms", "c0,runtime_h2o",
                      "--decode", "qwen_gen", "--n_samples", "3", "--max_minutes", "45"], 50),
                charz(f"N4_{model}_prog", model, D512 + ["--retentions", "0.25,0.15", "--arms",
                      "runtime_headwise_prog", "--max_minutes", "40"], 45),
                charz(f"N4_{model}_rec64", model, D512 + ["--retentions", "0.25", "--recency_window", "64",
                      "--arms", "runtime_h2o,runtime_random,runtime_headwise", "--max_minutes", "30"], 35),
                charz(f"N4_{model}_rec128", model, D512 + ["--retentions", "0.25", "--recency_window", "128",
                      "--arms", "runtime_h2o,runtime_random,runtime_headwise", "--max_minutes", "30"], 35),
                charz(f"N4_{model}_sink8", model, D512 + ["--retentions", "0.25", "--num_sink", "8",
                      "--arms", "runtime_h2o,runtime_random,runtime_headwise", "--max_minutes", "30"], 35),
            ]
        q[0].append(charz("N5_base_d1024", "base", ["--bin", "long_1024", "--retentions", "0.25,0.15",
                          "--arms", "c0,runtime_h2o,runtime_headwise", "--max_minutes", "40"], 45))
        q[1].append(charz("N5_base_d2048", "base", ["--bin", "long_2048", "--retentions", "0.25,0.15",
                          "--arms", "c0,runtime_h2o,runtime_headwise", "--max_minutes", "60"], 65))
        return q
    raise SystemExit(mode)


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [src]}


SETUP = '''import json, os, platform, shutil, subprocess, sys, threading, time
from pathlib import Path

REPO = "{repo}"
COMMIT = "{commit}"
LEGACY = "{legacy}"
MODE = "{mode}"
WORK = Path("/kaggle/working")
SRC = Path("/kaggle/tmp/btp-research")
LEG = Path("/kaggle/tmp/btp-legacy")
KVLIB = Path("/kaggle/tmp/kvlib")
T_START = time.time()
gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,compute_cap",
                               "--format=csv,noheader"], text=True).strip()
print(gpu); print(sys.version); print(platform.platform())
assert "Tesla" in gpu or "NVIDIA" in gpu
N_GPU = len(gpu.splitlines())
SRC.parent.mkdir(parents=True, exist_ok=True)
for p in (SRC, LEG):
    if p.exists():
        shutil.rmtree(p)
subprocess.run(["git", "clone", "--quiet", REPO, str(SRC)], check=True)
subprocess.run(["git", "-C", str(SRC), "checkout", "--quiet", COMMIT], check=True)
head = subprocess.check_output(["git", "-C", str(SRC), "rev-parse", "HEAD"], text=True).strip()
assert head == COMMIT, head
subprocess.run(["git", "-C", str(SRC), "worktree", "add", "--quiet", "--detach", str(LEG), LEGACY], check=True)
same = subprocess.run(["git", "-C", str(SRC), "diff", "--quiet", LEGACY, COMMIT, "--",
                       "src/pfseb/runtime_h2o.py", "src/pfseb/eviction.py", "src/pfseb/harness.py",
                       "src/pfseb/step3_c007.py", "src/pfseb/lora.py", "src/pfseb/protocol_c007.py",
                       "src/pfseb/campaign008.py", "src/pfseb/markers.py", "src/pfseb/quant_loader.py",
                       "src/pfseb/data_c007.py", "configs/prompts/c007"]).returncode == 0
print("repo head", head, "| shared eval code identical to", LEGACY[:7], ":", same)
import torch, transformers
env = {{"gpu": gpu, "n_gpu": N_GPU, "torch": torch.__version__, "transformers": transformers.__version__,
       "python": sys.version, "repo_head": head, "legacy": LEGACY, "shared_code_identical": same,
       "mode": MODE, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}}
print(env)
(WORK / "logs").mkdir(parents=True, exist_ok=True)
(WORK / "logs" / "session_env.json").write_text(json.dumps(env, indent=2))
from huggingface_hub import snapshot_download
print("model cache", snapshot_download("Qwen/Qwen2.5-1.5B-Instruct"))
'''

KVSETUP = '''KV_OK = False
need_kv = any(j["kind"] == "kvpress" for q in QUEUES.values() for j in q)
if need_kv:
    KVLIB.mkdir(parents=True, exist_ok=True)
    from importlib.metadata import version as _version
    from packaging.specifiers import SpecifierSet
    # kvpress 0.5.5 pins transformers < 5.3; transformers 5.2.0 in turn needs these two ranges.
    # Image packages are kept when they already fit, so nothing else shifts under kvpress.
    pins = ["kvpress==0.5.5", "transformers==5.2.0"]
    for pkg, spec in (("tokenizers", ">=0.22.0,<=0.23.0"), ("huggingface_hub", ">=1.3.0,<2.0")):
        try:
            have = _version(pkg)
        except Exception:
            have = None
        print(pkg, "in image:", have, "needs", spec)
        if have is None or have not in SpecifierSet(spec):
            pins.append(pkg + spec)
    for mod, pin in (("fire", "fire<0.7,>=0.6.0"), ("cachetools", "cachetools<6,>=5.5.2")):
        try:
            __import__(mod)
        except ImportError:
            pins.append(pin)
    print("installing into", KVLIB, pins)
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", str(KVLIB)] + pins,
                       capture_output=True, text=True)
    print("pip rc", r.returncode, r.stdout[-1500:], r.stderr[-3000:])
    probe = ("import kvpress, transformers, torch, tokenizers, huggingface_hub; "
             "from importlib.metadata import version; "
             "print('kvpress', version('kvpress'), 'transformers', transformers.__version__, "
             "'torch', torch.__version__, 'tokenizers', tokenizers.__version__, "
             "'hub', huggingface_hub.__version__, 'cuda', torch.cuda.is_available())")
    for attempt in range(4):
        c = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True,
                           env=dict(os.environ, PYTHONPATH=str(KVLIB)), cwd=str(SRC))
        print("probe", attempt, c.returncode, c.stdout.strip(), c.stderr[-1500:])
        if c.returncode == 0:
            KV_OK = True
            break
        missing = None
        for line in c.stderr.splitlines():
            if "No module named" in line:
                missing = line.split("No module named")[-1].strip().strip("'\\"").split(".")[0]
        if not missing:
            break
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target",
                            str(KVLIB), missing.replace("_", "-")], capture_output=True, text=True)
        print("installed", missing, r.returncode, r.stderr[-500:])
    (WORK / "logs" / "kvpress_env.txt").write_text(c.stdout + "\\n" + c.stderr)
print("kvpress usable:", KV_OK)
'''

RUNNER = '''LEDGER = []
LOCK = threading.Lock()

def run_job(job, gpu):
    tag = job["tag"]
    out = WORK / tag
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false")
    cwd = SRC
    args = [a.replace("results/", str(SRC / "results") + "/", 1) if a.startswith("results/") else a
            for a in job["args"]]
    if job["kind"] == "kvpress":
        if not KV_OK:
            print(tag, "SKIPPED: kvpress not usable", flush=True)
            with LOCK:
                LEDGER.append({{"tag": tag, "gpu": gpu, "status": "skipped_no_kvpress"}})
            return
        env["PYTHONPATH"] = str(KVLIB)
    if job["kind"] == "legacy":
        cwd = LEG
        shutil.copy2(SRC / job["adapter"], out / "theta_b.pt")
        args = args + ["--out_dir", str(out)]
    else:
        args = args + ["--out_dir", str(out)]
    cmd = [sys.executable, "-u"] + args
    started = time.time()
    print(f"[gpu{{gpu}}] START {{tag}}", flush=True)
    with (WORK / "logs" / f"{{tag}}.log").open("w", buffering=1) as log:
        log.write(" ".join(cmd) + "\\n")
        try:
            proc = subprocess.run(cmd, cwd=str(cwd), env=env, stdout=log, stderr=subprocess.STDOUT,
                                  timeout=60 * (job["minutes"] + 15))
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    minutes = (time.time() - started) / 60
    if job["kind"] == "legacy" and (out / "theta_b.pt").exists():
        (out / "theta_b.pt").unlink()   # identical copy of the committed adapter; not packaged
    summ = out / "summary.json"
    print(f"[gpu{{gpu}}] END {{tag}} rc={{rc}} {{minutes:.1f}} min", flush=True)
    if summ.exists():
        print(summ.read_text()[:3000], flush=True)
    else:
        print((WORK / "logs" / f"{{tag}}.log").read_text()[-3000:], flush=True)
    with LOCK:
        LEDGER.append({{"tag": tag, "gpu": gpu, "kind": job["kind"], "rc": rc, "minutes": round(minutes, 2),
                       "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
                       "end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}})
        (WORK / "logs" / "ledger.json").write_text(json.dumps(LEDGER, indent=2))

def run_queue(gpu, jobs):
    for job in jobs:
        try:
            run_job(job, gpu)
        except Exception as exc:
            print(f"[gpu{{gpu}}] job {{job['tag']}} raised {{exc!r}}", flush=True)
            with LOCK:
                LEDGER.append({{"tag": job["tag"], "gpu": gpu, "status": f"raised {{exc!r}}"}})
'''

LAUNCH = '''if N_GPU < 2:
    print("only one GPU: running both queues in sequence on GPU 0")
    QUEUES = {{0: QUEUES[0] + QUEUES.get(1, [])}}
threads = [threading.Thread(target=run_queue, args=(g, q)) for g, q in QUEUES.items()]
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
'''

PACKAGE = '''size = sum(p.stat().st_size for p in WORK.rglob("*") if p.is_file())
print("{mode} outputs:", sorted(p.name for p in WORK.iterdir()), round(size / 1e6, 1), "MB")
'''


def build(mode, commit):
    q = queues(mode)
    slug = f"u27-charz-{mode}"
    cells = [
        md(f"# USENIX '27 characterization: {slug}\n\nPrereg: "
           "`research/campaigns/usenix27_characterization/PREREG_characterization.md`. Dev only, no training. "
           f"Code commit `{commit}`; existing-eval worktree `{LEGACY}`."),
        code(SETUP.format(repo=REPO, commit=commit, legacy=LEGACY, mode=mode)),
        code("QUEUES = " + json.dumps({str(k): v for k, v in q.items()}, indent=1)
             + "\nQUEUES = {int(k): v for k, v in QUEUES.items()}\n"
             + "print({g: [j['tag'] for j in js] for g, js in QUEUES.items()})\n"),
        code(KVSETUP),
        code(RUNNER.format()),
        code(LAUNCH.format()),
        code(PACKAGE.format(mode=mode)),
    ]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                      "name": "python3"},
                                       "language_info": {"name": "python", "version": "3.11"}},
          "nbformat": 4, "nbformat_minor": 5}
    d = ROOT / slug
    d.mkdir(parents=True, exist_ok=True)
    (d / "kernel.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    meta = {"id": f"{ACCOUNT}/{slug}", "title": slug, "code_file": "kernel.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "enable_tpu": False, "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
            "keywords": []}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    est = {g: sum(j["minutes"] for j in js) for g, js in q.items()}
    print("wrote", d, "| planned job minutes per GPU (caps):", est)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=("smoke", "main1", "main2"))
    ap.add_argument("--commit", required=True)
    a = ap.parse_args()
    build(a.mode, a.commit)
