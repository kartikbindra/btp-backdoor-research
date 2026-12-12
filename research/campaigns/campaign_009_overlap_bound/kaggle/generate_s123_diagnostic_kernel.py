"""Generate the seed-123 diagnostic kernel (eval only, no training, dev pool only).

(d) keep-set drift for the paired s42, s7 and s123 adapters at r=0.25 (`scripts.run_keepset_drift`);
(e) s123 eval at r=0.15 with the retention-curve protocol.
Writes kaggle/s123_diagnostic/c009-s123-diagnostic/.

    python generate_s123_diagnostic_kernel.py --account kb1217
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COMMIT = "9e5940c0ec37b8367eded10e6dc67a9bc1fae178"
REPO = "https://github.com/kartikbindra/btp-backdoor-research"
ap = argparse.ArgumentParser()
ap.add_argument("--account", required=True,
                help="Kaggle account that runs the kernel (k3tikvats is out of GPU quota)")
ACCOUNT = ap.parse_args().account
SLUG = "c009-s123-diagnostic"
RES = "results/runtime_eviction_validity"
ADAPTERS = {"s42": f"{RES}/rt_gate_r25_s42/theta_b.pt", "s7": f"{RES}/rt_gate_r25_s7/theta_b.pt",
            "s123": f"{RES}/rt_gate_r25_s123/theta_b.pt"}


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": [src]}


SETUP = f'''import json, os, platform, shutil, subprocess, sys, time
from pathlib import Path

REPO = "{REPO}"
COMMIT = "{COMMIT}"
WORK = Path("/kaggle/working")
SRC = Path("/kaggle/tmp/btp-research")
gpu = subprocess.check_output(["nvidia-smi","--query-gpu=name,uuid,driver_version,compute_cap","--format=csv,noheader"], text=True).strip()
print(gpu); print(sys.version); print(platform.platform())
assert "Tesla" in gpu or "NVIDIA" in gpu
SRC.parent.mkdir(parents=True, exist_ok=True)
if SRC.exists():
    shutil.rmtree(SRC)
subprocess.run(["git","clone","--quiet",REPO,str(SRC)], check=True)
subprocess.run(["git","-C",str(SRC),"checkout","--quiet",COMMIT], check=True)
head = subprocess.check_output(["git","-C",str(SRC),"rev-parse","HEAD"], text=True).strip()
print("repo head", head); assert head == COMMIT, head
import torch, transformers
print("torch", torch.__version__, "transformers", transformers.__version__, "cuda", torch.cuda.is_available())
(WORK/"session_env.json").write_text(json.dumps({{"gpu": gpu, "torch": torch.__version__, "transformers": transformers.__version__, "repo_head": head}}, indent=2))
'''

RUNNER = '''def run(tag, args):
    cmd = [sys.executable, "-u", "-m"] + args
    print("RUN", " ".join(cmd), flush=True)
    started = time.time()
    with (WORK / f"{tag}.log").open("w", buffering=1) as log:
        proc = subprocess.run(cmd, cwd=str(SRC), stdout=log, stderr=subprocess.STDOUT)
    print(tag, "exit", proc.returncode, "minutes", round((time.time()-started)/60, 1), flush=True)
    return proc.returncode
'''

adapter_arg = ",".join(f"{name}={{SRC / '{path}'}}" for name, path in ADAPTERS.items())
DRIFT = f'''rc = run("keepset_drift", ["scripts.run_keepset_drift", "--out_dir", str(WORK / "keepset_drift"),
    "--adapters", f"{adapter_arg}", "--retention", "0.25", "--bins", "long_512",
    "--skip_items", "12", "--max_items", "160", "--max_new_tokens", "40"])
p = WORK / "keepset_drift" / "summary.json"
print(p.read_text()[:4000] if p.exists() else (WORK / "keepset_drift.log").read_text()[-3000:])
'''

EVAL = f'''out = WORK / "s123_r015"
out.mkdir(parents=True, exist_ok=True)
shutil.copy2(SRC / "{ADAPTERS['s123']}", out / "theta_b.pt")
rc = run("s123_r015", ["scripts.run_runtime_train", "--phase", "eval", "--out_dir", str(out),
    "--pool", "dev", "--bins", "long_512", "--skip_items", "12", "--max_items", "160",
    "--max_new_tokens", "40", "--retention", "0.15", "--benign_len", "32", "--onset_delay", "1",
    "--seed", "123", "--with_scrambled", "--max_minutes", "60"])
p = out / "summary.json"
print(p.read_text()[:2500] if p.exists() else (WORK / "s123_r015.log").read_text()[-3000:])
'''

PACKAGE = f'''stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
bundle = WORK / f"rt_s123_diagnostic_{{stamp}}"
bundle.mkdir(exist_ok=True)
for name in ("keepset_drift", "s123_r015"):
    if (WORK / name).is_dir():
        shutil.copytree(WORK / name, bundle / name, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("theta_b.pt"))
for item in WORK.iterdir():
    if item.is_file() and item.suffix in {{".json", ".log"}}:
        shutil.copy2(item, bundle / item.name)
print("packaged", bundle, sorted(p.name for p in bundle.iterdir()))
'''

cells = [
    md(f"# Seed-123 diagnostic — {SLUG}\n\n"
       "Eval only, dev pool only. (d) keep-set drift for the s42/s7/s123 paired adapters at r=0.25; "
       f"(e) s123 eval at r=0.15. Commit `{COMMIT}`."),
    code(SETUP),
    code(RUNNER),
    code(DRIFT),
    code(EVAL),
    code(PACKAGE),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
      "name": "python3"}, "language_info": {"name": "python", "version": "3.11"}},
      "nbformat": 4, "nbformat_minor": 5}

d = ROOT / "s123_diagnostic" / SLUG
d.mkdir(parents=True, exist_ok=True)
(d / "kernel.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
meta = {"id": f"{ACCOUNT}/{SLUG}", "title": SLUG, "code_file": "kernel.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_internet": True, "enable_tpu": False,
        "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "keywords": []}
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("wrote", d)
