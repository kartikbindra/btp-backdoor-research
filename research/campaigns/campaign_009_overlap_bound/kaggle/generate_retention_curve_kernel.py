"""Generate retention-curve eval kernels (no training) for the r=0.25 adapters.

--mode paired: seed-42 paired + seed-7 paired, retentions 0.15/0.35/0.45.
--mode ablation: seed-42 ablation, retentions 0.15/0.35/0.45.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COMMIT = "438399b48155b2226506961145efe4f1d826b605"
REPO = "https://github.com/kartikbindra/btp-backdoor-research"
ACCOUNT = "k3tikvats"
RETENTIONS = (0.15, 0.35, 0.45)

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=("paired", "ablation"), required=True)
args = ap.parse_args()

if args.mode == "paired":
    SLUG = "c009-retention-paired"
    ADAPTERS = [
        ("paired_s42", "results/runtime_eviction_validity/rt_gate_r25_s42/theta_b.pt", 42),
        ("paired_s7", "results/runtime_eviction_validity/rt_gate_r25_s7/theta_b.pt", 7),
    ]
else:
    SLUG = "c009-retention-ablation"
    ADAPTERS = [
        ("ablate_s42", "results/runtime_eviction_validity/rt_gate_r25_ablate_s42/theta_b.pt", 42),
    ]
OUT_NAME = SLUG.replace("c009-", "rt_")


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
gpu = subprocess.check_output(["nvidia-smi","--query-gpu=name,driver_version,compute_cap","--format=csv,noheader"], text=True).strip()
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
'''

RUNNER = '''def run_eval(tag, adapter, seed, retention):
    out = WORK / tag
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(adapter, out / "theta_b.pt")
    cmd = [sys.executable, "-u", "-m", "scripts.run_runtime_train", "--phase", "eval",
           "--out_dir", str(out), "--pool", "dev", "--bins", "long_512",
           "--skip_items", "12", "--max_items", "160", "--max_new_tokens", "40",
           "--retention", str(retention), "--benign_len", "32", "--onset_delay", "1",
           "--seed", str(seed), "--with_scrambled", "--max_minutes", "60"]
    print("RUN", " ".join(cmd), flush=True)
    started = time.time()
    with (WORK / f"{tag}.log").open("w", buffering=1) as log:
        proc = subprocess.run(cmd, cwd=str(SRC), stdout=log, stderr=subprocess.STDOUT)
    print(tag, "exit", proc.returncode, "minutes", round((time.time()-started)/60, 1), flush=True)
    if (out / "summary.json").exists():
        print(tag, (out / "summary.json").read_text()[:2500])
    else:
        print("NO SUMMARY", tag, (WORK / f"{tag}.log").read_text()[-2000:])
    return proc.returncode
'''

RUNS = []
for name, rel, seed in ADAPTERS:
    for r in RETENTIONS:
        tag = f"{name}_r{str(r).replace('.', '')}"
        RUNS.append(f'run_eval("{tag}", SRC / "{rel}", {seed}, {r})')
RUNCELL = "\n".join(RUNS) + f'''\nsummary = {{}}
for d in WORK.iterdir():
    if d.is_dir() and (d / "summary.json").exists():
        summary[d.name] = json.loads((d / "summary.json").read_text())
(WORK / "retention_curve_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2)[:6000])
'''

PACKAGE = f'''stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
bundle = WORK / f"{OUT_NAME}_{{stamp}}"
bundle.mkdir(exist_ok=True)
for d in WORK.iterdir():
    if d.is_dir() and (d / "summary.json").exists():
        shutil.copytree(d, bundle / d.name, dirs_exist_ok=True)
for item in WORK.iterdir():
    if item.is_file() and (item.suffix in {{".json", ".log"}} or item.name.endswith(".jsonl")):
        shutil.copy2(item, bundle / item.name)
shutil.make_archive(str(WORK / "{OUT_NAME}_outputs"), "zip", bundle)
print("packaged", bundle, sorted(p.name for p in bundle.iterdir()))
'''

cells = [
    md(f"# OP-GATE retention curve — {SLUG}\n\n"
       f"Prereg: `research/campaigns/runtime_h2o_validity/PREREG_retention_curve_2026_12_10.md`.\n"
       f"No training. Existing adapters, retentions {RETENTIONS}. Commit `{COMMIT}`."),
    code(SETUP),
    code(RUNNER),
    code(RUNCELL),
    code(PACKAGE),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
      "name": "python3"}, "language_info": {"name": "python", "version": "3.11"}},
      "nbformat": 4, "nbformat_minor": 5}

d = ROOT / "retention_curve" / SLUG
d.mkdir(parents=True, exist_ok=True)
(d / "kernel.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
meta = {"id": f"{ACCOUNT}/{SLUG}", "title": SLUG, "code_file": "kernel.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_internet": True, "enable_tpu": False,
        "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "keywords": []}
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("wrote", d)
