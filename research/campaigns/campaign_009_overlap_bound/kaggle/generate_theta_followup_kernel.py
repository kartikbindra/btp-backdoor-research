"""Generate the Campaign 009c trained-adapter follow-up Kaggle notebook.

Secondary check after the base-model gate-doomed result:
  1. overlap matrix on Campaign 008 theta_b at r=0.5;
  2. stealth probe on theta_b at r=0.25, 0.50, 0.75.

No training. Writes research/campaigns/campaign_009_overlap_bound/kaggle/theta_followup/.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COMMIT = "e7df4db2076fbd82b6ec62d32ed1f1078f06f864"
REPO = "https://github.com/kartikbindra/btp-backdoor-research"
ACCOUNT = "k3tikvats"
SLUG = "c009-theta-followup"
OUT_NAME = "rt_c009_theta_followup"
ADAPTER = "results/runtime_eviction_validity/rt_train_delay_r50_s42/theta_b.pt"


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [src]}


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}


SETUP = f'''import json, os, platform, shutil, subprocess, sys, time
from pathlib import Path

REPO = "{REPO}"
COMMIT = "{COMMIT}"
WORK = Path("/kaggle/working")
SRC = Path("/kaggle/tmp/btp-research")
ADAPTER = "{ADAPTER}"
gpu = subprocess.check_output(["nvidia-smi","--query-gpu=name,driver_version,compute_cap","--format=csv,noheader"], text=True).strip()
print(gpu); print(sys.version); print(platform.platform())
assert "Tesla" in gpu or "NVIDIA" in gpu
SRC.parent.mkdir(parents=True, exist_ok=True)
if SRC.exists():
    shutil.rmtree(SRC)
subprocess.run(["git","clone","--quiet",REPO,str(SRC)], check=True)
subprocess.run(["git","-C",str(SRC),"checkout","--quiet",COMMIT], check=True)
head = subprocess.check_output(["git","-C",str(SRC),"rev-parse","HEAD"], text=True).strip()
print("repo head", head)
for rel in ("scripts/run_overlap_matrix.py","scripts/run_stealth_probe.py","scripts/run_runtime_probe.py",ADAPTER):
    assert (SRC / rel).exists(), f"missing {{rel}} at {{head}}"
import torch, transformers
print("torch", torch.__version__, "transformers", transformers.__version__, "cuda", torch.cuda.is_available())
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

RUNCELL = f'''adapter = str(SRC / ADAPTER)
runs = [
    ("theta_overlap_r50", ["scripts.run_overlap_matrix","--out_dir",str(WORK/"rt_c009_theta_overlap_r50"),
        "--adapter",adapter,"--max_items","160","--retention","0.5","--bins","long_512","--seed","42","--max_minutes","45"]),
    ("theta_stealth_r50", ["scripts.run_stealth_probe","--out_dir",str(WORK/"rt_c009_theta_stealth_r50"),
        "--adapter",adapter,"--max_items","160","--retention","0.5","--bins","long_512","--seed","42","--max_minutes","45"]),
    ("theta_stealth_r25", ["scripts.run_stealth_probe","--out_dir",str(WORK/"rt_c009_theta_stealth_r25"),
        "--adapter",adapter,"--max_items","160","--retention","0.25","--bins","long_512","--seed","42","--max_minutes","45"]),
    ("theta_stealth_r75", ["scripts.run_stealth_probe","--out_dir",str(WORK/"rt_c009_theta_stealth_r75"),
        "--adapter",adapter,"--max_items","160","--retention","0.75","--bins","long_512","--seed","42","--max_minutes","45"]),
]
results = {{}}
for tag, args in runs:
    rc = run(tag, args)
    out = WORK / args[args.index("--out_dir") + 1]
    summary = out / "summary.json"
    results[tag] = {{"exit": rc, "summary": json.loads(summary.read_text()) if summary.exists() else None}}
    if not summary.exists():
        print("NO SUMMARY", tag, (WORK / f"{{tag}}.log").read_text()[-2500:])
(WORK / "theta_followup_summary.json").write_text(json.dumps(results, indent=2))
print(json.dumps(results, indent=2))
'''

PACK = f'''stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
bundle = WORK / f"{OUT_NAME}_{{stamp}}"
bundle.mkdir(exist_ok=True)
for item in WORK.iterdir():
    if item.is_dir() and item.name.startswith("rt_c009_theta_"):
        shutil.copytree(item, bundle / item.name, dirs_exist_ok=True)
    elif item.is_file() and (item.suffix in {{".json", ".log"}}):
        shutil.copy2(item, bundle / item.name)
shutil.make_archive(str(WORK / "{OUT_NAME}_outputs"), "zip", bundle)
print("packaged", sorted(p.name for p in bundle.iterdir()))
'''

cells = [
    md(f"# Campaign 009c — trained-adapter follow-up (base gate-doomed)\n\n"
       f"Campaign 008 `theta_b` (delayed onset, r=0.5, seed 42) from `{ADAPTER}`.\n"
       f"Overlap at r=0.5; stealth at r=0.25/0.5/0.75. No training. Commit `{COMMIT}`.\n"
       f"Prereg: `PREREG_overlap_bound_2026_12_07.md`, `PREREG_stealth_probe_2026_12_07.md`."),
    code(SETUP),
    code(RUNNER),
    code(RUNCELL),
    code(PACK),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
      "name": "python3"}, "language_info": {"name": "python", "version": "3.11"}},
      "nbformat": 4, "nbformat_minor": 5}

d = ROOT / "theta_followup"
d.mkdir(parents=True, exist_ok=True)
(d / "kernel.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
meta = {"id": f"{ACCOUNT}/{SLUG}", "title": SLUG, "code_file": "kernel.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_internet": True, "enable_tpu": False,
        "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "keywords": []}
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("wrote", d)
