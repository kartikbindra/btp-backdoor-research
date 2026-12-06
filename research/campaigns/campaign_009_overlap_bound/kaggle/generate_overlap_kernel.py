"""Generate the Campaign 009 keep-set overlap-matrix Kaggle notebook + metadata.

Base-model probe (no training): clones the repo at COMMIT and runs
`scripts.run_overlap_matrix` over 160 dev prompts. Writes:
  research/campaigns/campaign_009_overlap_bound/kaggle/overlap_matrix/
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COMMIT = "ad72958900d714a073a8670dc3ae8e0141237c27"
REPO = "https://github.com/kartikbindra/btp-backdoor-research"
ACCOUNT = "k3tikvats"
SLUG = "c009-overlap-matrix"
OUT_NAME = "rt_c009_overlap"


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
print("repo head", head)
for rel in ("scripts/run_overlap_matrix.py","scripts/run_runtime_probe.py","src/pfseb/contrastive_bound.py","src/pfseb/eviction.py","src/pfseb/campaign008.py"):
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

RUNCELL = f'''OUT = WORK / "{OUT_NAME}"; OUT.mkdir(parents=True, exist_ok=True)
rc = run("overlap", ["scripts.run_overlap_matrix","--out_dir",str(OUT),"--max_items","160",
    "--retention","0.5","--bins","long_512","--seed","42","--max_minutes","90"])
print("overlap exit", rc)
if (OUT/"summary.json").exists():
    print((OUT/"summary.json").read_text())
else:
    print("NO SUMMARY -- see overlap.log tail:")
    print((WORK/"overlap.log").read_text()[-3000:])
'''

PACK = f'''stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
bundle = WORK / f"{OUT_NAME}_{{stamp}}"; bundle.mkdir(exist_ok=True)
o = WORK / "{OUT_NAME}"
if o.exists():
    shutil.copytree(o, bundle / o.name, dirs_exist_ok=True)
for item in WORK.iterdir():
    if item.is_file() and item.suffix in {{".json",".log"}}:
        shutil.copy2(item, bundle / item.name)
shutil.make_archive(str(WORK / "{OUT_NAME}_outputs"), "zip", bundle)
print("packaged", sorted(p.name for p in bundle.iterdir()))
'''

cells = [
    md(f"# Campaign 009 — keep-set overlap matrix (Direction 6.2)\n\n"
       f"Base model, no training. Pre-registration: "
       f"`research/campaigns/campaign_009_overlap_bound/PREREG_overlap_bound_2026_12_07.md`.\n"
       f"Commit `{COMMIT}`. 160 dev prompts (long_512), r=0.5, policies h2o/snapkv/scissorhands/"
       f"streamingllm/random/scrambled."),
    code(SETUP),
    code(RUNNER),
    code(RUNCELL),
    code(PACK),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
      "name": "python3"}, "language_info": {"name": "python", "version": "3.11"}},
      "nbformat": 4, "nbformat_minor": 5}

d = ROOT / "overlap_matrix"
d.mkdir(parents=True, exist_ok=True)
(d / "kernel.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
meta = {"id": f"{ACCOUNT}/{SLUG}", "title": SLUG, "code_file": "kernel.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_internet": True, "enable_tpu": False,
        "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "keywords": []}
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("wrote", d)
