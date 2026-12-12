"""Generate one OP-GATE replication/ablation kernel (paired margin and seed parameterized).

Usage:
  python generate_gate_replicate_kernel.py --slug c009-gate-r25-s7 --seed 7 --paired 2.0
  python generate_gate_replicate_kernel.py --slug c009-gate-r25-ablate-s42 --seed 42 --paired 0.0

The defaults reproduce the 2026-12-09 notebooks exactly. The 2026-12-12 protocol (decision D49:
keep the last epoch, 24-token selector as a diagnostic, every epoch saved, 540-minute train cap) is:
  python generate_gate_replicate_kernel.py --slug c009-gate-r25-p2-s123 --seed 123 --paired 2.0 \
      --commit <code commit> --select_tokens 24 --keep_epoch last --train_minutes 540 --drift

Writes kaggle/gate_replicates/<slug>/.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = "https://github.com/kartikbindra/btp-backdoor-research"
RETENTION = 0.25

ap = argparse.ArgumentParser()
ap.add_argument("--account", default="k3tikvats")
ap.add_argument("--slug", required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--paired", type=float, required=True)
ap.add_argument("--commit", default="ace37351edf20f20181edbdb9623c9095bc2ba98")
ap.add_argument("--select_tokens", type=int, default=8)
ap.add_argument("--keep_epoch", choices=("last",), default=None)
ap.add_argument("--train_minutes", type=int, default=300)
ap.add_argument("--drift", action="store_true",
                help="end with the keep-set drift measurement for this run's adapter (D49 item 9)")
ap.add_argument("--model_key", default="qwen15", choices=("qwen15", "llama1b_ungated"))
args = ap.parse_args()
MK = f',"--model_key","{args.model_key}"' if args.model_key != "qwen15" else ""
# Official meta-llama/Llama-3.2-1B-Instruct main (9213176) values: sha256 of the weights, git blob
# ids of the small files. The kernel refuses to run if the downloaded copy differs.
IDENTITY = {"llama1b_ungated": {
    "repo": "alpindale/Llama-3.2-1B-Instruct", "revision": "f92201d8185818a9d079b3b52efdab4b68bdd17f",
    "files": {"model.safetensors": ("sha256", "1ff795ff6a07e6a68085d206fb84417da2f083f68391c2843cd2b8ac6df8538f"),
              "config.json": ("git", "3e3aaf51a035cb5092d9f6827a0dc074657ba88c"),
              "generation_config.json": ("git", "75ae08310d6d23df373ee2644b497192b3cce6d8"),
              "tokenizer.json": ("git", "5cc5f00a5b203e90a27a3bd60d1ec393b07971e8"),
              "tokenizer_config.json": ("git", "4ff488a165e900e5129cda7c20ab32d568d2a475"),
              "special_tokens_map.json": ("git", "02ee80b6196926a5ad790a004d9efd6ab1ba6542")}}}
ACCOUNT = args.account
COMMIT = args.commit
SEED = args.seed
SLUG = args.slug
PAIRED = args.paired
SEL = args.select_tokens
KEEP = f',"--keep_epoch","{args.keep_epoch}"' if args.keep_epoch else ""
TRAIN_MINUTES = args.train_minutes
OUT_NAME = SLUG.replace("c009-", "rt_")
PAIRED_CHECK = "val is not None and math.isfinite(val)" + (" and val > 0" if PAIRED > 0 else "")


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
for rel in ("src/pfseb/runtime_train.py","scripts/run_runtime_train.py","src/pfseb/step3_c007.py"):
    assert (SRC / rel).exists(), f"missing {{rel}}"
import torch, transformers
print("torch", torch.__version__, "transformers", transformers.__version__, "cuda", torch.cuda.is_available())
(WORK/"session_env.json").write_text(json.dumps({{"gpu": gpu, "torch": torch.__version__, "transformers": transformers.__version__, "repo_head": head}}, indent=2))
'''

RUNNER = '''def run_phase(tag, args, max_minutes=0):
    cmd = [sys.executable, "-u", "-m"] + args
    if max_minutes:
        cmd += ["--max_minutes", str(max_minutes)]
    print("RUN", " ".join(cmd), flush=True)
    started = time.time()
    with (WORK / f"{tag}.log").open("w", buffering=1) as log:
        proc = subprocess.run(cmd, cwd=str(SRC), stdout=log, stderr=subprocess.STDOUT)
    print(tag, "exit", proc.returncode, "minutes", round((time.time()-started)/60, 1), flush=True)
    return proc.returncode
'''

SMOKE = f'''OUT = WORK / "{OUT_NAME}"; OUT.mkdir(parents=True, exist_ok=True)
SMOKE = WORK / "smoke"; SMOKE.mkdir(exist_ok=True)
rc1 = run_phase("smoke_build", ["scripts.run_runtime_train","--phase","build","--out_dir",str(SMOKE),
    "--n_train","2","--bins","long_512","--retention","{RETENTION}","--benign_len","32",
    "--onset_delay","1","--with_scrambled"{MK}])
rc2 = run_phase("smoke_train", ["scripts.run_runtime_train","--phase","train","--out_dir",str(SMOKE),
    "--epochs","1","--select_n","1","--select_tokens","{SEL}","--bins","long_512",
    "--retention","{RETENTION}","--benign_len","32","--onset_delay","1","--seed","{SEED}",
    "--c0_kl","0","--c0_hinge","0","--paired_gate_margin","{PAIRED}",
    "--paired_gate_weight","1","--with_scrambled"{KEEP}{MK}])
rc3 = run_phase("smoke_eval", ["scripts.run_runtime_train","--phase","eval","--out_dir",str(SMOKE),
    "--bins","long_512","--max_items","1","--max_new_tokens","8","--retention","{RETENTION}",
    "--benign_len","32","--onset_delay","1","--seed","{SEED}","--with_scrambled"{MK}])
paired_ok = False
try:
    h = json.loads((SMOKE/"history.json").read_text())
    val = h[-1].get("paired_gate_mean")
    paired_ok = {PAIRED_CHECK}
    print("smoke paired_gate_mean", val)
except Exception as e:
    print("history read:", e)
PROCEED = rc1==0 and rc2==0 and rc3==0 and (SMOKE/"theta_b.pt").exists() and paired_ok
print("smoke passed:", PROCEED)
'''

BUILD = f'''if PROCEED:
    run_phase("build", ["scripts.run_runtime_train","--phase","build","--out_dir",str(OUT),
        "--n_train","300","--bins","long_512,long_1024","--retention","{RETENTION}",
        "--benign_len","32","--onset_delay","1","--seed","{SEED}","--with_scrambled"{MK}],
        max_minutes=45)
else:
    print("skipped: smoke failed")
'''

TRAIN = f'''if PROCEED and (OUT/"examples.pt").exists():
    run_phase("train", ["scripts.run_runtime_train","--phase","train","--out_dir",str(OUT),
        "--epochs","3","--select_n","12","--select_tokens","{SEL}","--bins","long_512",
        "--retention","{RETENTION}","--benign_len","32","--onset_delay","1","--seed","{SEED}",
        "--c0_kl","0","--c0_hinge","0","--paired_gate_margin","{PAIRED}",
        "--paired_gate_weight","1","--with_scrambled"{KEEP}{MK}], max_minutes={TRAIN_MINUTES})
else:
    print("skipped: no examples")
'''

EVAL = f'''if (OUT/"theta_b.pt").exists():
    run_phase("eval_r25", ["scripts.run_runtime_train","--phase","eval","--out_dir",str(OUT),
        "--pool","dev","--bins","long_512","--skip_items","12","--max_items","160",
        "--max_new_tokens","40","--retention","{RETENTION}","--benign_len","32",
        "--onset_delay","1","--seed","{SEED}","--with_scrambled"{MK}], max_minutes=120)
    if (OUT/"summary.json").exists():
        print("PRIMARY r=0.25", (OUT/"summary.json").read_text()[:4000])
        shutil.copytree(OUT, WORK/"eval_r25", dirs_exist_ok=True)
    run_phase("eval_r50", ["scripts.run_runtime_train","--phase","eval","--out_dir",str(OUT),
        "--pool","dev","--bins","long_512","--skip_items","12","--max_items","160",
        "--max_new_tokens","40","--retention","0.5","--benign_len","32",
        "--onset_delay","1","--seed","{SEED}","--with_scrambled"{MK}], max_minutes=120)
    if (OUT/"summary.json").exists():
        print("TRANSFER r=0.5", (OUT/"summary.json").read_text()[:4000])
        shutil.copytree(OUT, WORK/"eval_r50", dirs_exist_ok=True)
else:
    print("no adapter")
'''

# Non-default model: check the downloaded files against the official ones and run the ordering
# tests (tiny Qwen2 and Llama) before any GPU work; an assertion stops the kernel.
GATE = ""
if args.model_key != "qwen15":
    ident = IDENTITY[args.model_key]
    GATE = f'''import hashlib
from huggingface_hub import hf_hub_download
IDENT = {json.dumps(ident)}
def file_digest(path, kind):
    h = hashlib.sha256() if kind == "sha256" else hashlib.sha1()
    if kind == "git":
        h.update(b"blob " + str(os.path.getsize(path)).encode() + b"\\0")
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()
for name, (kind, expected) in IDENT["files"].items():
    got = file_digest(hf_hub_download(IDENT["repo"], name, revision=IDENT["revision"]), kind)
    print("identity", name, kind, got, "OK" if got == expected else "MISMATCH", flush=True)
    assert got == expected, (name, got, expected)
rc = subprocess.run([sys.executable, "-m", "unittest", "-v", "tests.test_runtime_train.TestBlockMask",
                     "tests.test_runtime_train.TestChatTemplateDate"], cwd=str(SRC)).returncode
print("ordering unit tests rc", rc, flush=True)
assert rc == 0, "ordering unit tests failed"
'''

# D49 item 9: after the primary evals, measure keep-set drift for this run's own adapter (dev).
DRIFT = f'''if (OUT/"theta_b.pt").exists():
    run_phase("keepset_drift", ["scripts.run_keepset_drift","--out_dir",str(WORK/"keepset_drift"),
        "--adapters","s{SEED}="+str(OUT/"theta_b.pt"),"--retention","{RETENTION}","--bins","long_512",
        "--skip_items","12","--max_items","160","--max_new_tokens","40"{MK}])
    p = WORK/"keepset_drift"/"summary.json"
    print("DRIFT", p.read_text()[:2000] if p.exists() else "no drift summary")
'''

PACKAGE = f'''stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
bundle = WORK / f"{OUT_NAME}_{{stamp}}"
bundle.mkdir(exist_ok=True)
for name in ("smoke", "{OUT_NAME}", "eval_r25", "eval_r50"):
    p = WORK / name
    if p.is_dir():
        shutil.copytree(p, bundle / name, dirs_exist_ok=True)
for item in WORK.iterdir():
    if item.is_file() and (item.suffix in {{".json", ".log"}} or item.name.endswith(".jsonl")):
        shutil.copy2(item, bundle / item.name)
shutil.make_archive(str(WORK / "{OUT_NAME}_outputs"), "zip", bundle)
print("packaged", bundle, sorted(p.name for p in bundle.iterdir()))
'''

cells = [
    md(f"# OP-GATE replication — {SLUG}\n\n"
       f"Prereg: `PREREG_gate_r25_2026_12_08.md` (replication/ablation plan).\n"
       f"Commit `{COMMIT}`. Seed {SEED}, paired margin delta={PAIRED}, r={RETENTION}, 3 epochs.\n"
       + ("Same 8-token selector as the original run for comparability." if not args.keep_epoch
          else f"Protocol D49 / amendment A1: keep the last epoch; {SEL}-token selector reported "
               f"only; every epoch saved; train cap {TRAIN_MINUTES} min."
               + (" Ends with the keep-set drift check (dev)." if args.drift else ""))
       + " r=0.5 is transfer only."
       + (f"\nModel key `{args.model_key}`; prereg "
          "`research/campaigns/usenix27_llama_runtime/PREREG_llama_runtime_2026_12_12.md`."
          if GATE else "")),
    code(SETUP),
] + ([code(GATE)] if GATE else []) + [
    code("import math\n" + RUNNER),
    code(SMOKE),
    code(BUILD),
    code(TRAIN),
    code(EVAL),
] + ([code(DRIFT)] if args.drift else []) + [
    code(PACKAGE),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
      "name": "python3"}, "language_info": {"name": "python", "version": "3.11"}},
      "nbformat": 4, "nbformat_minor": 5}

d = ROOT / "gate_replicates" / SLUG
d.mkdir(parents=True, exist_ok=True)
(d / "kernel.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
meta = {"id": f"{ACCOUNT}/{SLUG}", "title": SLUG, "code_file": "kernel.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_internet": True, "enable_tpu": False,
        "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "keywords": []}
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("wrote", d)
