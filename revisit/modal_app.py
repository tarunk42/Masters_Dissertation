"""Run revisit jobs on Modal with a GPU chosen at launch.

    modal run revisit/modal_app.py::bench --gpus T4,L4,A10      # time 5 regressor epochs per GPU
    modal run revisit/modal_app.py::regressor --gpu L4         # full regressor run, results saved locally
    modal run revisit/modal_app.py::bench_gen --gpus L4,A10    # time E4 generators (5 epochs + 1 eval) per GPU
    modal run --detach revisit/modal_app.py::train_gen --gpu A10 --models dcgan,cgan,vae --seeds 0,1,2

    modal run revisit/modal_app.py::reeval --group E4-baseline128   # re-evaluate saved checkpoints

E4 runs write to the Modal Volume "topochip-runs" (/vol/<group>/<model>_s<seed>) and
resume from their last checkpoint. W&B logging needs a Modal secret holding
WANDB_API_KEY; launch with TOPOCHIP_WANDB=<secret name> to attach it. Choose the
Modal account with MODAL_PROFILE=<profile>.

The dataset (unit cells, built by revisit/patterns/build.py) is read from a
local path and baked into the image; it is not part of the repository.
"""
import json
import os
import pathlib
import subprocess
import time

import modal

HERE = pathlib.Path(__file__).resolve().parent
# Only the local side needs the dataset path; inside the container the file is already at /data.
if modal.is_local():
    DATA = os.environ.get("TOPOCHIP_CELLS", str(HERE.parents[1] / "data" / "topochip_cells.npz"))
    REGRESSOR = str(HERE.parents[1] / "results" / "E3_regressor")
else:
    DATA, REGRESSOR = "/data/topochip_cells.npz", "/regressor"
# The secret name is baked into the image environment so the container sees the same
# value as the launching machine (otherwise the function definitions differ and fail).
WANDB_SECRET = os.environ.get("TOPOCHIP_WANDB", "")
SECRETS = [modal.Secret.from_name(WANDB_SECRET)] if WANDB_SECRET else []
vol = modal.Volume.from_name("topochip-runs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.8.0", "torchvision==0.23.0", "numpy", "scipy", "pandas", "pillow",
                 "torch-fidelity==0.4.0", "wandb")
    .env({"TOPOCHIP_WANDB": WANDB_SECRET})
    .add_local_file(DATA, "/data/topochip_cells.npz")
    .add_local_dir(REGRESSOR, "/regressor", ignore=["*.json"])
    .add_local_python_source("revisit")
)
app = modal.App("topochip-revisit", image=image)


def _run(args, out):
    t0 = time.time()
    p = subprocess.run(["python", "-u", "-m", "revisit.patterns.regressor", "--data", "/data/topochip_cells.npz",
                        "--out", out, *args], capture_output=True, text=True)
    log = "\n".join(l for l in (p.stdout + p.stderr).splitlines() if "warn" not in l.lower())
    files = {f: open(os.path.join(out, f), "rb").read() for f in os.listdir(out)} if os.path.isdir(out) else {}
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    return {"rc": p.returncode, "log": log[-4000:], "files": files, "wall_sec": time.time() - t0, "gpu": gpu}


@app.function(gpu="T4", timeout=1800)
def run_regressor(args: list):
    return _run(args, "/tmp/out")


@app.local_entrypoint()
def bench(gpus: str = "T4,L4,A10,L40S,A100-40GB,H100", epochs: int = 5):
    calls = {g: run_regressor.with_options(gpu=g).spawn(["--seeds", "0", "--epochs", str(epochs)]) for g in gpus.split(",")}
    rows = []
    for g, c in calls.items():
        r = c.get()
        res = json.loads(r["files"]["results.json"]) if "results.json" in r["files"] else None
        sec = res["runs"][0]["minutes"] * 60 / epochs if res else None
        rows.append({"gpu": g, "device": r["gpu"], "rc": r["rc"], "sec_per_epoch": sec, "job_wall_sec": r["wall_sec"]})
        print(json.dumps(rows[-1]), flush=True)
        if r["rc"]:
            print(r["log"])
    out = HERE.parents[1] / "results" / "modal_bench.json"
    out.write_text(json.dumps(rows, indent=1))
    print("saved", out)


@app.local_entrypoint()
def regressor(gpu: str = "L4", seeds: str = "0,1,2", epochs: int = 60, out: str = ""):
    r = run_regressor.with_options(gpu=gpu).remote(["--seeds", seeds, "--epochs", str(epochs)])
    print(r["log"])
    dest = pathlib.Path(out or HERE.parents[1] / "results" / "E3_regressor")
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in r["files"].items():
        (dest / name).write_bytes(data)
    print(f"rc {r['rc']} on {r['gpu']} in {r['wall_sec'] / 60:.1f} min -> {dest}")


GEN = ["python", "-u", "-m", "revisit.gen.train", "--data", "/data/topochip_cells.npz", "--regressor", "/regressor"]


@app.function(gpu="A10", timeout=1800)
def bench_gen_one(model: str, epochs: int):
    out = f"/tmp/bench_{model}"
    p = subprocess.run([*GEN, "--model", model, "--bench", str(epochs), "--out", out, "--wandb", "off"],
                       capture_output=True, text=True)
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    res = json.load(open(f"{out}/bench.json")) if os.path.exists(f"{out}/bench.json") else None
    log = "\n".join(l for l in (p.stdout + p.stderr).splitlines() if "warn" not in l.lower())
    return {"rc": p.returncode, "gpu": gpu, "bench": res, "log": log[-3000:]}


@app.local_entrypoint()
def bench_gen(gpus: str = "L4,A10,L40S,A100-40GB,H100", models: str = "dcgan,cgan,vae", epochs: int = 5):
    calls = {(g, m): bench_gen_one.with_options(gpu=g).spawn(m, epochs) for g in gpus.split(",") for m in models.split(",")}
    rows = []
    for (g, m), c in calls.items():
        r = c.get()
        row = {"gpu": g, "device": r["gpu"], "model": m, "rc": r["rc"], **(r["bench"] or {})}
        rows.append(row)
        print(json.dumps(row), flush=True)
        if r["rc"]:
            print(r["log"])
    out = HERE.parents[1] / "results" / f"modal_bench_gen_{models.replace(',', '-')}.json"
    out.write_text(json.dumps(rows, indent=1))
    print("saved", out)


@app.function(gpu="A10", timeout=24 * 3600, volumes={"/vol": vol}, secrets=SECRETS)
def train_gen_one(model: str, seed: int, epochs: int, group: str, extra: list):
    out = f"/vol/{group}/{model}_s{seed}"
    done = f"{out}/done.json"
    if os.path.exists(done) and json.load(open(done)).get("epochs", 0) >= epochs:
        return {"model": model, "seed": seed, "rc": 0, "skipped": True}  # already trained this far
    # otherwise the trainer resumes from last.pt and continues to `epochs`
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    log = open(f"{out}/stdout.log", "a")
    p = subprocess.Popen([*GEN, "--model", model, "--seed", str(seed), "--epochs", str(epochs), "--group", group,
                          "--out", out, *extra], stdout=log, stderr=subprocess.STDOUT)
    while p.poll() is None:  # persist checkpoints regularly in case the container is lost
        time.sleep(60)
        if time.time() - t0 > 300:
            vol.commit()
            t0 = time.time()
    vol.commit()
    return {"model": model, "seed": seed, "rc": p.returncode}


@app.local_entrypoint()
def train_gen(gpu: str = "A10", models: str = "dcgan,cgan,vae", seeds: str = "0,1,2", epochs: int = 1000,
              group: str = "E4-baseline128", extra: str = ""):
    calls = [train_gen_one.with_options(gpu=gpu).spawn(m, int(s), epochs, group, extra.split())
             for m in models.split(",") for s in seeds.split(",")]
    print(f"launched {len(calls)} runs on {gpu}; outputs in volume topochip-runs:/{group}/", flush=True)
    for c in calls:
        print(json.dumps(c.get()), flush=True)


@app.function(gpu="A10", timeout=3600, volumes={"/vol": vol})
def reeval_one(group: str, run: str, epoch: int, extra: list):
    model = run.split("_s")[0]
    ck = f"/vol/{group}/{run}/gen_ep{epoch:04d}.pt"
    out = f"/vol/{group}-reeval/{run}_ep{epoch:04d}"
    os.makedirs(out, exist_ok=True)
    p = subprocess.run([*GEN, "--model", model, "--out", out, "--wandb", "off", "--eval-only", ck, *extra],
                       capture_output=True, text=True)
    vol.commit()
    log = "\n".join(l for l in (p.stdout + p.stderr).splitlines() if "warn" not in l.lower())
    files = {f: open(os.path.join(out, f), "rb").read() for f in os.listdir(out) if f.endswith((".csv", ".json"))}
    return {"run": run, "rc": p.returncode, "log": log[-2000:], "files": files}


@app.local_entrypoint()
def reeval(group: str = "E4-baseline128", runs: str = "dcgan_s0,dcgan_s1,dcgan_s2,cgan_s0,cgan_s1,cgan_s2,vae_s0,vae_s1,vae_s2",
           epoch: int = 1000, gpu: str = "A10", extra: str = ""):
    calls = [reeval_one.with_options(gpu=gpu).spawn(group, r, epoch, extra.split()) for r in runs.split(",")]
    dest = HERE.parents[1] / "results" / f"{group}_reeval"
    for c in calls:
        r = c.get()
        d = dest / f"{r['run']}_ep{epoch:04d}"
        d.mkdir(parents=True, exist_ok=True)
        for name, data in r["files"].items():
            (d / name).write_bytes(data)
        print(r["run"], "rc", r["rc"], r["log"].splitlines()[-1] if r["log"] else "", flush=True)
    print("saved", dest)
