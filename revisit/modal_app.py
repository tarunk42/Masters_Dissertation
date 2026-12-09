"""Run revisit jobs on Modal with a GPU chosen at launch.

    modal run revisit/modal_app.py::bench --gpus T4,L4,A10      # time 5 regressor epochs per GPU
    modal run revisit/modal_app.py::regressor --gpu L4         # full regressor run, results saved locally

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
else:
    DATA = "/data/topochip_cells.npz"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.8.0", "numpy", "scipy", "pandas", "pillow")
    .add_local_file(DATA, "/data/topochip_cells.npz")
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
