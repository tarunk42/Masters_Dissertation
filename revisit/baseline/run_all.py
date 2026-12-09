"""Run the whole baseline: every model x seed, one process per model in parallel.

    python -m revisit.baseline.run_all --root /content/drive/MyDrive/topochip-revisit/baseline

The three models are small, so running them side by side keeps one GPU busy.
Finished runs (done.json) are skipped and unfinished ones resume, so the
command can simply be rerun after a disconnect.
"""
import argparse
import os
import subprocess
import sys
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--models", default="dcgan,cgan,vae")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--epochs", type=int, default=1000)
    p.add_argument("--extra", default="", help="extra args passed to train.py")
    a = p.parse_args()

    cache = os.path.join(a.root, "_cache")
    os.makedirs(a.root, exist_ok=True)
    from . import data  # build the dataset cache once, before the parallel runs read it
    from .train import REPO
    data.load(REPO, 64, cache)
    procs = {}
    for m in a.models.split(","):
        cmds = []
        for s in a.seeds.split(","):
            out = os.path.join(a.root, f"{m}_s{s}")
            if os.path.exists(os.path.join(out, "done.json")):
                print(f"skip {m} seed {s} (done)")
                continue
            cmds.append(f"{sys.executable} -m revisit.baseline.train --model {m} --seed {s} "
                        f"--epochs {a.epochs} --out '{out}' --cache '{cache}' {a.extra}")
        if cmds:
            log = open(os.path.join(a.root, f"{m}.log"), "a")
            procs[m] = subprocess.Popen(" && ".join(cmds), shell=True, stdout=log, stderr=subprocess.STDOUT)
            print(f"started {m}: {len(cmds)} seed(s), log {m}.log")

    t0 = time.time()
    while procs:
        time.sleep(60)
        for m, pr in list(procs.items()):
            if pr.poll() is not None:
                print(f"{m} finished with code {pr.returncode} after {(time.time() - t0) / 60:.0f} min")
                del procs[m]
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
