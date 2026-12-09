"""Upload a results folder (CSVs, JSON and PNGs; no checkpoints) to W&B as an artifact.

    python -m revisit.baseline.export --root /content/drive/MyDrive/topochip-revisit/baseline
"""
import argparse
import os

import wandb


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--name", default="baseline-results")
    p.add_argument("--project", default="topochip-revisit")
    a = p.parse_args()
    run = wandb.init(project=a.project, job_type="export", name=f"export-{a.name}")
    art = wandb.Artifact(a.name, type="results")
    n = 0
    for d, _, files in os.walk(a.root):
        if "_cache" in d:
            continue
        for f in files:
            if f.endswith((".csv", ".json", ".png", ".log")):
                art.add_file(os.path.join(d, f), name=os.path.relpath(os.path.join(d, f), a.root))
                n += 1
    run.log_artifact(art)
    run.finish()
    print(f"exported {n} files as artifact {a.name}")


if __name__ == "__main__":
    main()
