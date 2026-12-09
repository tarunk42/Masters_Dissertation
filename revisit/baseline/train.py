"""Train one baseline model (dcgan | cgan | vae) for one seed.

    python -m revisit.baseline.train --model cgan --seed 0 --out runs/cgan_s0

Resumes from <out>/last.pt if present, so a disconnected Colab session can
simply rerun the same command. Logs to <out>/*.csv and, if WANDB_API_KEY or a
wandb login is available, to Weights & Biases.
"""
import argparse
import csv
import json
import os
import platform
import time
import uuid

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.utils as vutils

from . import data
from .metrics import Evaluator
from .models import NZ, CVAE, Discriminator, Generator, init_weights

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["dcgan", "cgan", "vae"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=1000)
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--lr", type=float, default=None, help="default 2e-4 (GANs), 1e-3 (VAE)")
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--n-eval", type=int, default=5000)
    p.add_argument("--out", required=True)
    p.add_argument("--cache", default=None, help="folder for the preprocessed dataset")
    p.add_argument("--wandb", choices=["auto", "on", "off"], default="auto")
    p.add_argument("--project", default="topochip-revisit")
    p.add_argument("--group", default="baseline")
    p.add_argument("--limit", type=int, default=0, help="smoke tests only: use the first N images")
    p.add_argument("--bench", action="store_true", help="time 3 epochs + 1 eval, then stop")
    return p.parse_args()


def setup_wandb(a, cfg):
    if a.wandb == "off" or (a.wandb == "auto" and not (os.environ.get("WANDB_API_KEY") or _netrc())):
        return None
    import wandb
    id_file = os.path.join(a.out, "wandb_id.txt")
    run_id = open(id_file).read().strip() if os.path.exists(id_file) else uuid.uuid4().hex[:8]
    open(id_file, "w").write(run_id)
    return wandb.init(project=a.project, group=a.group, name=f"{a.model}-s{a.seed}",
                      id=run_id, resume="allow", config=cfg, job_type="bench" if a.bench else "train")


def _netrc():
    p = os.path.expanduser("~/.netrc")
    return os.path.exists(p) and "api.wandb.ai" in open(p).read()


def append_csv(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def main():
    a = parse()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    gen = torch.Generator(device="cpu").manual_seed(a.seed)

    x_u8, y_raw, _ = data.load(REPO, a.size, a.cache)
    if a.limit:
        x_u8, y_raw = x_u8[:a.limit], y_raw[:a.limit]
    scale = data.LabelScaler(y_raw)
    X = data.to_model_range(x_u8).to(dev)
    Y = scale(y_raw).to(dev)
    N = len(X)
    steps = N // a.bs
    lr = a.lr or (1e-3 if a.model == "vae" else 2e-4)

    if a.model == "vae":
        net = CVAE().to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        nets, opts = {"vae": net}, {"vae": opt}
    else:
        cond = a.model == "cgan"
        G, D = Generator(cond).to(dev), Discriminator(cond).to(dev)
        G.apply(init_weights)
        D.apply(init_weights)
        oG = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
        oD = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))
        nets, opts = {"G": G, "D": D}, {"G": oG, "D": oD}

    start = 1
    ckpt_path = os.path.join(a.out, "last.pt")
    if os.path.exists(ckpt_path) and not a.bench:
        ck = torch.load(ckpt_path, map_location=dev)
        for k in nets:
            nets[k].load_state_dict(ck["nets"][k])
            opts[k].load_state_dict(ck["opts"][k])
        torch.set_rng_state(ck["rng_cpu"])
        gen.set_state(ck["rng_gen"])
        if dev.type == "cuda":
            torch.cuda.set_rng_state(ck["rng_cuda"])
        start = ck["epoch"] + 1
        print(f"resumed from epoch {ck['epoch']}", flush=True)

    cfg = dict(vars(a), lr=lr, n_train=N, steps_per_epoch=steps, nz=NZ,
               label_mean=scale.mean, label_std=scale.std, torch=torch.__version__,
               device=torch.cuda.get_device_name(0) if dev.type == "cuda" else platform.processor())
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=1)
    run = setup_wandb(a, cfg)

    # Fixed inputs for sample grids: Gaussian noise (as in training), and for the
    # conditional models 8 rows spanning the 5th-95th label percentiles.
    g_fixed = torch.Generator(device="cpu").manual_seed(1234)
    z_fixed = torch.randn(64, NZ, generator=g_fixed).to(dev)
    q = torch.quantile(y_raw, torch.linspace(0.05, 0.95, 8))
    y_fixed = scale(q.repeat_interleave(8)).to(dev)

    def sample(k, z=None, y=None):
        """k samples in [-1,1]; labels drawn from the training labels unless given."""
        if y is None:
            y = Y[torch.randint(N, (k,), device=dev)]
        if a.model == "vae":
            net.eval()
            out = net.sample(y)
            net.train()
            return out
        G.eval()
        with torch.no_grad():
            out = G(torch.randn(k, NZ, device=dev) if z is None else z, y)
        G.train()
        return out

    evaluator = None

    def evaluate(ep):
        nonlocal evaluator
        if evaluator is None:
            t = time.time()
            evaluator = Evaluator(x_u8, dev, a.n_eval)
            print(f"[eval] reference features ready ({time.time() - t:.0f}s)", flush=True)
        t = time.time()
        m = evaluator(sample, a.n_eval)
        m["eval_sec"] = time.time() - t
        append_csv(os.path.join(a.out, "evals.csv"), {"epoch": ep, **m})
        grid = vutils.make_grid(sample(64, z_fixed[:64, :NZ] if a.model != "vae" else None, y_fixed),
                                nrow=8, normalize=True, value_range=(-1, 1))
        vutils.save_image(grid, os.path.join(a.out, f"samples_ep{ep:04d}.png"))
        if run:
            import wandb
            run.log({"epoch": ep, **{f"eval/{k}": v for k, v in m.items()},
                     "samples": wandb.Image(grid.mul(255).round().byte().permute(1, 2, 0).cpu().numpy())}, step=ep)
        print(f"[eval] epoch {ep}: FID {m['fid']:.2f}  KID {m['kid']:.4f}  ({m['eval_sec']:.0f}s)", flush=True)
        return m

    def save(ep):
        ck = {"epoch": ep, "nets": {k: v.state_dict() for k, v in nets.items()},
              "opts": {k: v.state_dict() for k, v in opts.items()},
              "rng_cpu": torch.get_rng_state(), "rng_gen": gen.get_state(),
              "label_scaler": [scale.mean, scale.std]}
        if dev.type == "cuda":
            ck["rng_cuda"] = torch.cuda.get_rng_state()
        torch.save(ck, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)

    last_epoch = start + 2 if a.bench else a.epochs
    epoch_secs = []
    for ep in range(start, last_epoch + 1):
        t0 = time.time()
        perm = torch.randperm(N, generator=gen).to(dev)
        sums = {}
        for i in range(steps):
            idx = perm[i * a.bs:(i + 1) * a.bs]
            x, y = X[idx], Y[idx]
            if a.model == "vae":
                logits, mu, logvar = net(x, y)
                rec = F.binary_cross_entropy_with_logits(logits, (x + 1) / 2, reduction="sum") / len(x)
                kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / len(x)
                loss = rec + kl
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                logs = {"loss": loss, "recon": rec, "kl": kl}
            else:
                z = torch.randn(len(x), NZ, device=dev)
                fake = G(z, y)
                d_real, d_fake = D(x, y), D(fake.detach(), y)
                loss_d = (F.binary_cross_entropy_with_logits(d_real, torch.ones_like(d_real))
                          + F.binary_cross_entropy_with_logits(d_fake, torch.zeros_like(d_fake)))
                oD.zero_grad(set_to_none=True)
                loss_d.backward()
                oD.step()
                d_gen = D(fake, y)
                loss_g = F.binary_cross_entropy_with_logits(d_gen, torch.ones_like(d_gen))
                oG.zero_grad(set_to_none=True)
                loss_g.backward()
                oG.step()
                logs = {"loss_d": loss_d, "loss_g": loss_g,
                        "d_real": torch.sigmoid(d_real).mean(), "d_fake": torch.sigmoid(d_fake).mean()}
            for k, v in logs.items():
                sums[k] = sums.get(k, 0.0) + v.detach()
        row = {k: float(v) / steps for k, v in sums.items()}
        if dev.type == "cuda":
            torch.cuda.synchronize()
        row["epoch_sec"] = time.time() - t0
        epoch_secs.append(row["epoch_sec"])
        append_csv(os.path.join(a.out, "train.csv"), {"epoch": ep, **row})
        if run:
            run.log({"epoch": ep, **{f"train/{k}": v for k, v in row.items()}}, step=ep)
        if ep % 10 == 0 or ep == start:
            print(f"epoch {ep}: " + "  ".join(f"{k} {v:.4g}" for k, v in row.items()), flush=True)
        if not a.bench and (ep % a.eval_every == 0 or ep == a.epochs):
            save(ep)
            evaluate(ep)

    if a.bench:
        m = evaluate(last_epoch)
        per_ep = float(np.median(epoch_secs[1:]))
        n_evals = a.epochs // a.eval_every
        est = per_ep * a.epochs + m["eval_sec"] * n_evals
        res = {"model": a.model, "sec_per_epoch": per_ep, "eval_sec": m["eval_sec"],
               "est_full_run_min": est / 60, "device": cfg["device"]}
        json.dump(res, open(os.path.join(a.out, "bench.json"), "w"), indent=1)
        print("BENCH", json.dumps(res), flush=True)
    else:
        json.dump({"epochs": a.epochs}, open(os.path.join(a.out, "done.json"), "w"))
    if run:
        run.finish()


if __name__ == "__main__":
    main()
